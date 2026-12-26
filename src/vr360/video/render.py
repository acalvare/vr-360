"""Fast, temporally coherent GPU 360° video stereo ODS renderer with depth-guarded mirror fill.

Implements Phase 1 audit correctness fixes:
1. P1-1 / P1-2: Full-resolution horizontal background mirror-texture fill (`_fill_bg_mirror_1d_hr`)
   with growing-margin true mirrors (`2d + m`, eliminating horizontal barcode streaks), nearest-verified
   depth-guarded row scan fallback (never copying unverified foreground color into narrow gaps), and
   masked normalized 3x3 smoothing strictly inside `eff_hole` (zero foreign-pixel boundary bleed).
2. P1-3: Color-line gated 2-px outer background rim (`alpha = 0` strictly where a rim pixel is a
   genuinely mixed foreground/background transition, not a local thin-structure peak, AND has a
   verified background fill), erasing anti-aliased ear/jacket ghosts without eating poles or gaps.
3. P1-4 / P1-6: Horizon-focused comfort ceiling (`|phi| < 40°`), clip-constant `max_band`, and
   motion-gated temporal snap-label hysteresis (`prev_fg_bias`) to eliminate static silhouette boil.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from vr360.config import ComfortConfig, LDIConfig, SnappingConfig
from vr360.depth.snapping import (
    _bimodal_snap_anchored,
    _circular_max_min_pool,
    _rgb_to_opponent,
)
from vr360.geometry.spherical import erp_angles
from vr360.ldi.builder import TwoLayerLDI, _propagate_horizontal_waves_strip
from vr360.stereo.comfort import comfort_angular_shift, compute_auto_comfort_shift
from vr360.stereo.renderer import render_ods_1d, render_ods_ldi
from vr360.video.config import VideoConfig


def _circular_gaussian_blur(x: torch.Tensor, radius: int, sigma: float) -> torch.Tensor:
    """Separable circular-horizontal / replicate-vertical Gaussian blur on `[H, W]`."""
    if radius <= 0 or sigma <= 0.0:
        return x
    k = 2 * radius + 1
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    w1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    w1d = w1d / w1d.sum()
    t = x[None, None]
    t_h = torch.cat((t[..., -radius:], t, t[..., :radius]), dim=-1)
    t_h = F.conv2d(t_h, w1d.view(1, 1, 1, k))
    t_v = F.pad(t_h, (0, 0, radius, radius), mode="replicate")
    t_v = F.conv2d(t_v, w1d.view(1, 1, k, 1))
    return t_v[0, 0]


@torch.inference_mode()
def _fill_bg_mirror_1d_hr(
    src_rgb: torch.Tensor,  # [3, H, W] full-res crisp RGB
    hole_mask: torch.Tensor,  # [H, W] bool occluded Layer-1 band (strictly has_l | has_r)
    disp_hr: torch.Tensor,  # [H, W] float32 exact full-res snapped disparity
    bg_disp_hr: torch.Tensor,  # [H, W] float32 exact full-res Layer-1 background disparity
    dist_l: torch.Tensor,  # [H, W] int32 distance to left BG edge (inf_dist if none)
    dist_r: torch.Tensor,  # [H, W] int32 distance to right BG edge (inf_dist if none)
    *,
    jump_thr: float = 0.05,
    edge_margin_px: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill `hole_mask` at full resolution via depth-guarded mirrors + masked 3x3 smoothing (P1-1, P1-2).

    Returns:
        `(filled_rgb [3, H, W], verified_mask [H, W])`, where `verified_mask` is True strictly where
        a depth-verified clean background pixel was found on at least one side.
    """
    _, h, w = src_rgb.shape
    device = src_rgb.device
    if not bool(hole_mask.any()):
        return src_rgb, torch.zeros((h, w), device=device, dtype=torch.bool)

    inf_dist = 10000
    has_l = (dist_l < inf_dist) & hole_mask
    has_r = (dist_r < inf_dist) & hole_mask
    eff_hole = has_l | has_r
    if not bool(eff_hole.any()):
        return src_rgb, torch.zeros((h, w), device=device, dtype=torch.bool)

    # Exact full-resolution 1D horizontal depth-cliff guard (+-5 px around every real cliff)
    d_pad = torch.cat((disp_hr[:, -1:], disp_hr, disp_hr[:, :1]), dim=1)
    d_hmax = torch.maximum(torch.maximum(d_pad[:, :-2], d_pad[:, 1:-1]), d_pad[:, 2:])
    d_hmin = torch.minimum(torch.minimum(d_pad[:, :-2], d_pad[:, 1:-1]), d_pad[:, 2:])
    is_cliff_hr = (d_hmax - d_hmin) > (0.65 * jump_thr)
    ch_pad = torch.cat((is_cliff_hr[:, -5:], is_cliff_hr, is_cliff_hr[:, :5]), dim=1).float()[None, None]
    cliff_halo_hr = F.max_pool2d(ch_pad, kernel_size=(1, 11), stride=1)[0, 0] > 0.5

    hole_flat = eff_hole.reshape(-1)
    halo_flat = cliff_halo_hr.reshape(-1)
    disp_flat = disp_hr.reshape(-1)
    bg_disp_lim_flat = (bg_disp_hr + (0.35 * jump_thr)).reshape(-1)

    xs = torch.arange(w, device=device, dtype=torch.int32)[None, :].expand(h, w)
    row_base = (torch.arange(h, device=device, dtype=torch.int64) * w)[:, None]
    rgb_flat = src_rgb.reshape(3, h * w)

    def _pick_side(dist_s: torch.Tensor, sign: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Search growing-margin mirror offsets first, then verified outward row scan (zero streaks!)."""
        d_c = dist_s.clamp(1, 256)
        # Growing-margin true mirrors (`2*d + m`): every candidate preserves real spatial texture (P1-2)
        strict_mirror_offsets = (
            2 * d_c + edge_margin_px,
            2 * d_c + edge_margin_px + 8,
            2 * d_c + edge_margin_px + 20,
            2 * d_c + edge_margin_px + 36,
            2 * d_c + edge_margin_px + 60,
        )
        # Depth-verified outward row scan (strictly requires `~hole & disp <= bg_disp_lim`, NEVER unverified FG!)
        verified_scan_offsets = (
            2 * d_c + 4,
            d_c + edge_margin_px,
            d_c + edge_margin_px + 10,
            d_c + edge_margin_px + 24,
            d_c + edge_margin_px + 44,
            d_c + edge_margin_px + 72,
            d_c + edge_margin_px + 112,
            d_c + 4,
            d_c + 2,
        )
        best_idx = row_base + xs.to(torch.int64)
        found = torch.zeros((h, w), device=device, dtype=torch.bool)

        for off in strict_mirror_offsets:
            cand_x = torch.remainder(xs + sign * off, w).to(torch.int64)
            cand_flat = (row_base + cand_x).reshape(-1)
            ok = (
                (~hole_flat[cand_flat])
                & (~halo_flat[cand_flat])
                & (disp_flat[cand_flat] <= bg_disp_lim_flat)
            ).reshape(h, w)
            take = ok & (~found)
            best_idx = torch.where(take, row_base + cand_x, best_idx)
            found = found | take

        for off in verified_scan_offsets:
            cand_x = torch.remainder(xs + sign * off, w).to(torch.int64)
            cand_flat = (row_base + cand_x).reshape(-1)
            ok = ((~hole_flat[cand_flat]) & (disp_flat[cand_flat] <= bg_disp_lim_flat)).reshape(h, w)
            take = ok & (~found)
            best_idx = torch.where(take, row_base + cand_x, best_idx)
            found = found | take

        rgb_side = rgb_flat[:, best_idx.reshape(-1)].reshape(3, h, w)
        return rgb_side, found

    rgb_l, ok_l = _pick_side(dist_l, -1)
    rgb_r, ok_r = _pick_side(dist_r, +1)

    use_l = has_l & ok_l
    use_r = has_r & ok_r
    both_ok = use_l & use_r
    verified = use_l | use_r

    dl_f = dist_l.clamp(1, 256).to(torch.float32)
    dr_f = dist_r.clamp(1, 256).to(torch.float32)
    w_l = (dr_f / (dl_f + dr_f)).unsqueeze(0)

    blend_ok = torch.where(
        both_ok.unsqueeze(0),
        w_l * rgb_l + (1.0 - w_l) * rgb_r,
        torch.where(use_l.unsqueeze(0), rgb_l, rgb_r),
    )

    # For rare pixels where NEITHER side had a verified sample, keep original `src_rgb` (never unverified FG!)
    raw_fill = torch.where(verified.unsqueeze(0), blend_ok, src_rgb)

    # P1-1 LEAK A FIX: Masked normalized 3x3 smoothing STRICTLY over verified hole pixels!
    # Zero non-hole pixels (which previously held remote 264..520 px samples) can ever enter the blur!
    mask_f = verified.to(torch.float32).unsqueeze(0)  # [1, H, W]
    num_in = raw_fill * mask_f
    pad_num = torch.cat((num_in[..., -1:], num_in, num_in[..., :1]), dim=-1)
    pad_num = F.pad(pad_num.unsqueeze(0), (0, 0, 1, 1), mode="replicate")
    pad_den = torch.cat((mask_f[..., -1:], mask_f, mask_f[..., :1]), dim=-1)
    pad_den = F.pad(pad_den.unsqueeze(0), (0, 0, 1, 1), mode="replicate")

    avg_num = F.avg_pool2d(pad_num, kernel_size=3, stride=1).squeeze(0)
    avg_den = F.avg_pool2d(pad_den, kernel_size=3, stride=1).squeeze(0)
    fill_soft = avg_num / avg_den.clamp_min(1e-6)
    fill_smooth = 0.55 * raw_fill + 0.45 * fill_soft

    out_rgb = torch.where(verified.unsqueeze(0), fill_smooth, src_rgb)
    return out_rgb, verified


@torch.inference_mode()
def _build_video_ldi_geometry(
    src_rgb: torch.Tensor,  # [3, H, W] full-res RGB (used for P1-3 color-line rim gating)
    radial_hr: torch.Tensor,  # [H, W]
    delta_hr: torch.Tensor,  # [H, W]
    *,
    ldi_h: int,
    ldi_w: int,
    max_band_m: int,
    jump_thr: float = 0.05,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Build crisp half-res LDI wave geometry with clip-constant `max_band_m` and color-line 2-px rim."""
    h, w = radial_hr.shape
    device = radial_hr.device

    d_hr = radial_hr.to(device=device, dtype=torch.float32)
    disp_hr = torch.where(torch.isinf(d_hr), torch.zeros_like(d_hr), 1.0 / d_hr.clamp_min(0.15))

    disp_m = F.interpolate(disp_hr[None, None], size=(ldi_h, ldi_w), mode="nearest")[0, 0]
    d_m = torch.where(disp_m <= 1e-4, torch.full_like(disp_m, float("inf")), 1.0 / disp_m.clamp_min(1e-5))
    delta_m = F.interpolate(delta_hr[None, None], size=(ldi_h, ldi_w), mode="bilinear", align_corners=False)[0, 0]
    shift_m = delta_m * (float(ldi_w) / (2.0 * math.pi))

    bg_disp_l, dist_l_m, bg_disp_r, dist_r_m = _propagate_horizontal_waves_strip(
        disp_m, d_m, shift_m, jump_thr=jump_thr, max_band_px=max_band_m
    )
    inf_dist = 10000
    has_l = dist_l_m < inf_dist
    has_r = dist_r_m < inf_dist
    hole_m = has_l | has_r

    if not bool(hole_m.any()):
        empty = torch.zeros((h, w), device=device, dtype=torch.bool)
        inf_t = torch.full((h, w), inf_dist, device=device, dtype=torch.int32)
        return d_hr, disp_hr, disp_hr, empty, empty, empty, empty, inf_t, inf_t, max_band_m

    dl_f = dist_l_m.to(torch.float32).clamp_min(1.0)
    dr_f = dist_r_m.to(torch.float32).clamp_min(1.0)
    extrap_m = torch.where(
        has_l & has_r,
        (bg_disp_l * dr_f + bg_disp_r * dl_f) / (dl_f + dr_f),
        torch.where(has_l, bg_disp_l, bg_disp_r),
    )
    bg_disp_m = torch.where(hole_m, extrap_m, disp_m)

    # Fast 1/4-of-ldi (720x360) 36-step deep foreground interior footprint for Layer-1 safety pinning
    lh, lw = ldi_h // 4, ldi_w // 4
    disp_c = F.interpolate(disp_m[None, None], size=(lh, lw), mode="area")[0, 0]
    hole_c = F.max_pool2d(hole_m.float()[None, None], kernel_size=4, stride=4)[0, 0] > 0.5
    bg_c = F.interpolate(bg_disp_m[None, None], size=(lh, lw), mode="area")[0, 0]
    occ_c = hole_c.clone()
    ref_c = torch.where(hole_c, bg_c, torch.full_like(bg_c, 1e6))
    for _ in range(36):
        up_r = torch.cat((ref_c[:1, :], ref_c[:-1, :]), dim=0)
        dn_r = torch.cat((ref_c[1:, :], ref_c[-1:, :]), dim=0)
        lt_r = torch.roll(ref_c, shifts=1, dims=1)
        rt_r = torch.roll(ref_c, shifts=-1, dims=1)
        nb_r = torch.minimum(torch.minimum(up_r, dn_r), torch.minimum(lt_r, rt_r))
        grow = (nb_r < 1e5) & (disp_c > nb_r + 0.40 * jump_thr) & ((~occ_c) | (nb_r < ref_c - 0.02))
        occ_c = occ_c | grow
        ref_c = torch.where(grow, nb_r, ref_c)

    scale_x = float(w) / float(ldi_w)
    hole_hr = F.interpolate(hole_m.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5
    fg_occ_hr = (F.interpolate(occ_c.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5) | hole_hr

    dist_l_hr = torch.where(
        F.interpolate(has_l.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5,
        (F.interpolate(dist_l_m.float()[None, None], size=(h, w), mode="nearest")[0, 0] * scale_x)
        .round()
        .to(torch.int32)
        .clamp_min(1),
        torch.full((h, w), inf_dist, device=device, dtype=torch.int32),
    )
    dist_r_hr = torch.where(
        F.interpolate(has_r.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5,
        (F.interpolate(dist_r_m.float()[None, None], size=(h, w), mode="nearest")[0, 0] * scale_x)
        .round()
        .to(torch.int32)
        .clamp_min(1),
        torch.full((h, w), inf_dist, device=device, dtype=torch.int32),
    )

    bg_disp_hr = F.interpolate(bg_disp_m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]

    # Exact full-res (+-2 px) depth-gated hole alignment onto foreground pixels missed by half-res LDI
    for _ in range(2):
        r_hole = torch.roll(hole_hr, shifts=-1, dims=1)
        r_bg = torch.roll(bg_disp_hr, shifts=-1, dims=1)
        r_dl = torch.roll(dist_l_hr, shifts=-1, dims=1)
        r_dr = torch.roll(dist_r_hr, shifts=-1, dims=1)
        grow_l = (~hole_hr) & r_hole & (disp_hr > r_bg + 0.30 * jump_thr)

        l_hole = torch.roll(hole_hr, shifts=1, dims=1)
        l_bg = torch.roll(bg_disp_hr, shifts=1, dims=1)
        l_dl = torch.roll(dist_l_hr, shifts=1, dims=1)
        l_dr = torch.roll(dist_r_hr, shifts=1, dims=1)
        grow_r = (~hole_hr) & (~grow_l) & l_hole & (disp_hr > l_bg + 0.30 * jump_thr)

        hole_hr = hole_hr | grow_l | grow_r
        bg_disp_hr = torch.where(grow_l, r_bg, torch.where(grow_r, l_bg, bg_disp_hr))
        dist_l_hr = torch.where(
            grow_l,
            torch.where(r_dl < inf_dist, (r_dl - 1).clamp_min(1), torch.ones_like(dist_l_hr)),
            torch.where(grow_r, torch.where(l_dl < inf_dist, l_dl + 1, dist_l_hr), dist_l_hr),
        )
        dist_r_hr = torch.where(
            grow_r,
            torch.where(l_dr < inf_dist, (l_dr - 1).clamp_min(1), torch.ones_like(dist_r_hr)),
            torch.where(grow_l, torch.where(r_dr < inf_dist, r_dr + 1, dist_r_hr), dist_r_hr),
        )

    bg_disp_hr = torch.where(hole_hr, torch.minimum(bg_disp_hr, disp_hr), disp_hr)

    # P1-3 FIX: Color-line gated 2-px outer background rim with thin-structure protection!
    # Replaces ONLY genuinely mixed foreground/background anti-aliased edge pixels (0.10 < alpha_mix < 0.92),
    # leaving clean background pixels, narrow gaps, and background poles behind shoulders untouched.
    bg_rim_hr = torch.zeros((h, w), device=device, dtype=torch.bool)
    fill_hole_hr = hole_hr.clone()
    fill_dl = dist_l_hr.clone()
    fill_dr = dist_r_hr.clone()

    cur_left_edge = hole_hr & (~torch.roll(hole_hr, shifts=1, dims=1))
    cur_right_edge = hole_hr & (~torch.roll(hole_hr, shifts=-1, dims=1))

    # Thin-structure guard: never cut pixels that are themselves a local disparity peak (e.g., thin pole!)
    d_l3 = torch.roll(disp_hr, shifts=3, dims=1)
    d_r3 = torch.roll(disp_hr, shifts=-3, dims=1)
    is_thin_peak = (disp_hr > d_l3 + 0.35 * jump_thr) & (disp_hr > d_r3 + 0.35 * jump_thr)

    for step_r in (1, 2):
        # Left rim: pixel `step_r` columns LEFT of left cliff edge (FG is at +step_r+2, clean BG at -6)
        nb_le = torch.roll(cur_left_edge, shifts=-step_r, dims=1)
        nb_d_le = torch.roll(disp_hr, shifts=-step_r, dims=1)
        cand_l = (~hole_hr) & (~is_thin_peak) & nb_le & (disp_hr < nb_d_le - 0.30 * jump_thr)

        f_l = torch.roll(src_rgb, shifts=-(step_r + 2), dims=2)
        b_l = torch.roll(src_rgb, shifts=6, dims=2)
        fb_l = f_l - b_l
        sep2_l = (fb_l * fb_l).sum(dim=0)
        alpha_l = ((src_rgb - b_l) * fb_l).sum(dim=0) / sep2_l.clamp_min(1e-6)
        mixed_l = (sep2_l > 0.0036) & (alpha_l > 0.10) & (alpha_l < 0.92)
        rim_l = cand_l & mixed_l

        # Right rim: pixel `step_r` columns RIGHT of right cliff edge (FG is at -(step_r+2), clean BG at +6)
        nb_re = torch.roll(cur_right_edge, shifts=step_r, dims=1)
        nb_d_re = torch.roll(disp_hr, shifts=step_r, dims=1)
        cand_r = (~hole_hr) & (~is_thin_peak) & nb_re & (disp_hr < nb_d_re - 0.30 * jump_thr)

        f_r = torch.roll(src_rgb, shifts=step_r + 2, dims=2)
        b_r = torch.roll(src_rgb, shifts=-6, dims=2)
        fb_r = f_r - b_r
        sep2_r = (fb_r * fb_r).sum(dim=0)
        alpha_r = ((src_rgb - b_r) * fb_r).sum(dim=0) / sep2_r.clamp_min(1e-6)
        mixed_r = (sep2_r > 0.0036) & (alpha_r > 0.10) & (alpha_r < 0.92)
        rim_r = cand_r & mixed_r

        bg_rim_hr = bg_rim_hr | rim_l | rim_r
        fill_hole_hr = fill_hole_hr | rim_l | rim_r
        fill_dl = torch.where(rim_l, torch.ones_like(fill_dl), fill_dl)
        fill_dr = torch.where(rim_r, torch.ones_like(fill_dr), fill_dr)

    bg_radial_hr = torch.where(
        bg_disp_hr <= 1e-4, torch.full_like(bg_disp_hr, float("inf")), 1.0 / bg_disp_hr.clamp_min(1e-5)
    )
    return (
        bg_radial_hr,
        disp_hr,
        bg_disp_hr,
        hole_hr,
        bg_rim_hr,
        fill_hole_hr,
        fg_occ_hr,
        fill_dl,
        fill_dr,
        int(round(max_band_m * scale_x)),
    )


class VideoStereoRenderer:
    """Reusable GPU state for crisp, temporally coherent 3D 360° video rendering."""

    def __init__(
        self,
        work_width: int,
        work_height: int,
        *,
        fps: float = 50.0,
        video_cfg: VideoConfig | None = None,
        comfort_cfg: ComfortConfig | None = None,
        snap_cfg: SnappingConfig | None = None,
        ldi_cfg: LDIConfig | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        self.w = int(work_width)
        self.h = int(work_height)
        self.fps = max(1.0, float(fps))
        self.vcfg = video_cfg or VideoConfig(work_width=self.w, work_height=self.h)
        self.comfort_cfg = comfort_cfg or ComfortConfig()
        self.snap_cfg = snap_cfg or SnappingConfig()
        self.ldi_cfg = ldi_cfg or LDIConfig()
        self.device = torch.device(device)

        _, self.phi_hr = erp_angles(self.h, self.w, device=self.device, dtype=torch.float32)

        # Half-res LDI geometry (2880x1440 for 5760x2880) paired with full-res mirror texture fill
        self.ldi_w = max(512, int(round(self.w * self.vcfg.ldi_scale)) // 16 * 16)
        self.ldi_h = self.ldi_w // 2

        # P1-6 FIX: Clip-constant `max_band_m` derived strictly from comfort ceiling (zero frame-to-frame hole jitter!)
        max_shift_ldi = (self.comfort_cfg.max_shift_deg / 360.0) * float(self.ldi_w)
        self.max_band_m = max(8, min(48, int(math.ceil(max_shift_ldi)) + 6))

        self._ema_delta_max_deg: float | None = None
        self._ema_alpha = 1.0 - math.exp(-1.0 / max(1.0, self.fps * self.vcfg.comfort_ema_seconds))
        self._prev_disp_lr: torch.Tensor | None = None
        self._prev_rgb_lr: torch.Tensor | None = None
        self._prev_snap_fg_lr: torch.Tensor | None = None  # [Hd, Wd] float32 in {0, 1} for P1-6 hysteresis
        # Full-res temporal silhouette & Layer-1 background plate buffers (fp16 -> ~260 MB total VRAM!)
        self._prev_disp_hr: torch.Tensor | None = None  # [H, W] float16
        self._prev_rgb_hr: torch.Tensor | None = None  # [3, H, W] float16
        self._bg_plate_rgb: torch.Tensor | None = None  # [3, H, W] float16
        self._bg_plate_disp: torch.Tensor | None = None  # [H, W] float16
        self._bg_plate_real: torch.Tensor | None = None  # [H, W] bool (True = real previously visible BG!)

    @property
    def current_ceiling_deg(self) -> float:
        return self._ema_delta_max_deg if self._ema_delta_max_deg is not None else self.comfort_cfg.max_shift_deg

    def reset(self) -> None:
        self._ema_delta_max_deg = None
        self._prev_disp_lr = None
        self._prev_rgb_lr = None
        self._prev_snap_fg_lr = None
        self._prev_disp_hr = None
        self._prev_rgb_hr = None
        self._bg_plate_rgb = None
        self._bg_plate_disp = None
        self._bg_plate_real = None

    def _update_comfort_ceiling(self, radial_lr: torch.Tensor) -> ComfortConfig:
        """Compute smoothly-tracked horizon comfort ceiling without floor bias or frame pumping."""
        h_d, w_d = radial_lr.shape
        _, phi_d = erp_angles(h_d, w_d, device=self.device, dtype=torch.float32)
        _, info = compute_auto_comfort_shift(radial_lr, phi_d, config=self.comfort_cfg)
        target_deg = float(info["auto_delta_max_deg"])
        if self._ema_delta_max_deg is None:
            self._ema_delta_max_deg = target_deg
        else:
            self._ema_delta_max_deg = (1.0 - self._ema_alpha) * self._ema_delta_max_deg + self._ema_alpha * target_deg

        return ComfortConfig(
            ipd_m=self.comfort_cfg.ipd_m,
            pole_fade_start_deg=self.comfort_cfg.pole_fade_start_deg,
            pole_fade_end_deg=self.comfort_cfg.pole_fade_end_deg,
            knee_start_deg=self.comfort_cfg.knee_start_deg,
            max_shift_deg=self._ema_delta_max_deg,
            auto_near_percentile=self.comfort_cfg.auto_near_percentile,
            auto_phi_limit_deg=self.comfort_cfg.auto_phi_limit_deg,
            rho_guard_ratio=self.comfort_cfg.rho_guard_ratio,
            far_taper_start_m=self.comfort_cfg.far_taper_start_m,
            far_infinity_m=self.comfort_cfg.far_infinity_m,
        )

    @torch.inference_mode()
    def _temporal_stabilize_disp(
        self, disp_lr: torch.Tensor, rgb_lr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gentle color-gated temporal EMA on native disparity; also returns `motion_t` in [0, 1]."""
        base_alpha = float(self.vcfg.temporal_disp_ema)
        if (
            self._prev_disp_lr is None
            or self._prev_rgb_lr is None
            or self._prev_disp_lr.shape != disp_lr.shape
        ):
            self._prev_disp_lr = disp_lr.clone()
            self._prev_rgb_lr = rgb_lr.clone()
            return disp_lr, torch.ones_like(disp_lr)

        col_diff = (rgb_lr - self._prev_rgb_lr).abs().mean(dim=0)
        # 3x3 max-pool ensures thin moving contours release temporal lock immediately (zero ghost lag!)
        cd_pad = torch.cat((col_diff[:, -1:], col_diff, col_diff[:, :1]), dim=1)[None, None]
        col_diff_dil = F.max_pool2d(F.pad(cd_pad, (0, 0, 1, 1), mode="replicate"), kernel_size=3, stride=1)[0, 0]
        motion_t = ((col_diff_dil - 0.012) / 0.055).clamp(0.0, 1.0)
        if base_alpha >= 0.99:
            smoothed = disp_lr
        else:
            eff_alpha = base_alpha + (0.92 - base_alpha) * motion_t
            smoothed = (1.0 - eff_alpha) * self._prev_disp_lr + eff_alpha * disp_lr

        self._prev_disp_lr = smoothed.clone()
        self._prev_rgb_lr = rgb_lr.clone()
        return smoothed, motion_t

    @torch.inference_mode()
    def _snap_coarse_to_full(
        self,
        radial_lr: torch.Tensor,  # [Hd, Wd]
        rgb_hr: torch.Tensor,  # [3, H, W]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Crisp 3-level original-anchored snapping (1440 -> 2880 -> 3x3 5760) with temporal label hysteresis."""
        d_lr = radial_lr.to(device=self.device, dtype=torch.float32)
        disp_lr = torch.where(torch.isinf(d_lr), torch.zeros_like(d_lr), 1.0 / d_lr.clamp_min(0.20))

        rgb_lr = F.interpolate(
            rgb_hr.unsqueeze(0), size=disp_lr.shape, mode="bilinear", align_corners=False, antialias=True
        ).squeeze(0)
        disp_lr, motion_t = self._temporal_stabilize_disp(disp_lr, rgb_lr)

        if not self.vcfg.snap_edges:
            disp_hr = F.interpolate(disp_lr[None, None], size=(self.h, self.w), mode="bilinear", align_corners=False)[0, 0]
            radial_hr = torch.where(disp_hr <= 1e-4, torch.full_like(disp_hr, float("inf")), 1.0 / disp_hr.clamp_min(1e-5))
            return radial_hr, torch.ones((self.h, self.w), device=self.device, dtype=torch.float32)

        cfg = self.snap_cfg
        # Compute fixed original-anchored ramp eligibility mask ONCE at native depth grid (zero crawl)
        d_max0, d_min0 = _circular_max_min_pool(disp_lr, 3)
        sp0 = d_max0 - d_min0
        is_j0 = (sp0 > cfg.disp_jump_abs) & ((sp0 / (d_max0 + 0.05)) > cfg.disp_jump_rel)
        rel0 = (disp_lr - d_min0) / sp0.clamp_min(1e-6)
        d_max1, d_min1 = _circular_max_min_pool(disp_lr, 1)
        on_cliff1 = (d_max1 - d_min1) > (0.5 * cfg.disp_jump_abs)
        elig_lr = is_j0 & (((rel0 > 0.04) & (rel0 < 0.96)) | on_cliff1)

        # P1-6 FIX: Motion-gated temporal snap-label hysteresis bias (>1 favors prev FG, <1 favors prev BG)
        hyst = float(self.vcfg.snap_temporal_hysteresis)
        prev_bias_lr: torch.Tensor | None = None
        if hyst > 1.01 and self._prev_snap_fg_lr is not None and self._prev_snap_fg_lr.shape == disp_lr.shape:
            # 1.0 on moving pixels, `hyst` on static prev-FG pixels, `1/hyst` on static prev-BG pixels
            static_w = 1.0 - motion_t
            signed_dir = 2.0 * self._prev_snap_fg_lr - 1.0  # +1 for FG, -1 for BG
            prev_bias_lr = torch.exp(math.log(hyst) * static_w * signed_dir)

        # Level 1: 1440x720 (radius=3, soft_ambiguous=True eliminates dark-on-dark binary coin-flips!)
        disp_1, _ = _bimodal_snap_anchored(
            disp_lr,
            _rgb_to_opponent(rgb_lr),
            elig_lr,
            radius=3,
            disp_jump_abs=cfg.disp_jump_abs,
            disp_jump_rel=cfg.disp_jump_rel,
            color_sigma=cfg.color_sigma,
            strip_h=disp_lr.shape[0],
            prev_fg_bias=prev_bias_lr,
            soft_ambiguous=True,
        )
        # Update stored binary FG/BG label map at native depth grid for next frame's hysteresis
        mid0 = 0.5 * (d_max0 + d_min0)
        self._prev_snap_fg_lr = (disp_1 >= mid0).to(torch.float32)

        # Level 2: half-res 2880x1440 (radius=2)
        if self.ldi_w > disp_lr.shape[1]:
            elig_2 = F.interpolate(elig_lr.float()[None, None], size=(self.ldi_h, self.ldi_w), mode="nearest")[0, 0] > 0.5
            d_bilin_2 = F.interpolate(disp_1[None, None], size=(self.ldi_h, self.ldi_w), mode="bilinear", align_corners=False)[0, 0]
            d_near_2 = F.interpolate(disp_1[None, None], size=(self.ldi_h, self.ldi_w), mode="nearest")[0, 0]
            disp_2 = torch.where(elig_2, d_near_2, d_bilin_2)
            rgb_2 = F.interpolate(
                rgb_hr.unsqueeze(0), size=(self.ldi_h, self.ldi_w), mode="bilinear", align_corners=False, antialias=True
            ).squeeze(0)
            bias_2 = (
                F.interpolate(prev_bias_lr[None, None], size=(self.ldi_h, self.ldi_w), mode="bilinear", align_corners=False)[0, 0]
                if prev_bias_lr is not None
                else None
            )
            disp_2, _ = _bimodal_snap_anchored(
                disp_2,
                _rgb_to_opponent(rgb_2),
                elig_2,
                radius=2,
                disp_jump_abs=cfg.disp_jump_abs,
                disp_jump_rel=cfg.disp_jump_rel,
                color_sigma=cfg.color_sigma,
                strip_h=self.ldi_h,
                prev_fg_bias=bias_2,
                soft_ambiguous=True,
            )
        else:
            disp_2 = disp_1

        # Level 3: full output resolution (fast 3x3 radius=1 pass) for pixel-exact silhouettes
        elig_hr = F.interpolate(elig_lr.float()[None, None], size=(self.h, self.w), mode="nearest")[0, 0] > 0.5
        d_bilin_hr = F.interpolate(disp_2[None, None], size=(self.h, self.w), mode="bilinear", align_corners=False)[0, 0]
        d_near_hr = F.interpolate(disp_2[None, None], size=(self.h, self.w), mode="nearest")[0, 0]
        disp_hr = torch.where(elig_hr, d_near_hr, d_bilin_hr)
        bias_hr = (
            F.interpolate(prev_bias_lr[None, None], size=(self.h, self.w), mode="bilinear", align_corners=False)[0, 0]
            if prev_bias_lr is not None
            else None
        )
        disp_hr, _ = _bimodal_snap_anchored(
            disp_hr,
            _rgb_to_opponent(rgb_hr),
            elig_hr,
            radius=1,
            disp_jump_abs=cfg.disp_jump_abs,
            disp_jump_rel=cfg.disp_jump_rel,
            color_sigma=cfg.color_sigma,
            strip_h=1440,
            prev_fg_bias=bias_hr,
            soft_ambiguous=True,
        )

        # Full-res motion-gated temporal silhouette lock (clamps any residual 1-2 px edge jitter!)
        hr_alpha = float(self.vcfg.temporal_disp_hr_ema)
        if hr_alpha < 0.99 and self._prev_disp_hr is not None and self._prev_rgb_hr is not None:
            prev_rgb_f = self._prev_rgb_hr.to(torch.float32)
            diff_hr = (rgb_hr - prev_rgb_f).abs().mean(dim=0)
            # 5x5 max-pool releases temporal lock cleanly around moving heads/hands/helmets
            dh_pad = torch.cat((diff_hr[:, -2:], diff_hr, diff_hr[:, :2]), dim=1)[None, None]
            diff_hr_dil = F.max_pool2d(F.pad(dh_pad, (0, 0, 2, 2), mode="replicate"), kernel_size=5, stride=1)[0, 0]
            mot_hr = ((diff_hr_dil - 0.015) / 0.060).clamp(0.0, 1.0)
            eff_a_hr = hr_alpha + (0.95 - hr_alpha) * mot_hr
            disp_hr = (1.0 - eff_a_hr) * self._prev_disp_hr.to(torch.float32) + eff_a_hr * disp_hr
        self._prev_disp_hr = disp_hr.to(torch.float16)

        # Pure pixel-exact silhouette (fg_dilate_px=0, feather_px=0): analytical sub-pixel AA runs in render_ods_ldi
        alpha_hr = torch.ones((self.h, self.w), device=self.device, dtype=torch.float32)
        radial_hr = torch.where(disp_hr <= 1e-4, torch.full_like(disp_hr, float("inf")), 1.0 / disp_hr.clamp_min(1e-5))
        return radial_hr, alpha_hr

    @torch.inference_mode()
    def _update_temporal_bg_plate(
        self,
        src_rgb: torch.Tensor,  # [3, H, W]
        spatial_bg_rgb: torch.Tensor,  # [3, H, W]
        disp_hr: torch.Tensor,  # [H, W]
        bg_disp_hr: torch.Tensor,  # [H, W]
        fill_hole_hr: torch.Tensor,  # [H, W]
        fg_occ_hr: torch.Tensor,  # [H, W]
        verified_fill: torch.Tensor,  # [H, W]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Maintain a persistent temporal Layer-1 background plate to eliminate 50-Hz fill strobe!

        1. Captures genuine unoccluded background pixels (excluding 4-px cliff halos) as real history
           so when a person moves or sways, true previously-visible rock/foliage appears behind them!
        2. Smooths persistent occluded-band fill temporally with a local background-motion-adaptive
           EMA (`beta=0.10` on static backgrounds like `208`, ramping cleanly to `0.90` on fast
           camera/road motion like `198`), eliminating mirror-candidate switching shimmer!
        """
        base_beta = float(self.vcfg.temporal_bg_plate_ema)
        jump_thr = self.ldi_cfg.disp_jump_thresh

        # Identify clean visible background pixels (excluding holes, foreground interiors, and 4-px cliff halos)
        d_pad = torch.cat((disp_hr[:, -1:], disp_hr, disp_hr[:, :1]), dim=1)
        is_cliff = (torch.maximum(torch.maximum(d_pad[:, :-2], d_pad[:, 1:-1]), d_pad[:, 2:]) - torch.minimum(torch.minimum(d_pad[:, :-2], d_pad[:, 1:-1]), d_pad[:, 2:])) > (0.65 * jump_thr)
        c_pad = torch.cat((is_cliff[:, -4:], is_cliff, is_cliff[:, :4]), dim=1).float()[None, None]
        near_cliff = F.max_pool2d(c_pad, kernel_size=(1, 9), stride=1)[0, 0] > 0.5
        vis_clean_bg = (~fill_hole_hr) & (~fg_occ_hr) & (~near_cliff)

        if (
            base_beta >= 0.99
            or self._bg_plate_rgb is None
            or self._bg_plate_disp is None
            or self._bg_plate_real is None
            or self._prev_rgb_hr is None
        ):
            self._bg_plate_rgb = spatial_bg_rgb.to(torch.float16)
            self._bg_plate_disp = bg_disp_hr.to(torch.float16)
            self._bg_plate_real = vis_clean_bg.clone()
            return spatial_bg_rgb, verified_fill

        prev_plate = self._bg_plate_rgb.to(torch.float32)
        prev_pdisp = self._bg_plate_disp.to(torch.float32)
        prev_preal = self._bg_plate_real
        prev_rgb_f = self._prev_rgb_hr.to(torch.float32)

        # Estimate local background motion strictly on visible clean background pixels (coarse 1/16 grid, ~0.5 ms!)
        # Stationary rocks behind a moving person keep `bg_mot ~ 0.004`, while moving road on `198` gets `bg_mot > 0.08`!
        raw_diff = (src_rgb - prev_rgb_f).abs().mean(dim=0)
        v_f = vis_clean_bg.to(torch.float32)
        ch, cw = max(16, self.h // 16), max(32, self.w // 16)
        num_c = F.interpolate((raw_diff * v_f)[None, None], size=(ch, cw), mode="area")
        den_c = F.interpolate(v_f[None, None], size=(ch, cw), mode="area")
        # Smooth 3x3 on coarse grid so occluded person interiors inherit surrounding background motion!
        num_s = F.avg_pool2d(F.pad(num_c, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        den_s = F.avg_pool2d(F.pad(den_c, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        bg_mot_c = torch.where(den_s > 0.02, num_s / den_s.clamp_min(1e-4), torch.full_like(num_s, 0.04))
        bg_mot_hr = F.interpolate(bg_mot_c, size=(self.h, self.w), mode="bilinear", align_corners=False)[0, 0]

        mot_w = ((bg_mot_hr - 0.012) / 0.050).clamp(0.0, 1.0)  # 0 = static rock, 1 = fast moving road
        eff_beta = base_beta + (0.90 - base_beta) * mot_w

        # Depth compatibility: reuse plate only where stored background depth matches current Layer-1 bg depth
        plate_compat = (prev_pdisp <= bg_disp_hr + 0.08) & (prev_pdisp >= bg_disp_hr - 0.14)
        # If plate holds REAL previously photographed background and scene is static, trust it even more (beta * 0.5)!
        hole_beta = torch.where(prev_preal, eff_beta * 0.5, eff_beta)
        blended_hole = (1.0 - hole_beta.unsqueeze(0)) * prev_plate + hole_beta.unsqueeze(0) * spatial_bg_rgb

        use_plate = fill_hole_hr & plate_compat
        out_bg = torch.where(use_plate.unsqueeze(0), blended_hole, spatial_bg_rgb)
        out_verified = verified_fill | (use_plate & prev_preal)

        # Update persistent plate: refresh visible clean BG with real pixels, persist smoothed fill inside holes!
        next_plate = torch.where(vis_clean_bg.unsqueeze(0), src_rgb, torch.where(fill_hole_hr.unsqueeze(0), out_bg, prev_plate))
        next_pdisp = torch.where(vis_clean_bg, disp_hr, torch.where(use_plate, (1.0 - hole_beta) * prev_pdisp + hole_beta * bg_disp_hr, bg_disp_hr))
        # Clear `real` flag when local background moves fast so stale pixels never stick on motorbike clips!
        keep_real = prev_preal & plate_compat & (mot_w < 0.35)
        next_preal = vis_clean_bg | (fill_hole_hr & keep_real)

        self._bg_plate_rgb = next_plate.to(torch.float16)
        self._bg_plate_disp = next_pdisp.to(torch.float16)
        self._bg_plate_real = next_preal
        return out_bg, out_verified

    @torch.inference_mode()
    def _prepare_smooth_continuous_radial(
        self,
        radial_lr: torch.Tensor,  # [Hd, Wd]
        rgb_hr: torch.Tensor,  # [3, H, W]
    ) -> torch.Tensor:
        """Build temporally-locked, foreground-preserving smooth full-res radial depth for shimmer-free video!

        Applies motion-gated temporal disparity smoothing, soft 1-px foreground max-dilation (pushing
        the smooth continuous transition slightly onto the background so ears, hair, and thin poles
        keep full foreground 3D depth), and circular Gaussian smoothing before bilinear upsampling.
        """
        d_lr = radial_lr.to(device=self.device, dtype=torch.float32)
        disp_lr = torch.where(torch.isinf(d_lr), torch.zeros_like(d_lr), 1.0 / d_lr.clamp_min(0.20))

        rgb_lr = F.interpolate(
            rgb_hr.unsqueeze(0), size=disp_lr.shape, mode="bilinear", align_corners=False, antialias=True
        ).squeeze(0)
        disp_lr, _ = self._temporal_stabilize_disp(disp_lr, rgb_lr)

        dil_w = float(self.vcfg.smooth_fg_dilate_weight)
        if dil_w > 1e-4:
            d_pad = torch.cat((disp_lr[:, -1:], disp_lr, disp_lr[:, :1]), dim=1)[None, None]
            disp_dil = F.max_pool2d(F.pad(d_pad, (0, 0, 1, 1), mode="replicate"), kernel_size=3, stride=1)[0, 0]
            disp_lr = (1.0 - dil_w) * disp_lr + dil_w * disp_dil

        disp_smooth = _circular_gaussian_blur(
            disp_lr,
            radius=int(self.vcfg.smooth_blur_radius),
            sigma=float(self.vcfg.smooth_blur_sigma),
        )
        disp_hr = F.interpolate(disp_smooth[None, None], size=(self.h, self.w), mode="bilinear", align_corners=False)[0, 0]
        return torch.where(disp_hr <= 1e-4, torch.full_like(disp_hr, float("inf")), 1.0 / disp_hr.clamp_min(1e-5))

    @torch.inference_mode()
    def render_frame(
        self,
        rgb_hr: torch.Tensor,  # [3, H, W] float32 in [0, 1] on GPU
        radial_lr: torch.Tensor,  # [Hd, Wd] float32 metric radial depth on GPU
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render one crisp, shimmer-free stereoscopic Over-Under eye pair `(left_rgb, right_rgb)`."""
        eff_comfort = self._update_comfort_ceiling(radial_lr)

        if self.vcfg.render_mode == "smooth" or not self.vcfg.ldi_fill:
            radial_hr = self._prepare_smooth_continuous_radial(radial_lr, rgb_hr)
            fg_delta_hr = comfort_angular_shift(
                radial_hr,
                self.phi_hr,
                config=eff_comfort,
                apply_soft_knee=True,
                auto_delta_max=False,
                apply_far_taper=True,
            )
            out = render_ods_1d(
                rgb_hr,
                radial_hr,
                fg_delta_hr,
                fill_mode="background",
                log_depth_jump_thresh=0.45,
                max_segment_span=6,
            )
            return out.left_rgb, out.right_rgb

        radial_hr, alpha_hr = self._snap_coarse_to_full(radial_lr, rgb_hr)

        fg_delta_hr = comfort_angular_shift(
            radial_hr,
            self.phi_hr,
            config=eff_comfort,
            apply_soft_knee=True,
            auto_delta_max=False,
            apply_far_taper=True,
        )

        (
            bg_radial_hr,
            disp_hr,
            bg_disp_hr,
            hole_hr,
            bg_rim_hr,
            fill_hole_hr,
            fg_occ_hr,
            fill_dl,
            fill_dr,
            max_band_hr,
        ) = _build_video_ldi_geometry(
            rgb_hr,
            radial_hr,
            fg_delta_hr,
            ldi_h=self.ldi_h,
            ldi_w=self.ldi_w,
            max_band_m=self.max_band_m,
            jump_thr=self.ldi_cfg.disp_jump_thresh,
        )
        bg_rgb_spatial, verified_fill = _fill_bg_mirror_1d_hr(
            rgb_hr,
            fill_hole_hr,
            disp_hr,
            bg_disp_hr,
            fill_dl,
            fill_dr,
            jump_thr=self.ldi_cfg.disp_jump_thresh,
        )
        bg_rgb_hr, verified_fill = self._update_temporal_bg_plate(
            rgb_hr,
            bg_rgb_spatial,
            disp_hr,
            bg_disp_hr,
            fill_hole_hr,
            fg_occ_hr,
            verified_fill,
        )
        self._prev_rgb_hr = rgb_hr.to(torch.float16)

        # P1-1 Leak C + P1-3: Hide mixed 2-px outer rim on Layer 0 STRICTLY where a verified fill exists!
        alpha_clean = torch.where(bg_rim_hr & verified_fill, torch.zeros_like(alpha_hr), alpha_hr)

        bg_delta_hr = comfort_angular_shift(
            bg_radial_hr,
            self.phi_hr,
            config=eff_comfort,
            apply_soft_knee=True,
            auto_delta_max=False,
            apply_far_taper=True,
        )

        ldi_hr = TwoLayerLDI(
            fg_rgb=rgb_hr,
            fg_radial_m=radial_hr,
            fg_alpha=alpha_clean,
            bg_rgb=bg_rgb_hr,
            bg_radial_m=bg_radial_hr,
            hole_mask=fill_hole_hr,
            fg_occluder_mask=fg_occ_hr,
            max_band_px=max_band_hr,
        )
        rendered = render_ods_ldi(ldi_hr, fg_delta_hr, bg_delta_hr, max_segment_span=3)
        return rendered.left_rgb, rendered.right_rgb
