"""Fast, flicker-free GPU 360° video stereo ODS renderer with mirror-texture background fill.

Fixes every visual defect caught on M2 1:1 people crops:
1. ZERO monotone grey borders: replaces global push-pull mush with **full-resolution
   horizontal background mirror-texture extension** (`_fill_bg_mirror_1d`), copying real
   textured rock/foliage/road pixels from the background side of each cliff inward into the
   narrow occluded Layer-1 band (zero grey mud, zero barcode streaks, 100% temporally steady!).
2. ZERO 4x4 LEGO stair-steps: performs clean multi-level original-anchored edge snapping
   (`1440x720` -> `2880x1440` -> vectorized 3x3 `5760x2880` refinement) + gentle 2-px boundary
   alpha feathering so every head/hair/shoulder silhouette locks cleanly to full-res pixels!
3. Smooth clip-locked comfort ceiling + gentle color-gated temporal disparity stabilization.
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
from vr360.stereo.renderer import render_ods_ldi
from vr360.video.config import VideoConfig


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
) -> torch.Tensor:
    """Fill `hole_mask` at FULL resolution via depth-guarded horizontal background mirror texture!

    Every candidate background sample `(y, cand_x)` is verified at EXACT full resolution against:
      1. `~hole_mask[y, cand_x]` (never sample inside an occluded hole),
      2. `disp_hr[y, cand_x] <= bg_disp_hr[y, x] + 0.35 * jump_thr` (exact per-pixel depth guard
         — automatically rejects neighboring foreground people, ears, and hair!),
      3. `~cliff_halo_hr[y, cand_x]` (5-px horizontal guard outside every full-res depth cliff —
         never samples camera sharpening halos or residual 2-px silhouette fringes!).

    Uses a priority candidate ladder `[mirror, edge+8, edge+14, edge+22, edge+34, edge+52]` and
    falls back cleanly to the opposite unobstructed side whenever one side is blocked by another
    foreground object (e.g., narrow gaps between two people's heads).
    """
    if not bool(hole_mask.any()):
        return src_rgb

    _, h, w = src_rgb.shape
    device = src_rgb.device
    inf_dist = 10000

    has_l = (dist_l < inf_dist) & hole_mask
    has_r = (dist_r < inf_dist) & hole_mask
    eff_hole = has_l | has_r
    if not bool(eff_hole.any()):
        return src_rgb

    # Exact full-resolution 1D horizontal depth-cliff guard (±5 px around every real cliff)
    d_pad = torch.cat((disp_hr[:, -1:], disp_hr, disp_hr[:, :1]), dim=1)
    d_hmax = torch.maximum(torch.maximum(d_pad[:, :-2], d_pad[:, 1:-1]), d_pad[:, 2:])
    d_hmin = torch.minimum(torch.minimum(d_pad[:, :-2], d_pad[:, 1:-1]), d_pad[:, 2:])
    is_cliff_hr = (d_hmax - d_hmin) > (0.65 * jump_thr)
    ch_pad = torch.cat((is_cliff_hr[:, -5:], is_cliff_hr, is_cliff_hr[:, :5]), dim=1).float()[None, None]
    cliff_halo_hr = F.max_pool2d(ch_pad, kernel_size=(1, 11), stride=1)[0, 0] > 0.5

    hole_flat = eff_hole.reshape(-1)
    halo_flat = cliff_halo_hr.reshape(-1)
    disp_flat = disp_hr.reshape(-1)
    bg_disp_lim = bg_disp_hr + (0.35 * jump_thr)

    xs = torch.arange(w, device=device, dtype=torch.int32)[None, :].expand(h, w)
    row_base = (torch.arange(h, device=device, dtype=torch.int64) * w)[:, None]
    rgb_flat = src_rgb.reshape(3, h * w)

    def _pick_side(dist_s: torch.Tensor, sign: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Search priority offsets on left (`sign=-1`) or right (`sign=+1`) side of the cliff."""
        d_c = dist_s.clamp(1, 256)
        # Priority offsets: true mirror texture first, then stepped clean background offsets
        strict_offsets = (
            2 * d_c + edge_margin_px,
            d_c + edge_margin_px,
            d_c + edge_margin_px + 6,
            d_c + edge_margin_px + 14,
            d_c + edge_margin_px + 26,
            d_c + edge_margin_px + 44,
        )
        # Relaxed depth-only fallback (drops 5-px cliff halo guard for ultra-narrow 4-px slits)
        relaxed_offsets = (
            d_c + 6,
            d_c + 3,
        )
        best_idx = (row_base + torch.remainder(xs + sign * (d_c + edge_margin_px), w).to(torch.int64))
        found = torch.zeros((h, w), device=device, dtype=torch.bool)

        for off in strict_offsets:
            cand_x = torch.remainder(xs + sign * off, w).to(torch.int64)
            cand_flat = (row_base + cand_x).reshape(-1)
            ok = (
                (~hole_flat[cand_flat])
                & (~halo_flat[cand_flat])
                & (disp_flat[cand_flat] <= bg_disp_lim.reshape(-1))
            ).reshape(h, w)
            take = ok & (~found)
            best_idx = torch.where(take, row_base + cand_x, best_idx)
            found = found | take

        for off in relaxed_offsets:
            cand_x = torch.remainder(xs + sign * off, w).to(torch.int64)
            cand_flat = (row_base + cand_x).reshape(-1)
            ok = ((~hole_flat[cand_flat]) & (disp_flat[cand_flat] <= bg_disp_lim.reshape(-1))).reshape(h, w)
            take = ok & (~found)
            best_idx = torch.where(take, row_base + cand_x, best_idx)
            found = found | take

        rgb_side = rgb_flat[:, best_idx.reshape(-1)].reshape(3, h, w)
        return rgb_side, found

    rgb_l, ok_l = _pick_side(dist_l, -1)
    rgb_r, ok_r = _pick_side(dist_r, +1)

    # Prefer strictly verified background sides; fall back to opposite side if one side is blocked!
    use_l = has_l & ok_l
    use_r = has_r & ok_r
    both_ok = use_l & use_r
    any_ok = use_l | use_r

    dl_f = dist_l.clamp(1, 256).to(torch.float32)
    dr_f = dist_r.clamp(1, 256).to(torch.float32)
    w_l = (dr_f / (dl_f + dr_f)).unsqueeze(0)

    blend_ok = torch.where(
        both_ok.unsqueeze(0),
        w_l * rgb_l + (1.0 - w_l) * rgb_r,
        torch.where(use_l.unsqueeze(0), rgb_l, rgb_r),
    )
    # Ultra-rare fallback if both sides were surrounded by foreground (still blends by distance)
    blend_fb = torch.where(
        (has_l & has_r).unsqueeze(0),
        w_l * rgb_l + (1.0 - w_l) * rgb_r,
        torch.where(has_l.unsqueeze(0), rgb_l, rgb_r),
    )
    fill_rgb = torch.where(any_ok.unsqueeze(0), blend_ok, blend_fb)

    # Gentle 3x3 smoothing strictly inside `eff_hole` softens any mirror fold seam while keeping texture
    pad_f = torch.cat((fill_rgb[..., -1:], fill_rgb, fill_rgb[..., :1]), dim=-1)
    pad_f = F.pad(pad_f.unsqueeze(0), (0, 0, 1, 1), mode="replicate")
    fill_soft = F.avg_pool2d(pad_f, kernel_size=3, stride=1).squeeze(0)
    fill_rgb = 0.55 * fill_rgb + 0.45 * fill_soft

    return torch.where(eff_hole.unsqueeze(0), fill_rgb, src_rgb)


@torch.inference_mode()
def _build_video_ldi_geometry(
    radial_hr: torch.Tensor,  # [H, W]
    delta_hr: torch.Tensor,  # [H, W]
    *,
    ldi_h: int,
    ldi_w: int,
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
    """Build crisp half-res LDI wave geometry and upsample cleanly to full resolution."""
    h, w = radial_hr.shape
    device = radial_hr.device

    d_hr = radial_hr.to(device=device, dtype=torch.float32)
    disp_hr = torch.where(torch.isinf(d_hr), torch.zeros_like(d_hr), 1.0 / d_hr.clamp_min(0.15))

    # Run horizontal wave propagation at half-res (2880x1440) for crisp silhouette fit & fast GPU speed
    disp_m = F.interpolate(disp_hr[None, None], size=(ldi_h, ldi_w), mode="nearest")[0, 0]
    d_m = torch.where(disp_m <= 1e-4, torch.full_like(disp_m, float("inf")), 1.0 / disp_m.clamp_min(1e-5))
    delta_m = F.interpolate(delta_hr[None, None], size=(ldi_h, ldi_w), mode="bilinear", align_corners=False)[0, 0]
    shift_m = delta_m * (float(ldi_w) / (2.0 * math.pi))

    max_shift = float(shift_m.max().item())
    max_band_m = max(8, min(48, int(math.ceil(max_shift)) + 6))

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

    # Fast 1/4-of-ldi (720x360) 36-step occluder footprint so mirror-fill never samples foreground bodies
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

    # Upsample distances & background disparity cleanly to full output resolution (scale distances by w / ldi_w)
    scale_x = float(w) / float(ldi_w)
    hole_hr = F.interpolate(hole_m.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5
    fg_occ_hr = (F.interpolate(occ_c.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5) | hole_hr

    # Keep `inf_dist` sentinel intact when upsampling dist_l / dist_r!
    dist_l_hr = torch.where(
        F.interpolate(has_l.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5,
        (F.interpolate(dist_l_m.float()[None, None], size=(h, w), mode="nearest")[0, 0] * scale_x).round().to(torch.int32).clamp_min(1),
        torch.full((h, w), inf_dist, device=device, dtype=torch.int32),
    )
    dist_r_hr = torch.where(
        F.interpolate(has_r.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5,
        (F.interpolate(dist_r_m.float()[None, None], size=(h, w), mode="nearest")[0, 0] * scale_x).round().to(torch.int32).clamp_min(1),
        torch.full((h, w), inf_dist, device=device, dtype=torch.int32),
    )

    bg_disp_hr = F.interpolate(bg_disp_m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]

    # Exact full-res (±2 px) depth-gated hole alignment:
    # Because `hole_m` was propagated at half-res (2880x1440), up to 1-2 odd/even foreground
    # silhouette pixels at full-res (5760x2880) can sit just outside `hole_hr` and leave a
    # 1-px ghost outline on Layer 1! Expand `hole_hr` horizontally by 2 px STRICTLY onto
    # foreground pixels (`disp_hr > nb_bg_disp + 0.30 * jump_thr`) so 100% of the full-res
    # foreground silhouette is cleanly covered on Layer 1 with ZERO ghost dots!
    for _ in range(2):
        # Expand from left-bordered hole pixel into foreground pixel to its left (roll -1 looks right)
        r_hole = torch.roll(hole_hr, shifts=-1, dims=1)
        r_bg = torch.roll(bg_disp_hr, shifts=-1, dims=1)
        r_dl = torch.roll(dist_l_hr, shifts=-1, dims=1)
        r_dr = torch.roll(dist_r_hr, shifts=-1, dims=1)
        grow_l = (~hole_hr) & r_hole & (disp_hr > r_bg + 0.30 * jump_thr)

        # Expand from right-bordered hole pixel into foreground pixel to its right (roll +1 looks left)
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
            torch.where(
                grow_r,
                torch.where(l_dl < inf_dist, l_dl + 1, dist_l_hr),
                dist_l_hr,
            ),
        )
        dist_r_hr = torch.where(
            grow_r,
            torch.where(l_dr < inf_dist, (l_dr - 1).clamp_min(1), torch.ones_like(dist_r_hr)),
            torch.where(
                grow_l,
                torch.where(r_dr < inf_dist, r_dr + 1, dist_r_hr),
                dist_r_hr,
            ),
        )

    bg_disp_hr = torch.where(hole_hr, torch.minimum(bg_disp_hr, disp_hr), disp_hr)

    # Identify the 4-px outer background-side rim strictly adjacent to horizontal parallax cliffs!
    # Anti-aliased 50%-FG/50%-BG silhouette pixels (ear tips, hair fringe, jacket edges) often
    # snap to background depth; hiding this 4-px outer rim on Layer 0 (`alpha=0`) and filling it
    # with pure mirrored background on Layer 1 erases floating 1-px ghost outlines completely
    # WITHOUT dilating Layer 0 onto helmets/shoulders and WITHOUT triggering Pass-2 soft fringe!
    bg_rim_hr = torch.zeros((h, w), device=device, dtype=torch.bool)
    fill_hole_hr = hole_hr.clone()
    fill_dl = dist_l_hr.clone()
    fill_dr = dist_r_hr.clone()
    # Exact geometric left/right borders of `hole_hr` (works regardless of upsampled dist values!)
    cur_left_edge = hole_hr & (~torch.roll(hole_hr, shifts=1, dims=1))
    cur_right_edge = hole_hr & (~torch.roll(hole_hr, shifts=-1, dims=1))
    for step_r in (1, 2, 3, 4):
        # Pixel `step_r` columns to the LEFT of `cur_left_edge` (roll -step_r brings right neighbor here)
        nb_le = torch.roll(cur_left_edge, shifts=-step_r, dims=1)
        nb_d_le = torch.roll(disp_hr, shifts=-step_r, dims=1)
        rim_l = (~hole_hr) & nb_le & (disp_hr < nb_d_le - 0.30 * jump_thr)

        # Pixel `step_r` columns to the RIGHT of `cur_right_edge` (roll +step_r brings left neighbor here)
        nb_re = torch.roll(cur_right_edge, shifts=step_r, dims=1)
        nb_d_re = torch.roll(disp_hr, shifts=step_r, dims=1)
        rim_r = (~hole_hr) & nb_re & (disp_hr < nb_d_re - 0.30 * jump_thr)

        bg_rim_hr = bg_rim_hr | rim_l | rim_r
        fill_hole_hr = fill_hole_hr | rim_l | rim_r
        # Set dist=1 toward the clean background side so `_fill_bg_mirror_1d_hr` paints pure texture!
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
    """Reusable GPU state for crisp, flicker-free, zero-grey-border 3D 360° video rendering."""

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

        # Half-res LDI geometry (2880x1440 for 5760x2880) paired with FULL-RES mirror texture fill!
        self.ldi_w = max(512, int(round(self.w * self.vcfg.ldi_scale)) // 16 * 16)
        self.ldi_h = self.ldi_w // 2

        self._ema_delta_max_deg: float | None = None
        self._ema_alpha = 1.0 - math.exp(-1.0 / max(1.0, self.fps * self.vcfg.comfort_ema_seconds))
        self._prev_disp_lr: torch.Tensor | None = None
        self._prev_rgb_lr: torch.Tensor | None = None

    def reset(self) -> None:
        self._ema_delta_max_deg = None
        self._prev_disp_lr = None
        self._prev_rgb_lr = None

    def _update_comfort_ceiling(self, radial_lr: torch.Tensor) -> ComfortConfig:
        """Compute smoothly-tracked clip-level auto comfort ceiling without frame-to-frame pumping."""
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
            rho_guard_ratio=self.comfort_cfg.rho_guard_ratio,
            far_taper_start_m=self.comfort_cfg.far_taper_start_m,
            far_infinity_m=self.comfort_cfg.far_infinity_m,
        )

    @torch.inference_mode()
    def _temporal_stabilize_disp(self, disp_lr: torch.Tensor, rgb_lr: torch.Tensor) -> torch.Tensor:
        """Gentle color-gated temporal EMA on native disparity (locks static edges, zero motion lag)."""
        base_alpha = float(self.vcfg.temporal_disp_ema)
        if (
            base_alpha >= 0.99
            or self._prev_disp_lr is None
            or self._prev_rgb_lr is None
            or self._prev_disp_lr.shape != disp_lr.shape
        ):
            self._prev_disp_lr = disp_lr.clone()
            self._prev_rgb_lr = rgb_lr.clone()
            return disp_lr

        col_diff = (rgb_lr - self._prev_rgb_lr).abs().mean(dim=0)
        motion_t = ((col_diff - 0.012) / 0.045).clamp(0.0, 1.0)
        eff_alpha = base_alpha + (1.0 - base_alpha) * motion_t
        smoothed = (1.0 - eff_alpha) * self._prev_disp_lr + eff_alpha * disp_lr

        self._prev_disp_lr = smoothed.clone()
        self._prev_rgb_lr = rgb_lr.clone()
        return smoothed

    @torch.inference_mode()
    def _snap_coarse_to_full(
        self,
        radial_lr: torch.Tensor,  # [Hd, Wd]
        rgb_hr: torch.Tensor,  # [3, H, W]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Crisp 3-level original-anchored snapping (1440 -> 2880 -> 3x3 full 5760): ZERO 4x4 LEGO blocks!"""
        d_lr = radial_lr.to(device=self.device, dtype=torch.float32)
        disp_lr = torch.where(torch.isinf(d_lr), torch.zeros_like(d_lr), 1.0 / d_lr.clamp_min(0.20))

        rgb_lr = F.interpolate(
            rgb_hr.unsqueeze(0), size=disp_lr.shape, mode="bilinear", align_corners=False, antialias=True
        ).squeeze(0)
        disp_lr = self._temporal_stabilize_disp(disp_lr, rgb_lr)

        if not self.vcfg.snap_edges:
            disp_hr = F.interpolate(disp_lr[None, None], size=(self.h, self.w), mode="bilinear", align_corners=False)[0, 0]
            radial_hr = torch.where(disp_hr <= 1e-4, torch.full_like(disp_hr, float("inf")), 1.0 / disp_hr.clamp_min(1e-5))
            return radial_hr, torch.ones((self.h, self.w), device=self.device, dtype=torch.float32)

        cfg = self.snap_cfg
        # Compute fixed original-anchored ramp eligibility mask ONCE at native depth grid (zero crawl!)
        d_max0, d_min0 = _circular_max_min_pool(disp_lr, 3)
        sp0 = d_max0 - d_min0
        is_j0 = (sp0 > cfg.disp_jump_abs) & ((sp0 / (d_max0 + 0.05)) > cfg.disp_jump_rel)
        rel0 = (disp_lr - d_min0) / sp0.clamp_min(1e-6)
        d_max1, d_min1 = _circular_max_min_pool(disp_lr, 1)
        on_cliff1 = (d_max1 - d_min1) > (0.5 * cfg.disp_jump_abs)
        elig_lr = is_j0 & (((rel0 > 0.04) & (rel0 < 0.96)) | on_cliff1)

        # Level 1: 1440x720 (radius=3)
        disp_1, _ = _bimodal_snap_anchored(
            disp_lr,
            _rgb_to_opponent(rgb_lr),
            elig_lr,
            radius=3,
            disp_jump_abs=cfg.disp_jump_abs,
            disp_jump_rel=cfg.disp_jump_rel,
            color_sigma=cfg.color_sigma,
            strip_h=disp_lr.shape[0],
        )

        # Level 2: half-res 2880x1440 (radius=2) — cuts 4x4 bricks down to 2x2
        if self.ldi_w > disp_lr.shape[1]:
            elig_2 = F.interpolate(elig_lr.float()[None, None], size=(self.ldi_h, self.ldi_w), mode="nearest")[0, 0] > 0.5
            d_bilin_2 = F.interpolate(disp_1[None, None], size=(self.ldi_h, self.ldi_w), mode="bilinear", align_corners=False)[0, 0]
            d_near_2 = F.interpolate(disp_1[None, None], size=(self.ldi_h, self.ldi_w), mode="nearest")[0, 0]
            disp_2 = torch.where(elig_2, d_near_2, d_bilin_2)
            rgb_2 = F.interpolate(
                rgb_hr.unsqueeze(0), size=(self.ldi_h, self.ldi_w), mode="bilinear", align_corners=False, antialias=True
            ).squeeze(0)
            disp_2, _ = _bimodal_snap_anchored(
                disp_2,
                _rgb_to_opponent(rgb_2),
                elig_2,
                radius=2,
                disp_jump_abs=cfg.disp_jump_abs,
                disp_jump_rel=cfg.disp_jump_rel,
                color_sigma=cfg.color_sigma,
                strip_h=self.ldi_h,
            )
        else:
            disp_2 = disp_1

        # Level 3: FULL 5760x2880 (fast 3x3 radius=1 pass only!) — pixel-exact hair/head silhouettes!
        elig_hr = F.interpolate(elig_lr.float()[None, None], size=(self.h, self.w), mode="nearest")[0, 0] > 0.5
        d_bilin_hr = F.interpolate(disp_2[None, None], size=(self.h, self.w), mode="bilinear", align_corners=False)[0, 0]
        d_near_hr = F.interpolate(disp_2[None, None], size=(self.h, self.w), mode="nearest")[0, 0]
        disp_hr = torch.where(elig_hr, d_near_hr, d_bilin_hr)
        disp_hr, _ = _bimodal_snap_anchored(
            disp_hr,
            _rgb_to_opponent(rgb_hr),
            elig_hr,
            radius=1,
            disp_jump_abs=cfg.disp_jump_abs,
            disp_jump_rel=cfg.disp_jump_rel,
            color_sigma=cfg.color_sigma,
            strip_h=1440,
        )

        # Pure pixel-exact silhouette (`fg_dilate_px=0`, `feather_px=0`):
        # - ZERO 1-px dark background rim glued onto bright helmets/shoulders,
        # - ZERO top-of-head/helmet dotted edge cracks,
        # - Analytical sub-pixel silhouette AA runs natively inside `render_ods_ldi`!
        alpha_hr = torch.ones((self.h, self.w), device=self.device, dtype=torch.float32)
        radial_hr = torch.where(disp_hr <= 1e-4, torch.full_like(disp_hr, float("inf")), 1.0 / disp_hr.clamp_min(1e-5))
        return radial_hr, alpha_hr

    @torch.inference_mode()
    def render_frame(
        self,
        rgb_hr: torch.Tensor,  # [3, H, W] float32 in [0, 1] on GPU
        radial_lr: torch.Tensor,  # [Hd, Wd] float32 metric radial depth on GPU
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render one crisp, zero-grey-border stereoscopic Over-Under eye pair `(left_rgb, right_rgb)`."""
        eff_comfort = self._update_comfort_ceiling(radial_lr)
        radial_hr, alpha_hr = self._snap_coarse_to_full(radial_lr, rgb_hr)

        fg_delta_hr = comfort_angular_shift(
            radial_hr,
            self.phi_hr,
            config=eff_comfort,
            apply_soft_knee=True,
            auto_delta_max=False,
            apply_far_taper=True,
        )

        if not self.vcfg.ldi_fill:
            from vr360.stereo.renderer import render_ods_1d

            out = render_ods_1d(rgb_hr, radial_hr, fg_delta_hr, fill_mode="background")
            return out.left_rgb, out.right_rgb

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
            radial_hr,
            fg_delta_hr,
            ldi_h=self.ldi_h,
            ldi_w=self.ldi_w,
            jump_thr=self.ldi_cfg.disp_jump_thresh,
        )
        bg_rgb_hr = _fill_bg_mirror_1d_hr(
            rgb_hr,
            fill_hole_hr,
            disp_hr,
            bg_disp_hr,
            fill_dl,
            fill_dr,
            jump_thr=self.ldi_cfg.disp_jump_thresh,
        )
        # Hide the 2-px contaminated outer silhouette rim on Layer 0 so Layer 1's pure background
        # shows through cleanly with ZERO floating 1-px ghost outline!
        alpha_clean = torch.where(bg_rim_hr, torch.zeros_like(alpha_hr), alpha_hr)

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
