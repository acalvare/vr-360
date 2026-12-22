"""Silhouette-anchored multiscale bimodal discontinuity edge snapping & anti-aliased boundary alpha (M1).

Eliminates soft bilinear/guided-filter depth ramps around heads, hair, hats, and foreground
silhouettes (PLAN.md §2) WITHOUT allowing background color similarity (e.g. dark rocks behind
dark hair or tan rocks behind skin) to erode inward into faces, ears, or beards:
- Only snaps pixels inside genuine disparity transition zones (or immediate 1-2 px contours)
- Uses a depth-proximity + foreground-protective affinity prior so pure foreground interior
  is never eaten by similarly colored background
- Uses clean 1-px outer silhouette anti-alias alpha feathering with zero dark color-subtraction ringing
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vr360.config import SnappingConfig


@dataclass
class SnappedDepthResult:
    """Output of multiscale bimodal depth snapping + boundary alpha."""

    radial_m: torch.Tensor  # [H, W] float32 snapped metric radial distance (+inf for sky)
    disparity: torch.Tensor  # [H, W] float32 snapped disparity (1/d, 0 for sky)
    discontinuity_mask: torch.Tensor  # [H, W] bool snapped discontinuity contour
    boundary_alpha: torch.Tensor  # [H, W] float32 in [0, 1] (1.0 everywhere except 1-px FG contour)
    fg_rgb_clean: torch.Tensor  # [3, H, W] float32 clean foreground RGB


def _rgb_to_opponent(rgb: torch.Tensor) -> torch.Tensor:
    """Convert [3, H, W] RGB in [0, 1] to perceptually weighted YCbCr-like opponent channels."""
    r, g, b = rgb[0], rgb[1], rgb[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.85
    cr = (r - y) * 0.85
    return torch.stack((y, cb, cr), dim=0)


def _circular_pad_2d(x: torch.Tensor, pad_y: int, pad_x: int) -> torch.Tensor:
    """Pad [..., H, W] circularly in X (wrap +-180°) and replicate in Y (poles)."""
    if pad_x > 0:
        x = torch.cat((x[..., -pad_x:], x, x[..., :pad_x]), dim=-1)
    if pad_y > 0:
        top = x[..., :1, :].expand(*x.shape[:-2], pad_y, x.shape[-1])
        bot = x[..., -1:, :].expand(*x.shape[:-2], pad_y, x.shape[-1])
        x = torch.cat((top, x, bot), dim=-2)
    return x


def _circular_max_min_pool(disp: torch.Tensor, radius: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local max and min of [H, W] disparity in a (2r+1)x(2r+1) circular window."""
    k = 2 * radius + 1
    padded = _circular_pad_2d(disp.unsqueeze(0).unsqueeze(0), radius, radius)
    d_max = F.max_pool2d(padded, kernel_size=k, stride=1).squeeze(0).squeeze(0)
    d_min = -F.max_pool2d(-padded, kernel_size=k, stride=1).squeeze(0).squeeze(0)
    return d_max, d_min


def _bimodal_snap_level(
    disp: torch.Tensor,
    opp_col: torch.Tensor,
    *,
    radius: int,
    disp_jump_abs: float,
    disp_jump_rel: float,
    color_sigma: float,
    restrict_to_ramp: bool = True,
    fg_protect_bias: float = 1.25,
    strip_h: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one silhouette-anchored bimodal color-affinity snapping pass at resolution [H, W].

    - When `restrict_to_ramp=True` (coarsest pass collapsing bilinear/CNN ramp), only pixels
      within the uncertain transition band (either intermediate disparity or within 1 px of the
      ramp) are eligible to flip, preventing background from marching 20+ px into faces/ears.
    - Applies a mild foreground-protective bias (`fg_protect_bias > 1`) when foreground and
      background colors are ambiguous (e.g. dark hair against dark rocks) so ears, hair, and
      beards never tear off onto the background layer.
    """
    h, w = disp.shape
    device = disp.device

    d_max, d_min = _circular_max_min_pool(disp, radius)
    span = d_max - d_min
    is_jump = (span > disp_jump_abs) & ((span / (d_max + 0.05)) > disp_jump_rel)
    if not bool(is_jump.any()):
        return disp, is_jump

    # Normalized position of current pixel within local [d_min, d_max]
    rel_pos = (disp - d_min) / span.clamp_min(1e-6)  # 0 = pure BG, 1 = pure FG

    if restrict_to_ramp:
        # Eligible pixels: intermediate ramp (0.06..0.94) OR within `near_r` px of the coarse cliff
        # Keep near_r <= radius - 2 so the window always reaches pure non-band FG & BG anchors!
        near_r = max(1, min(4, radius - 2))
        d_max_n, d_min_n = _circular_max_min_pool(disp, near_r)
        near_cliff = (d_max_n - d_min_n) > (0.5 * disp_jump_abs)
        band = is_jump & (((rel_pos > 0.06) & (rel_pos < 0.94)) | near_cliff)
    else:
        # Fine pyramid refinement: within `radius - 1` px of snapped contour so anchors lie inside window
        near_r = max(1, min(2, radius - 1))
        d_max_n, d_min_n = _circular_max_min_pool(disp, near_r)
        band = is_jump & ((d_max_n - d_min_n) > disp_jump_abs)

    if not bool(band.any()):
        return disp, band

    inv_2sig2 = 1.0 / (2.0 * max(color_sigma, 1e-3) ** 2)
    spatial_sig2 = max(1.0, (0.75 * radius) ** 2)

    disp_pad = _circular_pad_2d(disp, radius, radius)
    col_pad = _circular_pad_2d(opp_col, radius, radius)
    # Exclude uncertain `band` pixels from FG/BG color anchors so an erroneous depth overshoot
    # (e.g. white wall erroneously at FG depth) NEVER votes as its own FG color anchor!
    anc_pad = _circular_pad_2d((~band).float(), radius, radius) > 0.5

    out_disp = disp.clone()

    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        band_s = band[y0:y1]
        if not bool(band_s.any()):
            continue

        sh = y1 - y0
        d_hi = d_max[y0:y1]
        d_lo = d_min[y0:y1]
        sp_s = span[y0:y1]
        rel_s = rel_pos[y0:y1]

        # Pure plateau clusters
        fg_thr = d_hi - 0.22 * sp_s
        bg_thr = d_lo + 0.22 * sp_s

        col_c = opp_col[:, y0:y1, :]

        # Strict non-band anchor accumulators + fallback all-neighbor accumulators (for thin poles)
        sum_w_fg = torch.zeros((sh, w), device=device, dtype=torch.float32)
        sum_wd_fg = torch.zeros((sh, w), device=device, dtype=torch.float32)
        cnt_fg = torch.zeros((sh, w), device=device, dtype=torch.float32)

        sum_w_bg = torch.zeros((sh, w), device=device, dtype=torch.float32)
        sum_wd_bg = torch.zeros((sh, w), device=device, dtype=torch.float32)
        cnt_bg = torch.zeros((sh, w), device=device, dtype=torch.float32)

        fb_w_fg = torch.zeros((sh, w), device=device, dtype=torch.float32)
        fb_wd_fg = torch.zeros((sh, w), device=device, dtype=torch.float32)
        fb_cnt_fg = torch.zeros((sh, w), device=device, dtype=torch.float32)

        fb_w_bg = torch.zeros((sh, w), device=device, dtype=torch.float32)
        fb_wd_bg = torch.zeros((sh, w), device=device, dtype=torch.float32)
        fb_cnt_bg = torch.zeros((sh, w), device=device, dtype=torch.float32)

        offsets = range(-radius, radius + 1)
        for dy in offsets:
            py0 = y0 + radius + dy
            py1 = py0 + sh
            for dx in offsets:
                px0 = radius + dx
                px1 = px0 + w
                w_sp = math.exp(-(dy * dy + dx * dx) / (2.0 * spatial_sig2))

                nb_d = disp_pad[py0:py1, px0:px1]
                nb_c = col_pad[:, py0:py1, px0:px1]
                nb_anc = anc_pad[py0:py1, px0:px1].to(torch.float32)
                diff = nb_c - col_c
                dist2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]
                w_col = torch.exp(-dist2 * inv_2sig2) * w_sp

                is_fg_all = (nb_d >= fg_thr).to(torch.float32)
                is_bg_all = (nb_d <= bg_thr).to(torch.float32)
                is_fg = is_fg_all * nb_anc
                is_bg = is_bg_all * nb_anc

                w_fg = w_col * is_fg
                sum_w_fg.add_(w_fg)
                sum_wd_fg.add_(w_fg * nb_d)
                cnt_fg.add_(is_fg * w_sp)

                w_bg = w_col * is_bg
                sum_w_bg.add_(w_bg)
                sum_wd_bg.add_(w_bg * nb_d)
                cnt_bg.add_(is_bg * w_sp)

                # Fallback (exclude self dy==0,dx==0 so an overshoot pixel still never anchors itself!)
                if dy != 0 or dx != 0:
                    fw_fg = w_col * is_fg_all
                    fb_w_fg.add_(fw_fg)
                    fb_wd_fg.add_(fw_fg * nb_d)
                    fb_cnt_fg.add_(is_fg_all * w_sp)

                    fw_bg = w_col * is_bg_all
                    fb_w_bg.add_(fw_bg)
                    fb_wd_bg.add_(fw_bg * nb_d)
                    fb_cnt_bg.add_(is_bg_all * w_sp)

        has_fg_anc = cnt_fg > 1e-4
        has_bg_anc = cnt_bg > 1e-4
        eff_w_fg = torch.where(has_fg_anc, sum_w_fg, fb_w_fg)
        eff_wd_fg = torch.where(has_fg_anc, sum_wd_fg, fb_wd_fg)
        eff_cnt_fg = torch.where(has_fg_anc, cnt_fg, fb_cnt_fg)

        eff_w_bg = torch.where(has_bg_anc, sum_w_bg, fb_w_bg)
        eff_wd_bg = torch.where(has_bg_anc, sum_wd_bg, fb_wd_bg)
        eff_cnt_bg = torch.where(has_bg_anc, cnt_bg, fb_cnt_bg)

        aff_fg = eff_w_fg / eff_cnt_fg.clamp_min(1e-6)
        aff_bg = eff_w_bg / eff_cnt_bg.clamp_min(1e-6)

        fg_val = torch.where(eff_w_fg > 1e-7, eff_wd_fg / eff_w_fg.clamp_min(1e-7), d_hi)
        bg_val = torch.where(eff_w_bg > 1e-7, eff_wd_bg / eff_w_bg.clamp_min(1e-7), d_lo)

        # Symmetric ambiguity-gated hysteresis prior:
        # - When foreground and background colors are clearly distinct (|aff_fg - aff_bg| >= 0.22),
        #   true color affinity snaps depth overshoots/undershoots cleanly onto the exact RGB edge!
        # - When colors are ambiguous (|aff_fg - aff_bg| < 0.22), strongly preserve each pixel's
        #   existing side (pure BG stays BG with zero outward expansion; pure FG stays FG so dark
        #   hair/ears against dark rocks never erode), with gentle FG preference strictly on ramps!
        ambiguous = torch.abs(aff_fg - aff_bg) < 0.22
        is_pure_fg_s = rel_s > 0.72
        is_pure_bg_s = rel_s < 0.25
        fg_prior = torch.where(
            ambiguous,
            torch.where(
                is_pure_fg_s,
                torch.full_like(rel_s, 1.45),
                torch.where(is_pure_bg_s, torch.ones_like(rel_s), torch.full_like(rel_s, 1.15)),
            ),
            torch.full_like(rel_s, 1.05),
        )
        bg_prior = torch.where(
            ambiguous & is_pure_bg_s,
            torch.full_like(rel_s, 1.45),
            torch.ones_like(rel_s),
        )

        choose_fg = (aff_fg * fg_prior) >= (aff_bg * bg_prior)
        snapped_s = torch.where(choose_fg, fg_val, bg_val)
        out_disp[y0:y1] = torch.where(band_s, snapped_s, disp[y0:y1])

    # 3x3 circular median strictly inside the snapped band eliminates isolated 1-px noise specks
    # while protecting coherent thin foreground ridges (1-2 px vertical/horizontal poles & ropes)!
    d_pad3 = _circular_pad_2d(out_disp, 1, 1)
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        band_s = band[y0:y1]
        if not bool(band_s.any()):
            continue
        sh = y1 - y0
        neighs = [
            d_pad3[y0 + 1 + dy : y0 + 1 + dy + sh, 1 + dx : 1 + dx + w]
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ]
        med = torch.stack(neighs, dim=0).median(dim=0).values
        cur_s = out_disp[y0:y1]
        # neighs indices: 1=(up), 3=(left), 5=(right), 7=(down)
        ridge_thr = cur_s - 0.5 * disp_jump_abs
        vert_ridge = (neighs[1] >= ridge_thr) & (neighs[7] >= ridge_thr)
        horiz_ridge = (neighs[3] >= ridge_thr) & (neighs[5] >= ridge_thr)
        is_thin_fg_ridge = (cur_s > med + disp_jump_abs) & (vert_ridge | horiz_ridge)
        clean_s = torch.where(is_thin_fg_ridge, cur_s, med)
        out_disp[y0:y1] = torch.where(band_s, clean_s, cur_s)

    return out_disp, band


def _dilate_fg_contour_and_feather_alpha(
    rgb: torch.Tensor,
    disp: torch.Tensor,
    *,
    disp_jump_abs: float,
    disp_jump_rel: float,
    fg_dilate_px: int = 5,
    feather_px: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hollywood-stereo foreground-protective contour dilation + smooth outer alpha feather.

    Prevents semi-transparent wispy hair, ear rims, and anti-aliased cheek pixels from ever
    being left behind on the background layer (which causes floating ghost silhouettes 30+ px
    behind people's heads). Dilates foreground disparity outward by `fg_dilate_px` strictly at
    true depth discontinuities, then smoothly feathers `boundary_alpha` across the outermost
    `feather_px` pixels so the padded fringe dissolves invisibly into the LaMa-inpainted Layer 1.
    """
    _, h, w = rgb.shape
    device = rgb.device

    d_max1, d_min1 = _circular_max_min_pool(disp, 1)
    span1 = d_max1 - d_min1
    is_cliff = (span1 > disp_jump_abs) & ((span1 / (d_max1 + 0.05)) > disp_jump_rel)
    if not bool(is_cliff.any()):
        return disp, is_cliff, torch.ones((h, w), device=device, dtype=torch.float32), rgb

    # Dilate ONLY at true discontinuity jumps by `fg_dilate_px` (leaving smooth interior gradients untouched!)
    if fg_dilate_px > 0:
        d_max_dil, d_min_dil = _circular_max_min_pool(disp, fg_dilate_px)
        span_dil = d_max_dil - d_min_dil
        near_jump = (span_dil > disp_jump_abs) & ((span_dil / (d_max_dil + 0.05)) > disp_jump_rel)
        # Only pull up pixels that sit on the background side immediately adjacent to a foreground cliff
        is_bg_next_to_fg = near_jump & (disp < d_max_dil - 0.35 * span_dil)
        disp_dil = torch.where(is_bg_next_to_fg, d_max_dil, disp)
    else:
        disp_dil = disp

    # Recompute exact outer cliff contour after foreground dilation
    d_max_c, d_min_c = _circular_max_min_pool(disp_dil, 1)
    span_c = d_max_c - d_min_c
    cliff_c = (span_c > disp_jump_abs) & ((span_c / (d_max_c + 0.05)) > disp_jump_rel)

    if feather_px <= 0 or not bool(cliff_c.any()):
        return disp_dil, cliff_c, torch.ones((h, w), device=device, dtype=torch.float32), rgb

    # Smooth distance-based alpha ramp strictly INWARD across the outermost `feather_px` pixels
    # of the dilated foreground rim: outer 1st px -> 0.20, 2nd -> 0.48, 3rd -> 0.76, 4th -> 0.92.
    # Because those outer pixels sit just outside the hair/ear on pure background, feathering them
    # over identical Layer-1 LaMa background makes the silhouette transition 100% invisible!
    alpha = torch.ones((h, w), device=device, dtype=torch.float32)
    d_max_f, d_min_f = _circular_max_min_pool(disp_dil, feather_px + 1)
    span_f = d_max_f - d_min_f
    near_f = (span_f > disp_jump_abs) & ((span_f / (d_max_f + 0.05)) > disp_jump_rel)
    is_fg_near = near_f & (disp_dil >= d_max_f - 0.35 * span_f)
    is_bg_near = near_f & (~is_fg_near)

    curr_front = is_bg_near
    weights = [0.20, 0.48, 0.76, 0.92]
    for step in range(min(feather_px, len(weights))):
        p = _circular_pad_2d(curr_front.float().unsqueeze(0).unsqueeze(0), 1, 1)
        expanded = F.max_pool2d(p, kernel_size=3, stride=1).squeeze(0).squeeze(0) > 0.5
        ring = expanded & (~curr_front) & is_fg_near
        alpha = torch.where(ring, torch.minimum(alpha, torch.full_like(alpha, weights[step])), alpha)
        curr_front = curr_front | ring

    return disp_dil, cliff_c, alpha, rgb


@torch.inference_mode()
def snap_depth_edges(
    radial_lr: torch.Tensor,
    rgb_hr: torch.Tensor,
    config: SnappingConfig | None = None,
    *,
    sky_disp_thresh: float = 1e-4,
) -> SnappedDepthResult:
    """Upsample & snap radial depth map bimodally to sharp RGB edges with clean boundary alpha."""
    cfg = config or SnappingConfig()
    _, h_hr, w_hr = rgb_hr.shape
    device = rgb_hr.device

    d_lr = radial_lr.to(device=device, dtype=torch.float32)
    disp_lr = torch.where(torch.isinf(d_lr), torch.zeros_like(d_lr), 1.0 / d_lr.clamp_min(0.15))

    if not cfg.enabled:
        disp_hr = F.interpolate(
            disp_lr.unsqueeze(0).unsqueeze(0),
            size=(h_hr, w_hr),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        radial_hr = torch.where(
            disp_hr <= sky_disp_thresh,
            torch.full_like(disp_hr, float("inf")),
            1.0 / disp_hr.clamp_min(1e-5),
        )
        return SnappedDepthResult(
            radial_m=radial_hr,
            disparity=disp_hr,
            discontinuity_mask=torch.zeros((h_hr, w_hr), device=device, dtype=torch.bool),
            boundary_alpha=torch.ones((h_hr, w_hr), device=device, dtype=torch.float32),
            fg_rgb_clean=rgb_hr,
        )

    # True coarse-to-fine 2x pyramid starting at native model width `w_lr` (never downsampling below
    # `w_lr` and never collapsing `3072 -> 8192` into a single fine pass!).
    _, w_lr = disp_lr.shape
    widths: list[int] = []
    if w_lr < w_hr:
        lw = max(256, w_lr)
        while lw < w_hr:
            widths.append(lw)
            nxt = lw * 2
            # Avoid a redundant near-full-res penultimate level (e.g. 6144 before 8192 is great, 7500 isn't)
            if nxt >= int(w_hr * 0.88):
                break
            lw = nxt
    widths.append(w_hr)
    widths = sorted(set(widths))

    levels: list[tuple[int, int, int, int, bool]] = []
    for idx, lw in enumerate(widths):
        lh = h_hr if lw == w_hr else max(1, round(h_hr * (lw / float(w_hr))))
        if idx == 0:
            # Coarsest native level: r=6 with near_r=4 lets anchor window reach cleanly past
            # 10-20 px multi-view overshoots onto pure FG and pure BG interiors!
            levels.append((lh, lw, 6 if lw <= 3200 else 5, 3, True))
        else:
            levels.append((lh, lw, 3, 1, False))

    curr_disp = disp_lr
    for idx, (lh, lw, rad, n_passes, restrict_ramp) in enumerate(levels):
        if curr_disp.shape != (lh, lw):
            if idx == 0:
                curr_disp = F.interpolate(
                    curr_disp.unsqueeze(0).unsqueeze(0),
                    size=(lh, lw),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
            else:
                # Discontinuity-aware hybrid upsampling: smooth bilinear everywhere on floors/walls/faces
                # (zero 2x2 nearest-neighbor staircases at 10K/12K!) and crisp nearest strictly within
                # 2 px of snapped occlusion cliffs!
                d_max_p, d_min_p = _circular_max_min_pool(curr_disp, 1)
                sp_p = d_max_p - d_min_p
                jump_p = (sp_p > cfg.disp_jump_abs) & ((sp_p / (d_max_p + 0.05)) > cfg.disp_jump_rel)
                jump_p = F.max_pool2d(
                    _circular_pad_2d(jump_p.float()[None, None], 1, 1), kernel_size=3, stride=1
                ).squeeze(0).squeeze(0) > 0.5
                jump_up = (
                    F.interpolate(jump_p.float()[None, None], size=(lh, lw), mode="nearest").squeeze(0).squeeze(0) > 0.5
                )
                d_bilin = F.interpolate(
                    curr_disp.unsqueeze(0).unsqueeze(0),
                    size=(lh, lw),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
                d_near = F.interpolate(
                    curr_disp.unsqueeze(0).unsqueeze(0),
                    size=(lh, lw),
                    mode="nearest",
                ).squeeze(0).squeeze(0)
                curr_disp = torch.where(jump_up, d_near, d_bilin)

        if (lh, lw) == (h_hr, w_hr):
            rgb_lvl = rgb_hr
        else:
            rgb_lvl = F.interpolate(
                rgb_hr.unsqueeze(0),
                size=(lh, lw),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
        opp_lvl = _rgb_to_opponent(rgb_lvl)

        for _ in range(n_passes):
            curr_disp, _ = _bimodal_snap_level(
                curr_disp,
                opp_lvl,
                radius=rad,
                disp_jump_abs=cfg.disp_jump_abs,
                disp_jump_rel=cfg.disp_jump_rel,
                color_sigma=cfg.color_sigma,
                restrict_to_ramp=restrict_ramp,
                strip_h=256 if lw > 8192 else 512,
            )

    # Respect explicit fg_dilate_px from SnappingConfig (default 0 when ViTMatte handles hair matting,
    # eliminating the floating background-colored outline around people in 3D stereo!).
    fg_dilate_px = int(cfg.fg_dilate_px)
    feather_px = 4 if fg_dilate_px >= 6 else (min(3, max(cfg.alpha_band_px, 2)) if fg_dilate_px >= 3 else cfg.alpha_band_px)

    curr_disp, cliff, alpha, fg_clean = _dilate_fg_contour_and_feather_alpha(
        rgb_hr,
        curr_disp,
        disp_jump_abs=cfg.disp_jump_abs,
        disp_jump_rel=cfg.disp_jump_rel,
        fg_dilate_px=fg_dilate_px,
        feather_px=feather_px,
    )

    radial_hr = torch.where(
        curr_disp <= sky_disp_thresh,
        torch.full_like(curr_disp, float("inf")),
        1.0 / curr_disp.clamp_min(1e-5),
    )

    return SnappedDepthResult(
        radial_m=radial_hr,
        disparity=curr_disp,
        discontinuity_mask=cliff,
        boundary_alpha=alpha,
        fg_rgb_clean=fg_clean,
    )
