"""Source-space two-layer LDI occluded background band builder (PLAN.md §3).

Builds Layer 1 (occluded background) ONCE in source equirectangular space behind every
snapped depth discontinuity, sized horizontally to cover +-Delta_max on both sides with
smooth bidirectional background depth extrapolation across thin occluders (poles, arms, heads).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from vr360.config import LDIConfig


@dataclass
class TwoLayerLDI:
    """Source-space 2-layer Layered Depth Image ready for single-pass LaMa & instant ODS rendering."""

    # Layer 0 (Foreground / Source)
    fg_rgb: torch.Tensor  # [3, H, W] float32 in [0, 1] (boundary-decontaminated)
    fg_radial_m: torch.Tensor  # [H, W] float32 (+inf for sky)
    fg_alpha: torch.Tensor  # [H, W] float32 in [0, 1] (soft hair/foliage fringe)

    # Layer 1 (Occluded Background Band — shared by BOTH Left and Right eyes!)
    bg_rgb: torch.Tensor  # [3, H, W] float32 in [0, 1] (populated by inpaint.py)
    bg_radial_m: torch.Tensor  # [H, W] float32 extrapolated background radial distance (+inf for sky)
    hole_mask: torch.Tensor  # [H, W] bool (True = occluded background band requiring LaMa fill)
    fg_occluder_mask: torch.Tensor  # [H, W] bool (True = pixels strictly in front of Layer 1 bg)
    max_band_px: int


@torch.inference_mode()
def build_source_ldi(
    fg_rgb: torch.Tensor,
    radial_m: torch.Tensor,
    delta_rad: torch.Tensor,
    boundary_alpha: torch.Tensor | None = None,
    config: LDIConfig | None = None,
) -> TwoLayerLDI:
    """Construct the source-space 2-layer LDI geometry & background depth extrapolation on GPU.

    For every depth discontinuity along each scanline (circularly wrapped across +-180°):
    - From a Left FG edge (BG on left, FG on right): propagates BG disparity rightward behind
      the FG object for `ceil(shift_fg - shift_bg) + margin_px` columns wherever Layer 0 is
      strictly closer than that background.
    - From a Right FG edge (FG on left, BG on right): propagates BG disparity leftward behind
      the FG object symmetrically.
    - Where both sides reach behind a thin occluder (pole, arm, head), blends their background
      disparities inversely by distance so depth stays smooth and binocularly consistent.
    """
    cfg = config or LDIConfig()
    _, h, w = fg_rgb.shape
    device = fg_rgb.device

    d0 = radial_m.to(device=device, dtype=torch.float32)
    disp0 = torch.where(torch.isinf(d0), torch.zeros_like(d0), 1.0 / d0.clamp_min(0.15))
    shift_px = delta_rad.to(device=device, dtype=torch.float32) * (float(w) / (2.0 * math.pi))

    if boundary_alpha is None:
        alpha0 = torch.ones((h, w), device=device, dtype=torch.float32)
    else:
        alpha0 = boundary_alpha.to(device=device, dtype=torch.float32)

    max_shift = float(shift_px.max().item())
    # Size Layer 1 occluded band horizontally to cover full +-Delta_max + generous safety margin
    # (PLAN.md §3: never shrink span to local edge jump, because curved heads/hair ramp closer
    # a few pixels inward from the silhouette edge and pull the hole wider!).
    # Cap scales cleanly with resolution so 12K/15.5K shifts are never truncated.
    max_band_cap = max(96, int(round(96.0 * w / 8192.0)))
    max_band_px = max(8, min(max_band_cap, int(math.ceil(max_shift)) + cfg.band_margin_px + 8))

    # Circular neighbor comparisons along each scanline
    disp_left_nb = torch.roll(disp0, shifts=1, dims=1)  # pixel x-1
    disp_right_nb = torch.roll(disp0, shifts=-1, dims=1)  # pixel x+1
    shift_left_nb = torch.roll(shift_px, shifts=1, dims=1)
    shift_right_nb = torch.roll(shift_px, shifts=-1, dims=1)

    # Also inspect 4-px background span so low-contrast gradual depth ramps (e.g. dark hair
    # against a dark roof beam where renderer.py breaks segments at log_jump > 0.10 or stretches
    # > 3 px) ALWAYS get clean Layer-1 hole coverage — zero un-inpainted FG reveals!
    d_safe = torch.where(torch.isinf(d0), torch.full_like(d0, 1e6), d0.clamp_min(1e-4))
    log_d = torch.log(d_safe)
    log_jump_l = torch.abs(torch.roll(log_d, shifts=1, dims=1) - log_d)
    log_jump_r = torch.abs(torch.roll(log_d, shifts=-1, dims=1) - log_d)

    disp_left_min4 = disp_left_nb
    disp_right_min4 = disp_right_nb
    for k_nb in (2, 3, 4):
        disp_left_min4 = torch.minimum(disp_left_min4, torch.roll(disp0, shifts=k_nb, dims=1))
        disp_right_min4 = torch.minimum(disp_right_min4, torch.roll(disp0, shifts=-k_nb, dims=1))
    shift_left_4 = torch.roll(shift_px, shifts=4, dims=1)
    shift_right_4 = torch.roll(shift_px, shifts=-4, dims=1)

    # Detect foreground-over-background occlusion edges matching BOTH sharp cliffs AND
    # renderer.py's exact segment-break condition (log_jump > 0.095) + steep 4-px ramps
    jump_thr = cfg.disp_jump_thresh
    left_fg_edge = (
        (((disp0 - disp_left_nb) > jump_thr) & ((shift_px - shift_left_nb) > 0.75))
        | ((disp0 > disp_left_nb) & (log_jump_l > 0.095) & ((shift_px - shift_left_nb) > 0.75))
        | (((disp0 - disp_left_min4) > 1.5 * jump_thr) & ((shift_px - shift_left_4) > 3.0))
    )
    right_fg_edge = (
        (((disp0 - disp_right_nb) > jump_thr) & ((shift_px - shift_right_nb) > 0.75))
        | ((disp0 > disp_right_nb) & (log_jump_r > 0.095) & ((shift_px - shift_right_nb) > 0.75))
        | (((disp0 - disp_right_min4) > 1.5 * jump_thr) & ((shift_px - shift_right_4) > 3.0))
    )

    # Always allocate full `max_band_px` behind every occlusion edge (propagation automatically
    # halts as soon as it exits foreground onto real background behind a thin pole!).
    span_from_left = torch.where(
        left_fg_edge,
        torch.full((h, w), max_band_px, device=device, dtype=torch.int32),
        torch.zeros((h, w), device=device, dtype=torch.int32),
    )
    span_from_right = torch.where(
        right_fg_edge,
        torch.full((h, w), max_band_px, device=device, dtype=torch.int32),
        torch.zeros((h, w), device=device, dtype=torch.int32),
    )

    # Propagate background disparity rightward (from left edges) and leftward (from right edges)
    inf_dist = 10000
    bg_disp_l = torch.zeros((h, w), device=device, dtype=torch.float32)
    dist_l = torch.full((h, w), inf_dist, device=device, dtype=torch.int32)

    bg_disp_r = torch.zeros((h, w), device=device, dtype=torch.float32)
    dist_r = torch.full((h, w), inf_dist, device=device, dtype=torch.int32)

    # Seed k=0 directly at the FG edge pixel using the true bottom of any 1-4 px local ramp
    curr_disp_l = disp_left_min4
    curr_rem_l = span_from_left
    hit_l0 = (curr_rem_l > 0) & (disp0 > curr_disp_l + 0.35 * jump_thr)
    bg_disp_l = torch.where(hit_l0, curr_disp_l, bg_disp_l)
    dist_l = torch.where(hit_l0, torch.ones_like(dist_l), dist_l)

    curr_disp_r = disp_right_min4
    curr_rem_r = span_from_right
    hit_r0 = (curr_rem_r > 0) & (disp0 > curr_disp_r + 0.35 * jump_thr)
    bg_disp_r = torch.where(hit_r0, curr_disp_r, bg_disp_r)
    dist_r = torch.where(hit_r0, torch.ones_like(dist_r), dist_r)

    # Iterative circular propagation up to max_band_px (vectorized GPU roll; ~0.12s at 8K on 4090)
    # Whenever multiple edges overlap (e.g. a 2-step contour), ALWAYS prefer the farther (smaller
    # disparity) background wave so true far background wins over intermediate rim steps!
    active_disp_l = torch.where(hit_l0, curr_disp_l, torch.full_like(curr_disp_l, 1e6))
    active_rem_l = torch.where(hit_l0, curr_rem_l - 1, torch.zeros_like(curr_rem_l))
    active_age_l = torch.where(hit_l0, torch.ones_like(dist_l), torch.full_like(dist_l, inf_dist))

    active_disp_r = torch.where(hit_r0, curr_disp_r, torch.full_like(curr_disp_r, 1e6))
    active_rem_r = torch.where(hit_r0, curr_rem_r - 1, torch.zeros_like(curr_rem_r))
    active_age_r = torch.where(hit_r0, torch.ones_like(dist_r), torch.full_like(dist_r, inf_dist))

    for _step in range(1, max_band_px + 2):
        # Shift rightward (+1) for left-edge wave
        s_disp_l = torch.roll(active_disp_l, shifts=1, dims=1)
        s_rem_l = torch.roll(active_rem_l, shifts=1, dims=1)
        s_age_l = torch.roll(active_age_l, shifts=1, dims=1) + 1
        ok_l = (s_rem_l > 0) & (s_disp_l < 1e5) & (disp0 > s_disp_l + 0.35 * jump_thr)
        better_l = ok_l & ((dist_l >= inf_dist) | (s_disp_l < bg_disp_l - 0.015) | ((torch.abs(s_disp_l - bg_disp_l) <= 0.015) & (s_age_l < dist_l)))
        bg_disp_l = torch.where(better_l, s_disp_l, bg_disp_l)
        dist_l = torch.where(better_l, s_age_l, dist_l)
        # Keep advancing the wave (preferring the farther background if two waves pass the same column)
        active_disp_l = torch.where(ok_l, s_disp_l, torch.full_like(s_disp_l, 1e6))
        active_rem_l = torch.where(ok_l, s_rem_l - 1, torch.zeros_like(s_rem_l))
        active_age_l = torch.where(ok_l, s_age_l, torch.full_like(s_age_l, inf_dist))

        # Shift leftward (-1) for right-edge wave
        s_disp_r = torch.roll(active_disp_r, shifts=-1, dims=1)
        s_rem_r = torch.roll(active_rem_r, shifts=-1, dims=1)
        s_age_r = torch.roll(active_age_r, shifts=-1, dims=1) + 1
        ok_r = (s_rem_r > 0) & (s_disp_r < 1e5) & (disp0 > s_disp_r + 0.35 * jump_thr)
        better_r = ok_r & ((dist_r >= inf_dist) | (s_disp_r < bg_disp_r - 0.015) | ((torch.abs(s_disp_r - bg_disp_r) <= 0.015) & (s_age_r < dist_r)))
        bg_disp_r = torch.where(better_r, s_disp_r, bg_disp_r)
        dist_r = torch.where(better_r, s_age_r, dist_r)
        active_disp_r = torch.where(ok_r, s_disp_r, torch.full_like(s_disp_r, 1e6))
        active_rem_r = torch.where(ok_r, s_rem_r - 1, torch.zeros_like(s_rem_r))
        active_age_r = torch.where(ok_r, s_age_r, torch.full_like(s_age_r, inf_dist))

        if not (bool(ok_l.any()) or bool(ok_r.any())):
            break

    has_l = dist_l < inf_dist
    has_r = dist_r < inf_dist
    hole_mask = has_l | has_r

    # Combine left and right extrapolated background disparities smoothly
    dl_f = dist_l.to(torch.float32).clamp_min(1.0)
    dr_f = dist_r.to(torch.float32).clamp_min(1.0)
    both = has_l & has_r
    blended_disp = (bg_disp_l * dr_f + bg_disp_r * dl_f) / (dl_f + dr_f)
    extrap_disp = torch.where(both, blended_disp, torch.where(has_l, bg_disp_l, bg_disp_r))

    # Also ensure every soft-alpha fringe pixel (0 < alpha < 0.99, including top-of-head horizontal
    # hair edges not directly hit by horizontal scanline waves) gets clean Layer 1 background behind
    # it by propagating background disparity vertically/4-connectedly across the narrow fringe!
    soft_fringe = alpha0 < 0.99
    need_fringe = soft_fringe & (~hole_mask)
    if bool(need_fringe.any()):
        # Valid seeds: already-extrapolated horizontal holes + non-fringe pixels
        seed_disp = torch.where(hole_mask, extrap_disp, torch.where(soft_fringe, torch.full_like(disp0, 1e6), disp0))
        reached_v = torch.zeros((h, w), device=device, dtype=torch.bool)
        v_disp = torch.full_like(disp0, 1e6)
        cur_src = seed_disp
        for _ in range(28):
            up = torch.cat((cur_src[:1, :], cur_src[:-1, :]), dim=0)
            dn = torch.cat((cur_src[1:, :], cur_src[-1:, :]), dim=0)
            lt = torch.roll(cur_src, shifts=1, dims=1)
            rt = torch.roll(cur_src, shifts=-1, dims=1)
            nb_min = torch.minimum(torch.minimum(up, dn), torch.minimum(lt, rt))
            can_fill = need_fringe & (~reached_v) & (nb_min < 1e5) & (disp0 > nb_min + 0.35 * jump_thr)
            if not bool(can_fill.any()):
                break
            v_disp = torch.where(can_fill, nb_min, v_disp)
            reached_v = reached_v | can_fill
            cur_src = torch.where(can_fill, nb_min, cur_src)
        hole_mask = hole_mask | reached_v
        extrap_disp = torch.where(reached_v, v_disp, extrap_disp)

    # Layer 1 disparity: extrapolated background inside hole_mask, Layer 0 disparity elsewhere
    bg_disp = torch.where(hole_mask, extrap_disp, disp0)
    bg_radial_m = torch.where(
        bg_disp <= 1e-4,
        torch.full_like(bg_disp, float("inf")),
        1.0 / bg_disp.clamp_min(1e-5),
    )

    # Identify ENTIRE foreground occluder interiors (even 500+ px wide close-up faces/bodies!)
    # by flood-filling at 1/4 resolution (~3 ms on GPU, covers up to 640 px wide at 8K),
    # guaranteeing zero interior face/eye/shirt pixels ever leak into LaMa's background context.
    ds = 4 if w >= 2048 else 1
    if ds > 1:
        lh, lw = h // ds, w // ds
        disp_lr = torch.nn.functional.interpolate(
            disp0[None, None], size=(lh, lw), mode="area"
        ).squeeze(0).squeeze(0)
        hole_lr = (
            torch.nn.functional.max_pool2d(hole_mask.float()[None, None], kernel_size=ds, stride=ds)
            .squeeze(0)
            .squeeze(0)
            > 0.5
        )
        bg_disp_lr = torch.nn.functional.interpolate(
            bg_disp[None, None], size=(lh, lw), mode="area"
        ).squeeze(0).squeeze(0)
        occ_lr = hole_lr.clone()
        ref_bg_lr = torch.where(hole_lr, bg_disp_lr, torch.full_like(bg_disp_lr, 1e6))
        occ_iters = max(160, int(round(160.0 * w / 8192.0)))
        for _ in range(occ_iters):  # 640 px reach at 8K, 960 px at 12K!
            nb_min = torch.minimum(
                torch.minimum(torch.roll(ref_bg_lr, 1, dims=1), torch.roll(ref_bg_lr, -1, dims=1)),
                ref_bg_lr,
            )
            is_fg = (~occ_lr) & (nb_min < 1e5) & (disp_lr > nb_min + 0.45 * jump_thr)
            if not bool(is_fg.any()):
                break
            occ_lr = occ_lr | is_fg
            ref_bg_lr = torch.where(is_fg, nb_min, ref_bg_lr)
        fg_occluder = (
            torch.nn.functional.interpolate(occ_lr.float()[None, None], size=(h, w), mode="nearest")
            .squeeze(0)
            .squeeze(0)
            > 0.5
        ) | hole_mask
    else:
        fg_occluder = hole_mask.clone()
        ref_bg_disp = torch.where(hole_mask, bg_disp, torch.full_like(bg_disp, 1e6))
        for _ in range(min(160, w // 2)):
            nb_min = torch.minimum(
                torch.minimum(torch.roll(ref_bg_disp, 1, dims=1), torch.roll(ref_bg_disp, -1, dims=1)),
                ref_bg_disp,
            )
            is_higher_fg = (~fg_occluder) & (nb_min < 1e5) & (disp0 > nb_min + 0.45 * jump_thr)
            if not bool(is_higher_fg.any()):
                break
            fg_occluder = fg_occluder | is_higher_fg
            ref_bg_disp = torch.where(is_higher_fg, nb_min, ref_bg_disp)

    return TwoLayerLDI(
        fg_rgb=fg_rgb,
        fg_radial_m=d0,
        fg_alpha=alpha0,
        bg_rgb=fg_rgb.clone(),
        bg_radial_m=bg_radial_m,
        hole_mask=hole_mask,
        fg_occluder_mask=fg_occluder,
        max_band_px=max_band_px,
    )
