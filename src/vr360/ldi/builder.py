"""Source-space two-layer LDI occluded background band builder (PLAN.md §3).

Builds Layer 1 (occluded background) ONCE in source equirectangular space behind every
snapped depth discontinuity, sized horizontally to cover +-Delta_max on both sides with
L2-resident strip-chunked, zero-sync bidirectional background depth extrapolation across
thin occluders (poles, arms, heads) and resolution-scaled top-of-head soft-fringe coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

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


def _propagate_horizontal_waves_strip(
    disp0: torch.Tensor,  # [Sh, W]
    d0: torch.Tensor,  # [Sh, W]
    shift_px: torch.Tensor,  # [Sh, W]
    *,
    jump_thr: float,
    max_band_px: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run zero-sync circular horizontal wave propagation on one L2-resident row strip."""
    sh, w = disp0.shape
    device = disp0.device
    inf_dist = 10000

    disp_left_nb = torch.roll(disp0, shifts=1, dims=1)
    disp_right_nb = torch.roll(disp0, shifts=-1, dims=1)
    shift_left_nb = torch.roll(shift_px, shifts=1, dims=1)
    shift_right_nb = torch.roll(shift_px, shifts=-1, dims=1)

    # Match renderer.py's genuine occlusion-cliff threshold (log_jump > 0.155) + 4-px steep ramp
    # detector so continuous foreshortened 1.0->1.12m cheeks do NOT trigger false cracks while
    # low-contrast ramps (dark hair on dark roof) always get clean Layer-1 hole coverage.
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

    left_fg_edge = (
        (((disp0 - disp_left_nb) > jump_thr) & ((shift_px - shift_left_nb) > 0.75))
        | ((disp0 > disp_left_nb) & (log_jump_l > 0.155) & ((shift_px - shift_left_nb) > 0.75))
        | (((disp0 - disp_left_min4) > 1.5 * jump_thr) & ((shift_px - shift_left_4) > 3.0))
    )
    right_fg_edge = (
        (((disp0 - disp_right_nb) > jump_thr) & ((shift_px - shift_right_nb) > 0.75))
        | ((disp0 > disp_right_nb) & (log_jump_r > 0.155) & ((shift_px - shift_right_nb) > 0.75))
        | (((disp0 - disp_right_min4) > 1.5 * jump_thr) & ((shift_px - shift_right_4) > 3.0))
    )

    span_from_left = torch.where(
        left_fg_edge,
        torch.full((sh, w), max_band_px, device=device, dtype=torch.int32),
        torch.zeros((sh, w), device=device, dtype=torch.int32),
    )
    span_from_right = torch.where(
        right_fg_edge,
        torch.full((sh, w), max_band_px, device=device, dtype=torch.int32),
        torch.zeros((sh, w), device=device, dtype=torch.int32),
    )

    bg_disp_l = torch.zeros((sh, w), device=device, dtype=torch.float32)
    dist_l = torch.full((sh, w), inf_dist, device=device, dtype=torch.int32)
    bg_disp_r = torch.zeros((sh, w), device=device, dtype=torch.float32)
    dist_r = torch.full((sh, w), inf_dist, device=device, dtype=torch.int32)

    curr_disp_l = disp_left_min4
    hit_l0 = (span_from_left > 0) & (disp0 > curr_disp_l + 0.35 * jump_thr)
    bg_disp_l = torch.where(hit_l0, curr_disp_l, bg_disp_l)
    dist_l = torch.where(hit_l0, torch.ones_like(dist_l), dist_l)

    curr_disp_r = disp_right_min4
    hit_r0 = (span_from_right > 0) & (disp0 > curr_disp_r + 0.35 * jump_thr)
    bg_disp_r = torch.where(hit_r0, curr_disp_r, bg_disp_r)
    dist_r = torch.where(hit_r0, torch.ones_like(dist_r), dist_r)

    inf_f = torch.full((sh, w), 1e6, device=device, dtype=torch.float32)
    zero_i = torch.zeros((sh, w), device=device, dtype=torch.int32)
    inf_i = torch.full((sh, w), inf_dist, device=device, dtype=torch.int32)

    active_disp_l = torch.where(hit_l0, curr_disp_l, inf_f)
    active_rem_l = torch.where(hit_l0, span_from_left - 1, zero_i)
    active_age_l = torch.where(hit_l0, torch.ones_like(dist_l), inf_i)

    active_disp_r = torch.where(hit_r0, curr_disp_r, inf_f)
    active_rem_r = torch.where(hit_r0, span_from_right - 1, zero_i)
    active_age_r = torch.where(hit_r0, torch.ones_like(dist_r), inf_i)

    # Zero-sync fixed wave propagation (stays L2-resident inside each 1024-row strip!)
    for _step in range(1, max_band_px + 2):
        s_disp_l = torch.roll(active_disp_l, shifts=1, dims=1)
        s_rem_l = torch.roll(active_rem_l, shifts=1, dims=1)
        s_age_l = torch.roll(active_age_l, shifts=1, dims=1) + 1
        ok_l = (s_rem_l > 0) & (s_disp_l < 1e5) & (disp0 > s_disp_l + 0.35 * jump_thr)
        better_l = ok_l & (
            (dist_l >= inf_dist)
            | (s_disp_l < bg_disp_l - 0.015)
            | ((torch.abs(s_disp_l - bg_disp_l) <= 0.015) & (s_age_l < dist_l))
        )
        bg_disp_l = torch.where(better_l, s_disp_l, bg_disp_l)
        dist_l = torch.where(better_l, s_age_l, dist_l)
        active_disp_l = torch.where(ok_l, s_disp_l, inf_f)
        active_rem_l = torch.where(ok_l, s_rem_l - 1, zero_i)
        active_age_l = torch.where(ok_l, s_age_l, inf_i)

        s_disp_r = torch.roll(active_disp_r, shifts=-1, dims=1)
        s_rem_r = torch.roll(active_rem_r, shifts=-1, dims=1)
        s_age_r = torch.roll(active_age_r, shifts=-1, dims=1) + 1
        ok_r = (s_rem_r > 0) & (s_disp_r < 1e5) & (disp0 > s_disp_r + 0.35 * jump_thr)
        better_r = ok_r & (
            (dist_r >= inf_dist)
            | (s_disp_r < bg_disp_r - 0.015)
            | ((torch.abs(s_disp_r - bg_disp_r) <= 0.015) & (s_age_r < dist_r))
        )
        bg_disp_r = torch.where(better_r, s_disp_r, bg_disp_r)
        dist_r = torch.where(better_r, s_age_r, dist_r)
        active_disp_r = torch.where(ok_r, s_disp_r, inf_f)
        active_rem_r = torch.where(ok_r, s_rem_r - 1, zero_i)
        active_age_r = torch.where(ok_r, s_age_r, inf_i)

    return bg_disp_l, dist_l, bg_disp_r, dist_r


@torch.inference_mode()
def build_source_ldi(
    fg_rgb: torch.Tensor,
    radial_m: torch.Tensor,
    delta_rad: torch.Tensor,
    boundary_alpha: torch.Tensor | None = None,
    config: LDIConfig | None = None,
) -> TwoLayerLDI:
    """Construct the source-space 2-layer LDI geometry & background depth extrapolation on GPU."""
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
    max_band_cap = max(96, int(round(96.0 * w / 8192.0)))
    max_band_px = max(8, min(max_band_cap, int(math.ceil(max_shift)) + cfg.band_margin_px + 8))
    jump_thr = cfg.disp_jump_thresh

    # Process horizontal waves in 1024-row L2-resident strips (zero GPU->CPU syncs!)
    strip_h = 1024
    inf_dist = 10000
    bg_disp_l = torch.empty((h, w), device=device, dtype=torch.float32)
    dist_l = torch.empty((h, w), device=device, dtype=torch.int32)
    bg_disp_r = torch.empty((h, w), device=device, dtype=torch.float32)
    dist_r = torch.empty((h, w), device=device, dtype=torch.int32)

    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        bl, dl, br, dr = _propagate_horizontal_waves_strip(
            disp0[y0:y1],
            d0[y0:y1],
            shift_px[y0:y1],
            jump_thr=jump_thr,
            max_band_px=max_band_px,
        )
        bg_disp_l[y0:y1] = bl
        dist_l[y0:y1] = dl
        bg_disp_r[y0:y1] = br
        dist_r[y0:y1] = dr

    has_l = dist_l < inf_dist
    has_r = dist_r < inf_dist
    hole_mask = has_l | has_r

    dl_f = dist_l.to(torch.float32).clamp_min(1.0)
    dr_f = dist_r.to(torch.float32).clamp_min(1.0)
    both = has_l & has_r
    blended_disp = (bg_disp_l * dr_f + bg_disp_r * dl_f) / (dl_f + dr_f)
    extrap_disp = torch.where(both, blended_disp, torch.where(has_l, bg_disp_l, bg_disp_r))

    # Resolution-scaled vertical/4-connected propagation across top-of-head soft-alpha fringes
    # (scales cleanly to 10K/12K/15.5K so outer top-of-head fringes are never truncated!)
    soft_fringe = alpha0 < 0.99
    need_fringe = soft_fringe & (~hole_mask)
    if bool(need_fringe.any()):
        fringe_steps = max(28, int(math.ceil(40.0 * w / 8192.0)))
        seed_disp = torch.where(
            hole_mask, extrap_disp, torch.where(soft_fringe, torch.full_like(disp0, 1e6), disp0)
        )
        reached_v = torch.zeros((h, w), device=device, dtype=torch.bool)
        v_disp = torch.full_like(disp0, 1e6)
        cur_src = seed_disp
        for _ in range(fringe_steps):
            up = torch.cat((cur_src[:1, :], cur_src[:-1, :]), dim=0)
            dn = torch.cat((cur_src[1:, :], cur_src[-1:, :]), dim=0)
            lt = torch.roll(cur_src, shifts=1, dims=1)
            rt = torch.roll(cur_src, shifts=-1, dims=1)
            nb_min = torch.minimum(torch.minimum(up, dn), torch.minimum(lt, rt))
            can_fill = need_fringe & (~reached_v) & (nb_min < 1e5) & (disp0 > nb_min + 0.35 * jump_thr)
            v_disp = torch.where(can_fill, nb_min, v_disp)
            reached_v = reached_v | can_fill
            cur_src = torch.where(can_fill, nb_min, cur_src)
        hole_mask = hole_mask | reached_v
        extrap_disp = torch.where(reached_v, v_disp, extrap_disp)

    bg_disp = torch.where(hole_mask, extrap_disp, disp0)
    bg_radial_m = torch.where(
        bg_disp <= 1e-4,
        torch.full_like(bg_disp, float("inf")),
        1.0 / bg_disp.clamp_min(1e-5),
    )

    # Identify deep foreground occluder interiors via 2D (horizontal + vertical) flood-fill at 1/4 res
    # (used by renderer.py to pin deep foreground Layer-1 interiors cleanly; inpaint.py now builds
    # its own exact full-res per-tile depth-relative occluder mask so midground context is preserved!)
    ds = 4 if (w >= 2048 and h % 4 == 0 and w % 4 == 0) else 1
    if ds > 1:
        lh, lw = h // ds, w // ds
        disp_lr = F.interpolate(disp0[None, None], size=(lh, lw), mode="area").squeeze(0).squeeze(0)
        hole_lr = F.max_pool2d(hole_mask.float()[None, None], kernel_size=ds, stride=ds).squeeze(0).squeeze(0) > 0.5
        bg_disp_lr = F.interpolate(bg_disp[None, None], size=(lh, lw), mode="area").squeeze(0).squeeze(0)
        occ_lr = hole_lr.clone()
        ref_bg_lr = torch.where(hole_lr, bg_disp_lr, torch.full_like(bg_disp_lr, 1e6))
        occ_iters = max(160, int(round(160.0 * w / 8192.0)))
        for _ in range(occ_iters):
            up_r = torch.cat((ref_bg_lr[:1, :], ref_bg_lr[:-1, :]), dim=0)
            dn_r = torch.cat((ref_bg_lr[1:, :], ref_bg_lr[-1:, :]), dim=0)
            nb_min = torch.minimum(
                torch.minimum(torch.roll(ref_bg_lr, 1, dims=1), torch.roll(ref_bg_lr, -1, dims=1)),
                torch.minimum(torch.minimum(up_r, dn_r), ref_bg_lr),
            )
            is_fg = (~occ_lr) & (nb_min < 1e5) & (disp_lr > nb_min + 0.45 * jump_thr)
            occ_lr = occ_lr | is_fg
            ref_bg_lr = torch.where(is_fg, nb_min, ref_bg_lr)
        fg_occluder = (F.interpolate(occ_lr.float()[None, None], size=(h, w), mode="nearest").squeeze(0).squeeze(0) > 0.5) | hole_mask
    else:
        fg_occluder = hole_mask.clone()
        ref_bg_disp = torch.where(hole_mask, bg_disp, torch.full_like(bg_disp, 1e6))
        for _ in range(min(160, w // 2)):
            up_r = torch.cat((ref_bg_disp[:1, :], ref_bg_disp[:-1, :]), dim=0)
            dn_r = torch.cat((ref_bg_disp[1:, :], ref_bg_disp[-1:, :]), dim=0)
            nb_min = torch.minimum(
                torch.minimum(torch.roll(ref_bg_disp, 1, dims=1), torch.roll(ref_bg_disp, -1, dims=1)),
                torch.minimum(torch.minimum(up_r, dn_r), ref_bg_disp),
            )
            is_higher_fg = (~fg_occluder) & (nb_min < 1e5) & (disp0 > nb_min + 0.45 * jump_thr)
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
