"""2D isotropic 2-layer 6DoF LDI builder & background inpainter.

Extends our source-space 2-layer LDI for full 6DoF head motion (left/right, up/down,
forward/back, and roll):
1. Propagates occluded background depth isotropically in 2D (circular in azimuth, across both
   horizontal and vertical depth cliffs) strictly within the physical `head_box_m` parallax
   reveal budget — never swallowing continuous floors, boats, or cliffs into Layer 0!
2. Smoothly reconciles Layer 1 back onto continuous surfaces behind an opaque Layer-0 collar,
   then feathers Layer-0 alpha to 0 where both layers share identical RGB & depth (zero seams!).
3. Inpaints Layer 1 behind foreground occluders using either full BigLaMa (GPU) or a fast
   zero-VRAM per-tile depth-relative push-pull + local sensor grain fill (CPU preview / tests).
4. Builds an extended foreground-depth skirt (`fg_mesh_radial_m`, `fg_mesh_mask`) paired with
   full-resolution `fg_alpha` so Layer 0 drops cliff-straddling triangles invisibly without
   clipping hair edges or creating rubber-sheet webs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from vr360.config import LDIConfig
from vr360.geometry.tiling import (
    TileSpec,
    add_circular_tile,
    build_centered_circular_grid,
    make_partition_tile_weight,
    slice_circular_tile,
)
from vr360.ldi.builder import TwoLayerLDI
from vr360.ldi.inpaint import (
    _CORR_GRAIN_SCALE,
    _estimate_local_grain_sigmas,
    _jump_flood_hole_bg_disp,
    _push_pull_fill_background,
    inpaint_ldi_background,
)
from vr360.sixdof.config import SixDoFConfig


@dataclass
class SixDoFSceneData:
    """In-memory 2-layer 6DoF scene ready for compact export to WebXR."""

    # Full-resolution textures [3, H, W] and [H, W] float32 in [0, 1]
    fg_rgb: torch.Tensor
    bg_rgb: torch.Tensor
    fg_alpha: torch.Tensor

    # Compact spherical mesh depth grids (meters, strictly finite in [min_depth_m, sky_depth_m])
    fg_mesh_radial_m: torch.Tensor  # [fg_mesh_h, fg_mesh_w]
    fg_mesh_mask: torch.Tensor  # [fg_mesh_h, fg_mesh_w] bool (active foreground + skirt vertices)
    bg_mesh_radial_m: torch.Tensor  # [bg_mesh_h, bg_mesh_w]

    # Full-res masks for inpainting & diagnostics
    hole_mask: torch.Tensor  # [H, W] bool (2D parallax-reveal occluded background band)
    fg_occluder_mask: torch.Tensor  # [H, W] bool (foreground pixels strictly in front of Layer 1)
    fg_radial_hr: torch.Tensor  # [H, W] float32 clamped metric radial distance
    bg_radial_hr: torch.Tensor  # [H, W] float32 extrapolated background radial distance

    stats: dict[str, Any]


def _circular_shift_4(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (up, down, left, right) 4-neighbors with circular X wrap and replicate Y clamp."""
    up = torch.cat((t[:1, :], t[:-1, :]), dim=0)
    dn = torch.cat((t[1:, :], t[-1:, :]), dim=0)
    lt = torch.roll(t, shifts=1, dims=1)
    rt = torch.roll(t, shifts=-1, dims=1)
    return up, dn, lt, rt


def _circular_dilate_bool(mask: torch.Tensor, steps: int) -> torch.Tensor:
    """8-connected circular-X dilation of a [H, W] bool mask."""
    if steps <= 0:
        return mask
    f = mask.float()[None, None]
    for _ in range(steps):
        f = torch.cat((f[..., -1:], f, f[..., :1]), dim=-1)
        f = F.pad(f, (0, 0, 1, 1), mode="replicate")
        f = F.max_pool2d(f, kernel_size=3, stride=1)
    return f[0, 0] > 0.5


def _propagate_2d_background_depth(
    disp_m: torch.Tensor,  # [Mh, Mw] float32
    *,
    jump_thr: float,
    cliff_log_thresh: float,
    head_box_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Propagate background disparity isotropically in 2D strictly within the `head_box_m` reveal band.

    Returns:
        (bg_disp_m, parallax_hole_m, collar_mask_m, fade_weight_m) at mesh resolution [Mh, Mw]:
        - `parallax_hole_m`: exact pixels behind cliffs that can be exposed by `±head_box_m` lean.
        - `collar_mask_m`: opaque Layer-0 collar covering the smooth depth ramp of Layer 1 back
          onto huge continuous foreground masses (ground, cliffs, boats) so the ramp is never visible.
        - `fade_weight_m`: smooth [0..1] Layer-0 coverage weight that stays 1.0 across `parallax_hole_m`
          + `collar_mask_m` and ramps smoothly 1->0 onto identical Layer-1 continuous surfaces.
    """
    mh, mw = disp_m.shape
    device = disp_m.device

    up, dn, lt, rt = _circular_shift_4(disp_m)
    nb_min = torch.minimum(torch.minimum(up, dn), torch.minimum(lt, rt))

    log_cur = torch.log(disp_m.clamp_min(1e-5))
    log_nb = torch.log(nb_min.clamp_min(1e-5))
    is_cliff = ((disp_m - nb_min) > jump_thr) & ((log_cur - log_nb) > cliff_log_thresh)

    if not bool(is_cliff.any()):
        empty = torch.zeros((mh, mw), device=device, dtype=torch.bool)
        zeros = torch.zeros((mh, mw), device=device, dtype=torch.float32)
        return disp_m.clone(), empty, empty, zeros

    # Angular parallax reveal budget (in mesh cells) for `head_box_m` movement in ANY direction
    max_rad = max(20, min(mw // 10, int(round(0.055 * mw))))
    px_per_rad = float(mw) / (2.0 * math.pi)
    req_rad = torch.ceil(head_box_m * (disp_m - nb_min).clamp_min(0.0) * px_per_rad).to(torch.int32) + 3
    req_rad = req_rad.clamp(4, max_rad)

    inf_f = 1e6
    inf_i = 100_000

    # Stage 1: Distance-budgeted isotropic 2D wave defines `parallax_hole_m` (exact reveal band!)
    best_bg = torch.where(is_cliff, nb_min, torch.full_like(disp_m, inf_f))
    best_age = torch.where(
        is_cliff,
        torch.ones((mh, mw), device=device, dtype=torch.int32),
        torch.full((mh, mw), inf_i, device=device, dtype=torch.int32),
    )
    wave_bg = best_bg.clone()
    wave_rem = torch.where(is_cliff, req_rad - 1, torch.zeros((mh, mw), device=device, dtype=torch.int32))
    wave_age = best_age.clone()

    for _ in range(1, max_rad + 1):
        u_bg, d_bg, l_bg, r_bg = _circular_shift_4(wave_bg)
        u_rm, d_rm, l_rm, r_rm = _circular_shift_4(wave_rem)
        u_ag, d_ag, l_ag, r_ag = _circular_shift_4(wave_age)

        cand_bg = torch.full_like(disp_m, inf_f)
        cand_rm = torch.zeros_like(wave_rem)
        cand_ag = torch.full_like(wave_age, inf_i)

        for nb_b, nb_r, nb_a in ((u_bg, u_rm, u_ag), (d_bg, d_rm, d_ag), (l_bg, l_rm, l_ag), (r_bg, r_rm, r_ag)):
            valid = (nb_r > 0) & (nb_b < 1e5) & (disp_m > nb_b + 0.35 * jump_thr)
            nxt_a = nb_a + 1
            better = valid & (
                (cand_bg >= 1e5)
                | (nb_b < cand_bg - 0.015)
                | ((torch.abs(nb_b - cand_bg) <= 0.015) & (nxt_a < cand_ag))
            )
            cand_bg = torch.where(better, nb_b, cand_bg)
            cand_rm = torch.where(better, nb_r - 1, cand_rm)
            cand_ag = torch.where(better, nxt_a, cand_ag)

        improved = (cand_bg < 1e5) & (
            (best_age >= inf_i)
            | (cand_bg < best_bg - 0.015)
            | ((torch.abs(cand_bg - best_bg) <= 0.015) & (cand_ag < best_age))
        )
        best_bg = torch.where(improved, cand_bg, best_bg)
        best_age = torch.where(improved, cand_ag, best_age)
        wave_bg = torch.where(improved, cand_bg, torch.full_like(wave_bg, inf_f))
        wave_rem = torch.where(improved, cand_rm, torch.zeros_like(wave_rem))
        wave_age = torch.where(improved, cand_ag, torch.full_like(wave_age, inf_i))

    parallax_hole_m = best_age < inf_i

    # Stage 2: Build a bounded transition collar ONLY inward onto huge continuous foreground regions
    # (never crossing back across cliffs into background!).
    # Inside `parallax_hole_m`, Layer 1 stays strictly at extrapolated background depth.
    # Across `collar_steps` inward into continuous FG, Layer 1 smoothly ramps back to `disp_m`
    # while Layer 0 stays opaque (1.0), and across `fade_steps` further inward Layer 0 fades 1->0
    # right on top of identical Layer-1 surface!
    collar_steps = 6
    fade_steps = 6

    cur_mask = parallax_hole_m.clone()
    cur_bg = best_bg.clone()
    collar_step_idx = torch.zeros((mh, mw), device=device, dtype=torch.int32)

    for step in range(1, collar_steps + 1):
        u_m, d_m, l_m, r_m = _circular_shift_4(cur_mask.float())
        nb_has = (u_m + d_m + l_m + r_m) > 0.5
        u_d, d_d, l_d, r_d = _circular_shift_4(disp_m)
        u_b, d_b, l_b, r_b = _circular_shift_4(cur_bg)
        # Only step inward across continuous FG surface (not jumping back down into background!)
        nb_fg_min = torch.minimum(
            torch.minimum(torch.where(u_m > 0.5, u_d, torch.full_like(disp_m, inf_f)), torch.where(d_m > 0.5, d_d, torch.full_like(disp_m, inf_f))),
            torch.minimum(torch.where(l_m > 0.5, l_d, torch.full_like(disp_m, inf_f)), torch.where(r_m > 0.5, r_d, torch.full_like(disp_m, inf_f))),
        )
        nb_bg_min = torch.minimum(
            torch.minimum(torch.where(u_m > 0.5, u_b, torch.full_like(disp_m, inf_f)), torch.where(d_m > 0.5, d_b, torch.full_like(disp_m, inf_f))),
            torch.minimum(torch.where(l_m > 0.5, l_b, torch.full_like(disp_m, inf_f)), torch.where(r_m > 0.5, r_b, torch.full_like(disp_m, inf_f))),
        )
        cont_fg = (~cur_mask) & nb_has & (disp_m > nb_bg_min + 0.35 * jump_thr) & (torch.abs(disp_m - nb_fg_min) <= jump_thr)
        collar_step_idx = torch.where(cont_fg, torch.full_like(collar_step_idx, step), collar_step_idx)
        cur_bg = torch.where(cont_fg, nb_bg_min, cur_bg)
        cur_mask = cur_mask | cont_fg

    collar_mask_m = collar_step_idx > 0

    # Smooth harmonic relaxation strictly inside `parallax_hole_m` (keeping background boundary anchored!)
    bg_disp_m = torch.where(parallax_hole_m, best_bg.clamp_max(disp_m), disp_m)
    for _ in range(18):
        u_v, d_v, l_v, r_v = _circular_shift_4(bg_disp_m)
        # Ignore collar/FG interior neighbors during hole smoothing so FG depth never leaks into hole!
        w_u = (~collar_mask_m)
        u_m2, d_m2, l_m2, r_m2 = _circular_shift_4(w_u.float())
        num = u_v * u_m2 + d_v * d_m2 + l_v * l_m2 + r_v * r_m2
        den = (u_m2 + d_m2 + l_m2 + r_m2).clamp_min(1e-5)
        avg_v = torch.where(den > 0.5, num / den, bg_disp_m)
        bg_disp_m = torch.where(parallax_hole_m, torch.minimum(avg_v, disp_m), bg_disp_m)

    # Inside `collar_mask_m`, smoothly ramp Layer 1 depth from extrapolated `cur_bg` up to `disp_m`
    collar_t = collar_step_idx.to(torch.float32) / float(collar_steps + 1)
    bg_disp_m = torch.where(collar_mask_m, (1.0 - collar_t) * cur_bg.clamp_max(disp_m) + collar_t * disp_m, bg_disp_m)

    # Stage 3: Smooth Layer-0 fade band (`fade_steps`) further inward over continuous FG where Layer 1 == disp_m
    fade_weight_m = torch.where(parallax_hole_m | collar_mask_m, torch.ones_like(disp_m), torch.zeros_like(disp_m))
    fade_front = parallax_hole_m | collar_mask_m
    for step in range(1, fade_steps + 1):
        u_m, d_m, l_m, r_m = _circular_shift_4(fade_front.float())
        nb_has = (u_m + d_m + l_m + r_m) > 0.5
        u_d, d_d, l_d, r_d = _circular_shift_4(disp_m)
        nb_fg_min = torch.minimum(
            torch.minimum(torch.where(u_m > 0.5, u_d, torch.full_like(disp_m, inf_f)), torch.where(d_m > 0.5, d_d, torch.full_like(disp_m, inf_f))),
            torch.minimum(torch.where(l_m > 0.5, l_d, torch.full_like(disp_m, inf_f)), torch.where(r_m > 0.5, r_d, torch.full_like(disp_m, inf_f))),
        )
        cont_fade = (~fade_front) & nb_has & (torch.abs(disp_m - nb_fg_min) <= jump_thr)
        w_val = 1.0 - (step / float(fade_steps + 1))
        fade_weight_m = torch.where(cont_fade, torch.full_like(fade_weight_m, w_val), fade_weight_m)
        fade_front = fade_front | cont_fade

    return bg_disp_m, parallax_hole_m, collar_mask_m, fade_weight_m


@torch.inference_mode()
def build_sixdof_ldi(
    fg_rgb: torch.Tensor,  # [3, H, W] float32 in [0, 1]
    radial_m: torch.Tensor,  # [H, W] float32 calibrated + snapped (+ optional ViTMatte) depth
    boundary_alpha: torch.Tensor | None = None,  # [H, W] float32 in [0, 1]
    config: SixDoFConfig | None = None,
) -> SixDoFSceneData:
    """Build a 2-layer 6DoF spherical scene geometry (Layer 1 background + extended-skirt Layer 0)."""
    cfg = config or SixDoFConfig()
    _, h, w = fg_rgb.shape
    device = fg_rgb.device

    d0_raw = radial_m.to(device=device, dtype=torch.float32)
    # Apply C1 soft-knee near comfort floor (linear >= 1.75 m, smoothly easing close-ups to >= min_depth_m)
    # so close hands/tables/diners never trigger Quest 3 binocular eye strain.
    d_fin = torch.where(
        torch.isinf(d0_raw) | (d0_raw >= cfg.sky_depth_m),
        torch.full_like(d0_raw, cfg.sky_depth_m),
        d0_raw.clamp(0.15, cfg.sky_depth_m),
    )
    disp_raw = 1.0 / d_fin
    disp_knee = 1.0 / max(cfg.comfort_knee_start_m, cfg.min_depth_m + 0.05)
    disp_max = 1.0 / cfg.min_depth_m
    headroom = max(disp_max - disp_knee, 1e-4)
    excess = (disp_raw - disp_knee).clamp_min(0.0)
    disp_comfort = torch.where(
        disp_raw <= disp_knee,
        disp_raw,
        disp_knee + headroom * torch.tanh(excess / headroom),
    )
    d0 = (1.0 / disp_comfort.clamp_min(1.0 / cfg.sky_depth_m)).clamp(cfg.min_depth_m, cfg.sky_depth_m)
    disp0 = 1.0 / d0

    if boundary_alpha is None:
        alpha0 = torch.ones((h, w), device=device, dtype=torch.float32)
    else:
        alpha0 = boundary_alpha.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

    fg_mw = min(cfg.fg_mesh_width, w)
    fg_mh = min(cfg.fg_mesh_height, h)
    bg_mw = min(cfg.bg_mesh_width, w)
    bg_mh = min(cfg.bg_mesh_height, h)

    disp_m = F.interpolate(disp0[None, None], size=(fg_mh, fg_mw), mode="nearest")[0, 0]

    bg_disp_m, parallax_hole_m, collar_mask_m, fade_weight_m = _propagate_2d_background_depth(
        disp_m,
        jump_thr=cfg.disp_jump_thresh,
        cliff_log_thresh=cfg.cliff_log_thresh,
        head_box_m=cfg.head_box_m,
    )

    bg_disp_hr = F.interpolate(
        bg_disp_m[None, None], size=(h, w), mode="bilinear", align_corners=False
    )[0, 0]
    bg_disp_hr = torch.minimum(bg_disp_hr, disp0)
    bg_radial_hr = (1.0 / bg_disp_hr.clamp_min(1.0 / cfg.sky_depth_m)).clamp(cfg.min_depth_m, cfg.sky_depth_m)

    # Full-res pixel-accurate masks:
    # - `is_fg_cliff_side`: pixel sits strictly in front of Layer 1 background
    # - `fade_hr`: smooth 1->0 coverage weight across the continuous ground/cliff merge band
    jump_thr = cfg.disp_jump_thresh
    disp_sep = disp0 - bg_disp_hr
    is_soft_fringe = alpha0 < 0.99

    fade_hr = F.interpolate(fade_weight_m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    hole_hr_coarse = F.interpolate(
        parallax_hole_m.float()[None, None], size=(h, w), mode="bilinear", align_corners=False
    )[0, 0]

    # Separate true foreground pixels (disp0 strictly above Layer 1, OR inside continuous collar/fade zone)
    # from background skirt pixels (which sit just OUTSIDE a depth cliff where disp_sep ~ 0!).
    # Restrict continuous fade strictly to `merge_mask_m` (collar + inward continuous fade band) so
    # bilinear fade NEVER leaks an outer fuzzy halo onto background sky/water outside depth cliffs!
    merge_mask_m = collar_mask_m | ((fade_weight_m > 0.01) & (~parallax_hole_m))
    merge_mask_hr = (
        F.interpolate(merge_mask_m.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5
    )

    in_fg_parallax = (hole_hr_coarse > 0.15) & (disp_sep > 0.35 * jump_thr)
    in_cont_merge = merge_mask_hr & (~in_fg_parallax)

    fg_alpha_base = torch.where(
        in_fg_parallax,
        torch.ones_like(fade_hr),
        torch.where(in_cont_merge, fade_hr.clamp(0.0, 1.0), torch.zeros_like(fade_hr)),
    )
    # Apply ViTMatte / snapping soft fringe alpha ONLY along actual FG cliff silhouettes (never punching holes
    # in distant non-occluder background areas!)
    fg_alpha_hr = torch.where(
        is_soft_fringe & ((hole_hr_coarse > 0.05) | (disp_sep > 0.25 * jump_thr)),
        alpha0,
        fg_alpha_base,
    )

    fg_occ_hr = in_fg_parallax | (is_soft_fringe & (hole_hr_coarse > 0.05))
    hole_mask_hr = fg_occ_hr

    # Layer 0 active mesh mask + outward foreground-depth skirt (`skirt_cells` cells)
    active_hr_m = F.max_pool2d(
        (fg_alpha_hr > 0.01).float()[None, None],
        kernel_size=(max(1, h // fg_mh), max(1, w // fg_mw)),
        stride=(max(1, h // fg_mh), max(1, w // fg_mw)),
    )
    if active_hr_m.shape[-2:] != (fg_mh, fg_mw):
        active_hr_m = F.interpolate(active_hr_m, size=(fg_mh, fg_mw), mode="nearest")
    fg_core_m = parallax_hole_m | collar_mask_m | (fade_weight_m > 0.01) | (active_hr_m[0, 0] > 0.5)

    fg_mesh_disp = disp_m.clone()
    fg_mesh_mask = fg_core_m.clone()
    for _ in range(max(0, cfg.skirt_cells)):
        expanded = _circular_dilate_bool(fg_mesh_mask, 1)
        ring = expanded & (~fg_mesh_mask)
        if not bool(ring.any()):
            break
        src_d = torch.where(fg_mesh_mask, fg_mesh_disp, torch.zeros_like(fg_mesh_disp))
        pad = torch.cat((src_d[:, -1:], src_d, src_d[:, :1]), dim=1)
        pad = F.pad(pad[None, None], (0, 0, 1, 1), mode="replicate")
        nb_max = F.max_pool2d(pad, kernel_size=3, stride=1)[0, 0]
        fg_mesh_disp = torch.where(ring & (nb_max > 0.0), nb_max, fg_mesh_disp)
        fg_mesh_mask = expanded

    fg_mesh_radial_m = (1.0 / fg_mesh_disp.clamp_min(1.0 / cfg.sky_depth_m)).clamp(cfg.min_depth_m, cfg.sky_depth_m)

    if (bg_mh, bg_mw) == (fg_mh, fg_mw):
        bg_disp_out = bg_disp_m
    else:
        bg_disp_out = F.interpolate(
            bg_disp_m[None, None], size=(bg_mh, bg_mw), mode="bilinear", align_corners=False
        )[0, 0]
    bg_mesh_radial_m = (1.0 / bg_disp_out.clamp_min(1.0 / cfg.sky_depth_m)).clamp(cfg.min_depth_m, cfg.sky_depth_m)

    stats = {
        "tex_resolution": [w, h],
        "fg_mesh_resolution": [fg_mw, fg_mh],
        "bg_mesh_resolution": [bg_mw, bg_mh],
        "fg_active_pct": round(100.0 * float(fg_mesh_mask.float().mean().item()), 2),
        "hole_pct": round(100.0 * float(hole_mask_hr.float().mean().item()), 2),
        "head_box_m": cfg.head_box_m,
    }

    return SixDoFSceneData(
        fg_rgb=fg_rgb,
        bg_rgb=fg_rgb.clone(),
        fg_alpha=fg_alpha_hr,
        fg_mesh_radial_m=fg_mesh_radial_m,
        fg_mesh_mask=fg_mesh_mask,
        bg_mesh_radial_m=bg_mesh_radial_m,
        hole_mask=hole_mask_hr,
        fg_occluder_mask=fg_occ_hr,
        fg_radial_hr=d0,
        bg_radial_hr=bg_radial_hr,
        stats=stats,
    )


@torch.inference_mode()
def inpaint_sixdof_background(
    scene: SixDoFSceneData,
    *,
    inpainter: Any | None = None,
    mode: str = "lama",
    ldi_config: LDIConfig | None = None,
) -> tuple[SixDoFSceneData, dict[str, Any]]:
    """Populate `scene.bg_rgb` behind foreground occluders via BigLaMa or per-tile local push-pull."""
    cfg = ldi_config or LDIConfig()
    if not bool(scene.hole_mask.any()):
        return scene, {"mode": mode, "tiles_inpainted": 0, "hole_pct": 0.0}

    if mode == "lama":
        if inpainter is None:
            raise ValueError("BigLaMaInpainter instance is required when mode='lama'")
        tmp_ldi = TwoLayerLDI(
            fg_rgb=scene.fg_rgb,
            fg_radial_m=scene.fg_radial_hr,
            fg_alpha=scene.fg_alpha,
            bg_rgb=scene.bg_rgb,
            bg_radial_m=scene.bg_radial_hr,
            hole_mask=scene.hole_mask,
            fg_occluder_mask=scene.fg_occluder_mask,
            max_band_px=max(64, int(round(0.06 * scene.fg_rgb.shape[2]))),
        )
        tmp_ldi, stats = inpaint_ldi_background(tmp_ldi, inpainter, config=cfg)
        scene.bg_rgb = tmp_ldi.bg_rgb
        stats["mode"] = "lama"
        return scene, stats

    if mode != "fast":
        raise ValueError(f"Unsupported 6DoF inpaint mode: {mode!r} (expected 'lama' or 'fast')")

    # Per-tile depth-relative multiscale push-pull + local sensor grain matching (100% CPU-safe!).
    # Matches `inpaint_ldi_background`'s exact depth-relative occluder isolation per tile so nearby
    # water/foliage/stone/wall pixels remain unmasked context instead of collapsing to global grey!
    device = scene.fg_rgb.device
    _, h, w = scene.fg_rgb.shape
    fg_disp = 1.0 / scene.fg_radial_hr.clamp_min(0.15)
    bg_disp = 1.0 / scene.bg_radial_hr.clamp_min(0.15)
    jump_thr = cfg.disp_jump_thresh

    crop_sz = min(512, h, w)
    overlap = min(64, crop_sz // 4)
    all_tiles = build_centered_circular_grid(h, w, crop_sz, overlap)
    active_tiles: list[TileSpec] = [t for t in all_tiles if bool(slice_circular_tile(scene.hole_mask, t).any())]

    accum_rgb = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    accum_sigma = torch.zeros((3, h, w), device=device, dtype=torch.float32) if cfg.grain_match else None
    accum_w = torch.zeros((h, w), device=device, dtype=torch.float32)

    for tile in active_tiles:
        c_rgb = slice_circular_tile(scene.fg_rgb, tile)
        c_hole = slice_circular_tile(scene.hole_mask, tile)
        c_fg_disp = slice_circular_tile(fg_disp, tile)
        c_bg_disp = slice_circular_tile(bg_disp, tile)

        hole_bg_field = _jump_flood_hole_bg_disp(c_bg_disp, c_hole)
        c_occ_local = c_hole | (c_fg_disp > hole_bg_field + 0.45 * jump_thr)
        dil_outer = (
            F.max_pool2d(
                F.pad(c_hole.float()[None, None], (3, 3, 3, 3), mode="replicate"),
                kernel_size=7,
                stride=1,
            )[0, 0]
            > 0.5
        )
        c_valid_bg = ~(c_occ_local | dil_outer)
        if int(c_valid_bg.sum().item()) < 64:
            c_valid_bg = ~c_hole

        pred_c = _push_pull_fill_background(c_rgb, c_valid_bg) if bool(c_valid_bg.any()) else c_rgb
        tile_w = make_partition_tile_weight(tile, device)
        add_circular_tile(accum_rgb, pred_c * tile_w.unsqueeze(0), tile)
        add_circular_tile(accum_w, tile_w, tile)
        if accum_sigma is not None:
            sr, sg, sb = _estimate_local_grain_sigmas(c_rgb, c_valid_bg, strength=cfg.grain_strength)
            sig_t = torch.tensor([sr, sg, sb], device=device, dtype=torch.float32)[:, None, None]
            add_circular_tile(accum_sigma, sig_t * tile_w.unsqueeze(0), tile)

    filled = accum_w > 1e-6
    inv_w = 1.0 / accum_w.clamp_min(1e-6)
    blended_bg = torch.where(filled.unsqueeze(0), (accum_rgb * inv_w.unsqueeze(0)).clamp(0.0, 1.0), scene.fg_rgb)

    if accum_sigma is not None:
        sigma_map = torch.where(filled.unsqueeze(0), accum_sigma * inv_w.unsqueeze(0), torch.zeros_like(accum_sigma))
        if float(sigma_map.max().item()) >= 0.0015:
            gen = torch.Generator(device=device)
            gen.manual_seed(1337)
            raw_n = torch.randn((3, h, w), generator=gen, device=device, dtype=torch.float32)
            luma_n = raw_n.mean(dim=0, keepdim=True)
            corr_n = (0.65 * luma_n + 0.35 * raw_n) * _CORR_GRAIN_SCALE * sigma_map
            blended_bg = torch.where(scene.hole_mask.unsqueeze(0), (blended_bg + corr_n).clamp(0.0, 1.0), blended_bg)

    hm_f = scene.hole_mask.float()
    hm_pad = torch.cat((hm_f[:, -1:], hm_f, hm_f[:, :1]), dim=1)
    hm_pad = F.pad(hm_pad[None, None], (0, 0, 1, 1), mode="replicate")
    hm_soft = torch.maximum(hm_f, F.avg_pool2d(hm_pad, kernel_size=3, stride=1)[0, 0])
    scene.bg_rgb = (hm_soft.unsqueeze(0) * blended_bg + (1.0 - hm_soft.unsqueeze(0)) * scene.fg_rgb).clamp(0.0, 1.0)

    stats = {
        "mode": "fast",
        "tiles_inpainted": len(active_tiles),
        "hole_pct": round(100.0 * float(scene.hole_mask.float().mean().item()), 3),
    }
    return scene, stats
