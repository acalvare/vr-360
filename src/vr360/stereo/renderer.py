"""Crack-free GPU per-row 1D & 2-pass premultiplied LDI ODS warp renderer (M0–M3).

Implements vectorized PyTorch CUDA z-buffered 1D interval rasterization per scanline:
- Zero single-pixel cracks on continuous surfaces & foreshortened slopes
- Zero GPU->CPU sync stalls inside scanline rasterization loops (scatter_reduce_ throughout)
- Exact circular horizontal wrap across the +-180° equirectangular seam
- Exact sub-pixel linear RGB / RGBA sampling + sub-pixel endpoint coverage anti-aliasing
- 2-Pass Premultiplied Layer-0 LDI compositing (`render_ods_ldi`):
  - Layer 1 renders shared source-space inpainted background first
  - Layer 0 Pass 1 renders opaque core (`alpha >= 0.90`) + sub-pixel silhouette endpoint AA
  - Layer 0 Pass 2 renders premultiplied soft fringe (`0 < alpha < 0.95`) strictly over closer
    surfaces (`z_fringe < 0.95 * z_pass1`), eliminating 3-layer X-ray halos when a foreground
    soft rim shifts over a midground object!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from vr360.ldi.builder import TwoLayerLDI


@dataclass
class RenderResult:
    """Outputs of a stereoscopic ODS render."""

    left_rgb: torch.Tensor  # [3, H, W] float32 in [0, 1]
    right_rgb: torch.Tensor  # [3, H, W] float32 in [0, 1]
    left_disocclusion: torch.Tensor  # [H, W] bool (True = Layer 0 uncovered gap)
    right_disocclusion: torch.Tensor  # [H, W] bool (True = Layer 0 uncovered gap)
    shift_px: torch.Tensor  # [H, W] float32 per-eye Layer 0 shift in pixels (>= 0)


def _sample_row_linear_circular(feat: torch.Tensor, src_x: torch.Tensor) -> torch.Tensor:
    """Sample feat [C, H, W] at continuous circular column coordinates src_x [H, W]."""
    c, h, w = feat.shape
    x_mod = torch.remainder(src_x, float(w))
    x0 = torch.floor(x_mod).to(torch.long)
    x1 = (x0 + 1) % w
    frac = (x_mod - x0.to(x_mod.dtype)).unsqueeze(0)  # [1, H, W]

    idx0 = x0.unsqueeze(0).expand(c, h, w)
    idx1 = x1.unsqueeze(0).expand(c, h, w)
    v0 = torch.gather(feat, 2, idx0)
    v1 = torch.gather(feat, 2, idx1)
    return v0 * (1.0 - frac) + v1 * frac


def _fill_disocclusions_background(
    src_x: torch.Tensor,
    z_buf: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Fill uncovered horizontal gaps using the farther (background) adjacent boundary pixel."""
    h, w = valid.shape
    device = valid.device
    col = torch.arange(w, device=device, dtype=torch.int32)[None, :].expand(h, w)

    valid2 = torch.cat((valid, valid), dim=1)
    col2 = torch.arange(2 * w, device=device, dtype=torch.int32)[None, :].expand(h, 2 * w)
    neg1 = torch.full((h, 2 * w), -1, device=device, dtype=torch.int32)

    left_cand = torch.where(valid2, col2, neg1)
    left_idx2, _ = torch.cummax(left_cand, dim=1)
    left_idx = (left_idx2[:, w:] % w).clamp_min(0).to(torch.long)

    valid2_rev = torch.flip(valid2, dims=[1])
    right_cand_rev = torch.where(valid2_rev, col2, neg1)
    right_idx2_rev, _ = torch.cummax(right_cand_rev, dim=1)
    right_idx2 = (2 * w - 1) - torch.flip(right_idx2_rev, dims=[1])
    right_idx = (right_idx2[:, :w] % w).clamp_min(0).to(torch.long)

    z_left = torch.gather(z_buf, 1, left_idx)
    z_right = torch.gather(z_buf, 1, right_idx)
    x_left = torch.gather(src_x, 1, left_idx)
    x_right = torch.gather(src_x, 1, right_idx)

    has_left = left_idx2[:, w:] >= 0
    has_right = right_idx2[:, :w] < 2 * w
    use_left = (z_left >= z_right) & has_left | (~has_right)
    filled_x = torch.where(use_left, x_left, x_right)
    any_valid = has_left | has_right
    filled_x = torch.where(any_valid, filled_x, col.to(src_x.dtype))

    return torch.where(valid, src_x, filled_x)


def _warp_single_eye_1d_detailed(
    feat: torch.Tensor,  # [C, H, W]
    radial_distance: torch.Tensor,  # [H, W]
    signed_shift_px: torch.Tensor,  # [H, W]
    *,
    src_valid_mask: torch.Tensor | None = None,  # [H, W] bool (optional subset of source pixels to warp)
    fill_mode: str = "background",
    log_depth_jump_thresh: float = 0.12,
    max_segment_span: int = 6,
    emit_endpoint_aa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Sync-free strip-chunked 1D ODS warp returning (warped, disocc, z_buf, aa_rgb, aa_cov, z_aa)."""
    c, h, w = feat.shape
    device = feat.device

    if h * w > 35_000_000 and h > 1024:
        strip_h = 1024
        warped_out = torch.empty((c, h, w), device=device, dtype=feat.dtype)
        disocc_out = torch.empty((h, w), device=device, dtype=torch.bool)
        z_out = torch.empty((h, w), device=device, dtype=torch.float32)
        aa_rgb_out = torch.empty((c, h, w), device=device, dtype=feat.dtype) if emit_endpoint_aa else None
        aa_cov_out = torch.empty((h, w), device=device, dtype=torch.float32) if emit_endpoint_aa else None
        z_aa_out = torch.empty((h, w), device=device, dtype=torch.float32) if emit_endpoint_aa else None

        for y0 in range(0, h, strip_h):
            y1 = min(h, y0 + strip_h)
            vm_s = src_valid_mask[y0:y1, :] if src_valid_mask is not None else None
            w_s, d_s, z_s, ar_s, ac_s, za_s = _warp_single_eye_1d_detailed(
                feat[:, y0:y1, :],
                radial_distance[y0:y1, :],
                signed_shift_px[y0:y1, :],
                src_valid_mask=vm_s,
                fill_mode=fill_mode,
                log_depth_jump_thresh=log_depth_jump_thresh,
                max_segment_span=max_segment_span,
                emit_endpoint_aa=emit_endpoint_aa,
            )
            warped_out[:, y0:y1, :] = w_s
            disocc_out[y0:y1, :] = d_s
            z_out[y0:y1, :] = z_s
            if emit_endpoint_aa and aa_rgb_out is not None and aa_cov_out is not None and z_aa_out is not None:
                assert ar_s is not None and ac_s is not None and za_s is not None
                aa_rgb_out[:, y0:y1, :] = ar_s
                aa_cov_out[y0:y1, :] = ac_s
                z_aa_out[y0:y1, :] = za_s
        return warped_out, disocc_out, z_out, aa_rgb_out, aa_cov_out, z_aa_out

    d = torch.where(
        torch.isinf(radial_distance),
        torch.full_like(radial_distance, 1e6, dtype=torch.float32),
        radial_distance.to(torch.float32).clamp_min(1e-4),
    )

    col = torch.arange(w, device=device, dtype=torch.float32)[None, :].expand(h, w)
    u0 = col + signed_shift_px.to(torch.float32)

    d1 = torch.roll(d, shifts=-1, dims=1)
    shift1 = torch.roll(signed_shift_px.to(torch.float32), shifts=-1, dims=1)
    u1 = (col + 1.0) + shift1

    du = u1 - u0
    log_jump = torch.abs(torch.log(d1) - torch.log(d))
    seg_ok = (du > 1e-4) & (du <= float(max_segment_span)) & (log_jump <= log_depth_jump_thresh)

    if src_valid_mask is not None:
        v0 = src_valid_mask.to(device=device, dtype=torch.bool)
        v1 = torch.roll(v0, shifts=-1, dims=1)
        seg_ok = seg_ok & v0 & v1
    else:
        v0 = torch.ones((h, w), device=device, dtype=torch.bool)

    inf_val = 1e9
    inf_t = torch.full((h, w), inf_val, device=device, dtype=torch.float32)
    neg_t = torch.full((h, w), -1.0, device=device, dtype=torch.float32)

    z_buf = torch.full((h, w), inf_val, device=device, dtype=torch.float32)
    src_x_buf = torch.full((h, w), -1.0, device=device, dtype=torch.float32)

    # --- Pass 1: Sync-free Z-buffer minimum depth ---
    prev_seg_ok = torch.roll(seg_ok, shifts=1, dims=1)
    is_isolated = v0 & (~seg_ok) & (~prev_seg_ok)
    j_pt = torch.remainder(torch.round(u0).to(torch.long), w)
    d_iso = torch.where(is_isolated, d, inf_t)
    z_buf.scatter_reduce_(1, j_pt, d_iso, reduce="amin", include_self=True)

    j_start = torch.ceil(u0).to(torch.long)
    j_end = torch.floor(u1).to(torch.long)
    du_safe = torch.where(seg_ok, du, torch.ones_like(du))

    for k in range(max_segment_span + 1):
        jk = j_start + k
        in_seg = seg_ok & (jk <= j_end)
        t = ((jk.to(torch.float32) - u0) / du_safe).clamp(0.0, 1.0)
        d_seg = d * (1.0 - t) + d1 * t
        d_masked = torch.where(in_seg, d_seg, inf_t)
        j_mod = torch.remainder(jk, w)
        z_buf.scatter_reduce_(1, j_mod, d_masked, reduce="amin", include_self=True)

    valid = z_buf < (inf_val * 0.5)

    # --- Pass 2: Sync-free winning source x coordinates via scatter_reduce_("amax") ---
    z_at_pt = torch.gather(z_buf, 1, j_pt)
    pt_wins = is_isolated & (d <= z_at_pt * (1.0 + 1e-5) + 1e-6)
    src_pt = torch.where(pt_wins, col, neg_t)
    src_x_buf.scatter_reduce_(1, j_pt, src_pt, reduce="amax", include_self=True)

    for k in range(max_segment_span + 1):
        jk = j_start + k
        in_seg = seg_ok & (jk <= j_end)
        t = ((jk.to(torch.float32) - u0) / du_safe).clamp(0.0, 1.0)
        d_seg = d * (1.0 - t) + d1 * t
        j_mod = torch.remainder(jk, w)
        z_at_j = torch.gather(z_buf, 1, j_mod)
        seg_wins = in_seg & (d_seg <= z_at_j * (1.0 + 1e-5) + 1e-6)
        src_seg = torch.where(seg_wins, torch.remainder(col + t, float(w)), neg_t)
        src_x_buf.scatter_reduce_(1, j_mod, src_seg, reduce="amax", include_self=True)

    src_x_buf = src_x_buf.clamp_min(0.0)
    disocclusion = ~valid

    if fill_mode == "background":
        src_x_filled = _fill_disocclusions_background(src_x_buf, z_buf, valid)
        warped = _sample_row_linear_circular(feat, src_x_filled)
    elif fill_mode in ("black", "transparent"):
        warped = _sample_row_linear_circular(feat, src_x_buf)
        warped = warped * valid.unsqueeze(0).to(warped.dtype)
    else:
        raise ValueError(
            f"Unsupported fill_mode={fill_mode!r}; expected 'background', 'black', or 'transparent'"
        )

    # --- Optional Sub-Pixel Silhouette Endpoint Coverage Anti-Aliasing (exact box-filter coverage!) ---
    aa_rgb: torch.Tensor | None = None
    aa_cov: torch.Tensor | None = None
    z_aa: torch.Tensor | None = None
    if emit_endpoint_aa:
        z_aa = torch.full((h, w), inf_val, device=device, dtype=torch.float32)
        aa_cov = torch.zeros((h, w), device=device, dtype=torch.float32)
        aa_src_x = torch.full((h, w), -1.0, device=device, dtype=torch.float32)

        # Left silhouette endpoint (seg starts at u0, ~prev_seg_ok): overhangs floor(u0) by cov_l = ceil(u0) - u0
        u0_fl = torch.floor(u0)
        u0_ce = torch.ceil(u0)
        cov_l = (u0_ce - u0).clamp(0.0, 1.0)
        is_left_ep = v0 & seg_ok & (~prev_seg_ok) & (cov_l > 0.02) & (cov_l < 0.98)
        j_l = torch.remainder(u0_fl.to(torch.long), w)

        # Right silhouette endpoint (prev_seg ended at u0, ~seg_ok): overhangs ceil(u0) by cov_r = u0 - floor(u0)
        cov_r = (u0 - u0_fl).clamp(0.0, 1.0)
        is_right_ep = v0 & prev_seg_ok & (~seg_ok) & (cov_r > 0.02) & (cov_r < 0.98)
        j_r = torch.remainder(u0_ce.to(torch.long), w)

        # Min-depth z-buffer for endpoint AA splats (so closer silhouette edge wins!)
        z_aa.scatter_reduce_(1, j_l, torch.where(is_left_ep, d, inf_t), reduce="amin", include_self=True)
        z_aa.scatter_reduce_(1, j_r, torch.where(is_right_ep, d, inf_t), reduce="amin", include_self=True)

        zl_win = is_left_ep & (d <= torch.gather(z_aa, 1, j_l) * (1.0 + 1e-5) + 1e-6)
        zr_win = is_right_ep & (d <= torch.gather(z_aa, 1, j_r) * (1.0 + 1e-5) + 1e-6)

        aa_cov.scatter_reduce_(1, j_l, torch.where(zl_win, cov_l, torch.zeros_like(cov_l)), reduce="amax", include_self=True)
        aa_cov.scatter_reduce_(1, j_r, torch.where(zr_win, cov_r, torch.zeros_like(cov_r)), reduce="amax", include_self=True)
        aa_src_x.scatter_reduce_(1, j_l, torch.where(zl_win, col, neg_t), reduce="amax", include_self=True)
        aa_src_x.scatter_reduce_(1, j_r, torch.where(zr_win, col, neg_t), reduce="amax", include_self=True)

        aa_has = aa_src_x >= 0.0
        aa_rgb = _sample_row_linear_circular(feat, aa_src_x.clamp_min(0.0))
        aa_cov = torch.where(aa_has, aa_cov.clamp(0.0, 1.0), torch.zeros_like(aa_cov))

    return warped, disocclusion, z_buf, aa_rgb, aa_cov, z_aa


def _warp_single_eye_1d(
    feat: torch.Tensor,
    radial_distance: torch.Tensor,
    signed_shift_px: torch.Tensor,
    *,
    fill_mode: str = "background",
    log_depth_jump_thresh: float = 0.12,
    max_segment_span: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backwards-compatible single-layer 1D ODS warp."""
    warped, disocc, _, _, _, _ = _warp_single_eye_1d_detailed(
        feat,
        radial_distance,
        signed_shift_px,
        fill_mode=fill_mode,
        log_depth_jump_thresh=log_depth_jump_thresh,
        max_segment_span=max_segment_span,
        emit_endpoint_aa=False,
    )
    return warped, disocc


def render_ods_1d(
    rgb: torch.Tensor,
    radial_distance: torch.Tensor,
    delta_rad: torch.Tensor,
    *,
    fill_mode: str = "background",
    log_depth_jump_thresh: float = 0.12,
    max_segment_span: int = 6,
) -> RenderResult:
    """Render stereoscopic Left and Right 360° ODS views via single-layer crack-free GPU 1D warping."""
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"Expected rgb shape [3, H, W], got {tuple(rgb.shape)}")
    _, h, w = rgb.shape
    if radial_distance.shape != (h, w) or delta_rad.shape != (h, w):
        raise ValueError(
            f"Shape mismatch: rgb={tuple(rgb.shape)}, "
            f"radial_distance={tuple(radial_distance.shape)}, delta_rad={tuple(delta_rad.shape)}"
        )

    shift_px = delta_rad.to(device=rgb.device, dtype=torch.float32) * (float(w) / (2.0 * math.pi))
    left_rgb, left_disocc = _warp_single_eye_1d(
        rgb,
        radial_distance,
        +shift_px,
        fill_mode=fill_mode,
        log_depth_jump_thresh=log_depth_jump_thresh,
        max_segment_span=max_segment_span,
    )
    right_rgb, right_disocc = _warp_single_eye_1d(
        rgb,
        radial_distance,
        -shift_px,
        fill_mode=fill_mode,
        log_depth_jump_thresh=log_depth_jump_thresh,
        max_segment_span=max_segment_span,
    )
    return RenderResult(
        left_rgb=left_rgb,
        right_rgb=right_rgb,
        left_disocclusion=left_disocc,
        right_disocclusion=right_disocc,
        shift_px=shift_px,
    )


@torch.inference_mode()
def render_ods_ldi(
    ldi: TwoLayerLDI,
    fg_delta_rad: torch.Tensor,
    bg_delta_rad: torch.Tensor,
    *,
    log_depth_jump_thresh: float = 0.16,
    max_segment_span: int = 6,
) -> RenderResult:
    """Render Left and Right 360° ODS views from a shared source-space 2-layer LDI.

    Uses 2-Pass Premultiplied Layer-0 compositing + Sub-Pixel Endpoint Coverage AA:
    1. Shared Layer 1 background renders first.
    2. Pass 1 warps opaque Layer-0 core (`alpha >= 0.90`) + sub-pixel endpoint AA over Layer 1,
       preserving solid midground surfaces (e.g. purple poncho in `221`) underneath foreground rims.
    3. Pass 2 warps premultiplied soft fringe (`0 < alpha < 0.95`) and composites strictly where
       `z_fringe < 0.95 * z_pass1`, eliminating 3-layer X-ray halos completely!
    """
    _, h, w = ldi.fg_rgb.shape
    device = ldi.fg_rgb.device
    px_per_rad = float(w) / (2.0 * math.pi)

    fg_shift_px = fg_delta_rad.to(device=device, dtype=torch.float32) * px_per_rad
    bg_shift_px = bg_delta_rad.to(device=device, dtype=torch.float32) * px_per_rad

    # Safety invariant: deep interior of large foreground objects (fg_occluder & ~hole_mask)
    # is always covered by opaque Layer 0; pin its Layer 1 shift to 0 and depth to +inf.
    deep_fg_interior = ldi.fg_occluder_mask & (~ldi.hole_mask)
    bg_radial_safe = torch.where(
        deep_fg_interior,
        torch.full_like(ldi.bg_radial_m, float("inf")),
        ldi.bg_radial_m,
    )
    bg_shift_safe = torch.where(deep_fg_interior, torch.zeros_like(bg_shift_px), bg_shift_px)

    opaque_mask = ldi.fg_alpha >= 0.90
    fringe_mask = (ldi.fg_alpha > 1e-3) & (ldi.fg_alpha < 0.95)
    has_fringe = bool(fringe_mask.any())
    fringe_premul = (
        torch.cat((ldi.fg_rgb * ldi.fg_alpha.unsqueeze(0), ldi.fg_alpha.unsqueeze(0)), dim=0)
        if has_fringe
        else None
    )

    def _render_eye(sign: float) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Shared Layer 1 background
        bg_eye, _, _, _, _, _ = _warp_single_eye_1d_detailed(
            ldi.bg_rgb,
            bg_radial_safe,
            sign * bg_shift_safe,
            fill_mode="background",
            log_depth_jump_thresh=log_depth_jump_thresh,
            max_segment_span=max_segment_span,
            emit_endpoint_aa=False,
        )

        # 2. Layer 0 Pass 1: Opaque core (alpha >= 0.90) + sub-pixel silhouette endpoint AA
        fg_opaque_rgb, fg_opaque_disocc, z_pass1, aa_rgb, aa_cov, z_aa = _warp_single_eye_1d_detailed(
            ldi.fg_rgb,
            ldi.fg_radial_m,
            sign * fg_shift_px,
            src_valid_mask=opaque_mask,
            fill_mode="transparent",
            log_depth_jump_thresh=log_depth_jump_thresh,
            max_segment_span=max_segment_span,
            emit_endpoint_aa=True,
        )
        base_eye = torch.where(fg_opaque_disocc.unsqueeze(0), bg_eye, fg_opaque_rgb)

        # 3. Layer 0 Pass 2: Premultiplied soft fringe (0 < alpha < 0.95) over solid Pass-1 base_eye!
        fringe_in_front = torch.zeros((h, w), device=device, dtype=torch.bool)
        if has_fringe and fringe_premul is not None:
            fringe_rgba, fringe_disocc, z_fringe, _, _, _ = _warp_single_eye_1d_detailed(
                fringe_premul,
                ldi.fg_radial_m,
                sign * fg_shift_px,
                src_valid_mask=fringe_mask,
                fill_mode="transparent",
                log_depth_jump_thresh=log_depth_jump_thresh,
                max_segment_span=max_segment_span,
                emit_endpoint_aa=False,
            )
            fringe_in_front = (~fringe_disocc) & (z_fringe < 0.95 * z_pass1)

        # Apply sub-pixel endpoint AA strictly on hard silhouette edges (not already covered by
        # Pass-2 soft fringe, avoiding double alpha blending on ViTMatte hair edges!)
        aa_applied = torch.zeros((h, w), device=device, dtype=torch.bool)
        if aa_rgb is not None and aa_cov is not None and z_aa is not None:
            aa_applied = (aa_cov > 1e-3) & (z_aa < 0.95 * z_pass1) & (~fringe_in_front)
            eff_cov = torch.where(aa_applied, aa_cov, torch.zeros_like(aa_cov)).unsqueeze(0)
            base_eye = eff_cov * aa_rgb + (1.0 - eff_cov) * base_eye

        if has_fringe and fringe_premul is not None:
            f_rgb = torch.where(fringe_in_front.unsqueeze(0), fringe_rgba[:3], torch.zeros_like(base_eye))
            f_a = torch.where(
                fringe_in_front.unsqueeze(0),
                fringe_rgba[3:4].clamp(0.0, 1.0),
                torch.zeros_like(fringe_rgba[3:4]),
            )
            comp = f_rgb + (1.0 - f_a) * base_eye
        else:
            comp = base_eye

        # Pure Layer-1 disocclusion mask excludes pixels partially/fully covered by Layer-0 AA or fringe
        disocc = fg_opaque_disocc & (~aa_applied) & (~fringe_in_front)
        return comp.clamp(0.0, 1.0), disocc

    left_rgb, left_disocc = _render_eye(+1.0)
    right_rgb, right_disocc = _render_eye(-1.0)

    return RenderResult(
        left_rgb=left_rgb,
        right_rgb=right_rgb,
        left_disocclusion=left_disocc,
        right_disocclusion=right_disocc,
        shift_px=fg_shift_px,
    )
