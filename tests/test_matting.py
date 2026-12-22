"""Tests for depth-trimap-guided ViTMatte alpha matting & top-of-head soft-fringe LDI coverage."""

from __future__ import annotations

import torch

from vr360.config import ComfortConfig, LDIConfig, MattingConfig, SnappingConfig
from vr360.depth.matting import ViTMatteRefiner
from vr360.depth.snapping import SnappedDepthResult, snap_depth_edges
from vr360.geometry.spherical import erp_angles
from vr360.ldi.builder import build_source_ldi
from vr360.stereo.comfort import comfort_angular_shift


def test_vitmatte_zero_floating_bg_aura_and_soft_fringe_color_recovery() -> None:
    """Verify ViTMatte keeps pure BG at BG depth (no floating outline) and recovers soft fringe alpha/color."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = 512, 1024

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    # Bright white wall background + dark-brown hair-like circular foreground (soft 6-px alpha edge)
    # plus a wrap-seam foreground disk straddling x=0 and x=W-1!
    bg_col = torch.tensor([0.92, 0.91, 0.89], device=device)[:, None, None]
    fg_col = torch.tensor([0.16, 0.11, 0.08], device=device)[:, None, None]

    dist_center = torch.sqrt((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2)
    dx_wrap = torch.minimum(xx, w - xx)
    dist_wrap = torch.sqrt((yy - h * 0.5) ** 2 + dx_wrap**2)

    # Smooth 8-px feathered true alpha around radius 90 px (center) and 64 px (wrap seam)
    true_alpha_c = ((94.0 - dist_center) / 8.0).clamp(0.0, 1.0)
    true_alpha_w = ((68.0 - dist_wrap) / 8.0).clamp(0.0, 1.0)
    true_alpha = torch.maximum(true_alpha_c, true_alpha_w)

    rgb = true_alpha.unsqueeze(0) * fg_col + (1.0 - true_alpha.unsqueeze(0)) * bg_col

    # Simulate an imperfect coarse depth mask that slightly OVER-EXPANDS onto the white background by +5 px
    # (the exact defect that causes a floating white-wall outline in 3D stereo if left uncorrected!)
    fg_disp = 0.85  # ~1.18 m
    bg_disp = 0.10  # 10.0 m
    coarse_fg = (dist_center <= 99.0) | (dist_wrap <= 73.0)
    coarse_disp = torch.where(
        coarse_fg,
        torch.full((h, w), fg_disp, device=device),
        torch.full((h, w), bg_disp, device=device),
    )
    coarse_radial = 1.0 / coarse_disp

    snapped = snap_depth_edges(coarse_radial, rgb, config=SnappingConfig(fg_dilate_px=0))
    refiner = ViTMatteRefiner(
        config=MattingConfig(
            enabled=True,
            crop_size=512,
            crop_overlap=64,
            crop_batch_size=2,
            trimap_in_px_8k=64,
            trimap_out_px_8k=64,
        ),
        device=device,
    )
    matted = refiner.refine(snapped, rgb)

    assert matted.stats["tiles_matted"] >= 2
    assert torch.isfinite(matted.disparity).all()
    assert torch.isfinite(matted.fg_rgb_clean).all()

    # 1. Pure background pixels just outside the soft edge (dist in [100, 112]) MUST sit on BG depth!
    bg_ring = (dist_center >= 100.0) & (dist_center <= 112.0)
    bg_ring_fg_leak = (matted.disparity[bg_ring] > 0.45).float().mean().item()
    assert bg_ring_fg_leak < 0.02, f"Floating background aura leaked onto FG depth: {bg_ring_fg_leak:.3f}"
    assert bool((matted.boundary_alpha[bg_ring] == 1.0).all())

    # 2. Solid interior FG (dist <= 75) MUST stay at FG depth with alpha == 1.0
    fg_core = dist_center <= 75.0
    assert (matted.disparity[fg_core] > 0.70).float().mean().item() > 0.99
    assert bool((matted.boundary_alpha[fg_core] == 1.0).all())

    # 3. Semi-transparent fringe pixels exist and have decontaminated RGB darker (closer to true dark hair)
    #    than raw white-blended RGB (no white wall halo AND no NaN/negative ringing!)
    semi = (matted.boundary_alpha > 0.05) & (matted.boundary_alpha < 0.95)
    assert int(semi.sum().item()) > 100, "Expected ViTMatte to detect continuous semi-transparent fringe pixels"
    raw_luma_semi = rgb.mean(dim=0)[semi].mean().item()
    clean_luma_semi = matted.fg_rgb_clean.mean(dim=0)[semi].mean().item()
    assert clean_luma_semi < raw_luma_semi - 0.05, (
        f"Expected regularized FG recovery to remove bright BG wall tint: raw={raw_luma_semi:.3f}, clean={clean_luma_semi:.3f}"
    )

    # 4. Wrap-seam symmetry: x=0 and x=W-1 inside wrap disk both stay solidly FG
    seam_core = (yy[:, 0] >= h * 0.5 - 45) & (yy[:, 0] <= h * 0.5 + 45)
    assert bool((matted.disparity[seam_core, 0] > 0.70).all())
    assert bool((matted.disparity[seam_core, w - 1] > 0.70).all())


def test_ldi_covers_horizontal_top_of_head_soft_fringe() -> None:
    """Verify build_source_ldi includes horizontal top-of-head semi-transparent fringes in Layer 1 hole_mask."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = 256, 512
    _, phi = erp_angles(h, w, device=device)

    rgb = torch.full((3, h, w), 0.7, device=device, dtype=torch.float32)
    radial_m = torch.full((h, w), 10.0, device=device, dtype=torch.float32)
    alpha = torch.ones((h, w), device=device, dtype=torch.float32)

    # Wide foreground box (wider than 2*max_band_px) so its top-center edge is NOT hit by horizontal L/R waves
    radial_m[100:180, 120:390] = 1.2
    # 4-px semi-transparent hair fringe right along the top horizontal edge!
    alpha[100:104, 120:390] = 0.45

    delta = comfort_angular_shift(radial_m, phi, config=ComfortConfig(), apply_soft_knee=True)
    ldi = build_source_ldi(rgb, radial_m, delta, boundary_alpha=alpha, config=LDIConfig())

    # Top-center fringe (far from left/right vertical edges) MUST be inside hole_mask with ~10 m BG depth!
    top_center_fringe = slice(100, 104), slice(220, 290)
    assert bool(ldi.hole_mask[top_center_fringe].all()), "Top-of-head soft fringe was missed by LDI hole_mask"
    err_bg_d = (ldi.bg_radial_m[top_center_fringe] - 10.0).abs().max().item()
    assert err_bg_d < 0.05, f"Top-of-head soft fringe got wrong Layer 1 BG depth: err={err_bg_d:.4f}"

    # Verify disabled matting cleanly returns a passthrough
    ref_off = ViTMatteRefiner(config=MattingConfig(enabled=False), device=device)
    dummy_snapped = SnappedDepthResult(
        radial_m=radial_m,
        disparity=1.0 / radial_m,
        discontinuity_mask=torch.zeros((h, w), device=device, dtype=torch.bool),
        boundary_alpha=alpha,
        fg_rgb_clean=rgb,
    )
    res_off = ref_off.refine(dummy_snapped, rgb)
    assert res_off.stats["enabled"] is False
    assert torch.equal(res_off.radial_m, radial_m)


def test_vitmatte_multi_depth_tile_no_cross_object_bleed() -> None:
    """Verify a close foreground object never bleeds its depth onto a separate midground object in the same tile."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = 512, 512

    # Background at disp=0.05 (20 m)
    rgb = torch.full((3, h, w), 0.85, device=device, dtype=torch.float32)
    disp = torch.full((h, w), 0.05, device=device, dtype=torch.float32)

    # Object A: close foreground block on right (disp=0.80 -> 1.25 m)
    rgb[:, 140:380, 300:460] = torch.tensor([0.2, 0.25, 0.3], device=device)[:, None, None]
    disp[140:380, 300:460] = 0.80

    # Object B: separate midground vertical pillar on left (disp=0.22 -> 4.5 m), 140 px away in the SAME tile!
    rgb[:, 100:420, 80:140] = torch.tensor([0.75, 0.35, 0.12], device=device)[:, None, None]
    disp[100:420, 80:140] = 0.22

    snapped = SnappedDepthResult(
        radial_m=1.0 / disp,
        disparity=disp,
        discontinuity_mask=torch.zeros((h, w), device=device, dtype=torch.bool),
        boundary_alpha=torch.ones((h, w), device=device, dtype=torch.float32),
        fg_rgb_clean=rgb,
    )
    refiner = ViTMatteRefiner(
        config=MattingConfig(enabled=True, crop_size=512, crop_overlap=64, crop_batch_size=1),
        device=device,
    )
    matted = refiner.refine(snapped, rgb)

    # Pillar region [100:420, 60:160] MUST stay strictly <= 0.25 (ZERO depth bleed from Object A's 0.80!)
    pillar_max_disp = matted.disparity[100:420, 60:160].max().item()
    assert pillar_max_disp <= 0.25, (
        f"Close object (0.80) bled depth onto midground pillar (0.22): max={pillar_max_disp:.3f}"
    )
