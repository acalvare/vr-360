"""Tests for Milestone 1: metric floor scale recovery, sky/nadir cleanup, auto comfort, bimodal snapping, and float16 cache."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from vr360.calibration.synthetic_gt import SyntheticSceneSpec, render_synthetic_ods_gt
from vr360.config import ComfortConfig, ScaleConfig, SnappingConfig
from vr360.depth.base import DepthPrediction
from vr360.depth.cache import load_depth_cache, save_depth_cache
from vr360.depth.scale import (
    calibrate_metric_depth,
    enforce_circular_seam_continuity,
    estimate_ground_plane_scale,
)
from vr360.depth.snapping import snap_depth_edges
from vr360.geometry.spherical import erp_angles
from vr360.stereo.comfort import compute_auto_comfort_shift, pole_merge_weight


def test_default_pole_merge_50_to_75_deg() -> None:
    """Locked-in Quest 3 calibration uses 50° -> 75° smoothstep pole fade."""
    phi_deg = torch.tensor([-80.0, -75.0, -62.5, -50.0, 0.0, 50.0, 62.5, 75.0, 80.0])
    w = pole_merge_weight(torch.deg2rad(phi_deg))
    assert w[0].item() == 0.0 and w[1].item() == 0.0
    assert abs(w[2].item() - 0.5) < 1e-5
    assert w[3].item() == 1.0 and w[4].item() == 1.0 and w[5].item() == 1.0
    assert abs(w[6].item() - 0.5) < 1e-5
    assert w[7].item() == 0.0 and w[8].item() == 0.0


def test_auto_comfort_caps_closeups_and_never_boosts_far_scenes() -> None:
    """Auto per-photo Delta_max caps near subjects at <= 1.90 deg (~0.965 m) and never hyperstereos far scenes."""
    h, w = 256, 512
    _, phi = erp_angles(h, w)
    cfg = ComfortConfig()  # 1.05 -> 1.90 deg, 50 -> 75 deg

    # Case 1: Extreme close-up scene (0.4 m foreground)
    d_near = torch.full((h, w), 0.4, dtype=torch.float32)
    delta_near, info_near = compute_auto_comfort_shift(d_near, phi, cfg)
    assert math.degrees(delta_near.max().item()) <= cfg.max_shift_deg + 1e-4
    assert info_near["auto_delta_max_deg"] <= cfg.max_shift_deg + 1e-4
    # Polar caps >= 75° strictly 0
    assert torch.all(delta_near[phi.abs() >= math.radians(75.0)] == 0.0)

    # Case 2: Far landscape scene (all objects >= 4.0 m -> raw shift <= 0.46 deg)
    d_far = torch.full((h, w), 4.0, dtype=torch.float32)
    delta_far, _ = compute_auto_comfort_shift(d_far, phi, cfg)
    expected_eq = math.asin(0.5 * cfg.ipd_m / 4.0)
    assert abs(delta_far[h // 2, 0].item() - expected_eq) < 1e-5


def test_metric_scale_recovery_and_nadir_sky_cleanup_on_synthetic_gt() -> None:
    """Verify floor-plane camera-height fit recovers true metric scale (<1.5% err) and cleans nadir/sky."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = SyntheticSceneSpec(cam_height_m=1.60)
    gt = render_synthetic_ods_gt(height=256, width=512, spec=spec, device=device)
    _, phi = erp_angles(256, 512, device=device)

    # Distort true metric depth by an arbitrary unknown factor (simulating scale-invariant DA²)
    true_scale = 3.70
    raw_d = gt.radial_distance_m / true_scale

    # Inject a nasty 0.08 m selfie-stick/hand artifact right in the nadir cap (phi < -78°)
    nadir_rows = phi < math.radians(-78.0)
    raw_d = raw_d.clone()
    raw_d[nadir_rows, :] = 0.08 / true_scale

    # Inject a small artificial wrap-seam step at x=0 vs x=W-1
    scale_est, conf, _ = estimate_ground_plane_scale(raw_d, phi, cam_height_m=1.60)
    assert conf > 0.70, f"Expected high floor confidence on flat synthetic floor, got {conf}"
    rel_err = abs(scale_est - true_scale) / true_scale
    assert rel_err < 0.015, f"Floor scale recovery error too large: {scale_est:.4f} vs {true_scale:.4f}"

    cal = calibrate_metric_depth(
        raw_d,
        is_already_metric=False,
        config=ScaleConfig(cam_height_m=1.60, sky_distance_m=45.0),
    )
    # Sky stays strictly +inf
    assert bool(torch.isinf(cal.radial_m[gt.object_id_center == 0]).all())
    # Nadir artifact was smoothly replaced onto the fitted ~1.6 m ground plane (not 0.08 m!)
    nadir_min = cal.radial_m[nadir_rows].min().item()
    assert nadir_min > 1.45, f"Nadir selfie-stick artifact was not cleaned onto ground plane: min={nadir_min:.3f}m"

    # Seam continuity helper removes an artificial seam jump
    stepped = cal.radial_m.clone()
    stepped[:, :32] = stepped[:, :32] * 1.25
    smoothed = enforce_circular_seam_continuity(stepped, blend_width_px=16)
    finite_seam = torch.isfinite(smoothed[:, 0]) & torch.isfinite(smoothed[:, -1])
    seam_gap = (torch.log(smoothed[finite_seam, 0]) - torch.log(smoothed[finite_seam, -1])).abs().max().item()
    assert seam_gap < 0.02, f"Residual wrap seam log gap too large: {seam_gap:.4f}"


def test_bimodal_edge_snapping_eliminates_bilinear_halo_ramps() -> None:
    """Verify coarse-to-fine bimodal snapping collapses a 16-px bilinear ramp to a crisp 1-px silhouette."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = 512, 1024

    # Sharp foreground red-orange "head" + wrap-seam foreground block against cool blue sky background
    rgb = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    rgb[0] = 0.12
    rgb[1] = 0.45
    rgb[2] = 0.88

    fg_mask = torch.zeros((h, w), device=device, dtype=torch.bool)
    # Center circular head (radius 80 px)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    fg_mask |= ((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= 80.0**2
    # Wrap-seam foreground vertical block straddling x=0 and x=W-1!
    fg_mask |= ((yy >= h // 2 - 60) & (yy <= h // 2 + 60) & ((xx < 32) | (xx >= w - 32)))

    rgb[:, fg_mask] = torch.tensor([0.86, 0.28, 0.18], device=device)[:, None]

    # True sharp disparity: FG = 1.0 (1.0 m), BG = 0.05 (20.0 m)
    true_disp = torch.where(fg_mask, torch.full((h, w), 1.0, device=device), torch.full((h, w), 0.05, device=device))

    # Simulate low-res model output (1/8 resolution -> severe ~16-px bilinear ramp when upsampled!)
    disp_lr = F.interpolate(true_disp[None, None], size=(h // 8, w // 8), mode="area").squeeze(0).squeeze(0)
    radial_lr = 1.0 / disp_lr.clamp_min(1e-4)

    # Measure bilinear ghost pixels (intermediate disparity in [0.25, 0.80])
    disp_bilin = F.interpolate(disp_lr[None, None], size=(h, w), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
    ghost_bilin = int(((disp_bilin > 0.25) & (disp_bilin < 0.80)).sum().item())
    assert ghost_bilin > 4000, "Expected thousands of bilinear ghost halo pixels before snapping"

    # Run bimodal discontinuity snapping
    snapped = snap_depth_edges(radial_lr, rgb, config=SnappingConfig())
    ghost_snapped = int(((snapped.disparity > 0.25) & (snapped.disparity < 0.80)).sum().item())

    # Bimodal snapping should eliminate > 90% of intermediate ghost halo pixels!
    assert ghost_snapped < ghost_bilin * 0.10, (
        f"Bimodal snapping left too many intermediate ghost pixels: {ghost_snapped} vs bilinear {ghost_bilin}"
    )

    # Classification accuracy vs ground-truth silhouette (including across the +-180° wrap seam!)
    pred_fg = snapped.disparity > 0.50
    acc = (pred_fg == fg_mask).float().mean().item()
    assert acc > 0.992, f"Snapped silhouette accuracy too low: {acc:.4f}"

    # Verify wrap seam consistency: column 0 and column W-1 inside the wrap block both snapped to FG
    seam_band = (yy[:, 0] >= h // 2 - 50) & (yy[:, 0] <= h // 2 + 50)
    assert bool(pred_fg[seam_band, 0].all()) and bool(pred_fg[seam_band, w - 1].all())

    # Interior foreground pixels remain fully opaque alpha == 1.0
    interior_fg = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= 65.0**2
    assert bool((snapped.boundary_alpha[interior_fg] == 1.0).all())


def test_float16_depth_cache_roundtrip(tmp_path: Path) -> None:
    """Verify float16 log-distance disk cache preserves finite depths (<0.5% err) and exact sky mask."""
    h, w = 128, 256
    d = torch.linspace(0.5, 40.0, w)[None, :].expand(h, w).clone()
    sky = torch.zeros((h, w), dtype=torch.bool)
    sky[:30, :] = True
    d[sky] = float("inf")

    pred = DepthPrediction(
        radial_distance_m=d,
        raw_relative=d,
        model_name="moge2",
        scale_factor=1.0,
        is_metric=True,
        sky_mask=sky,
        meta={"test": True},
    )
    save_depth_cache(tmp_path, "sample_01", pred)
    loaded = load_depth_cache(tmp_path, "sample_01", "moge2", device="cpu")
    assert loaded is not None
    assert loaded.is_metric is True
    assert torch.equal(torch.isinf(loaded.radial_distance_m), sky)
    fin = ~sky
    rel_err = ((loaded.radial_distance_m[fin] - d[fin]).abs() / d[fin]).max().item()
    assert rel_err < 0.005, f"Float16 depth cache max relative error too high: {rel_err:.5f}"
