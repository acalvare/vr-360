"""Analytic synthetic 360° ODS ground-truth test suite.

Independently raytraces exact 3D ODS cameras (spheres, floor, sky, thin vertical wrap-seam pole)
and verifies:
1. Stereo eye sign (Left shifts RIGHT +Delta, Right shifts LEFT -Delta, sky shifts 0)
2. Scale / disparity magnitude across multiple distances (1.0m, 1.5m, 2.5m, 4.5m)
3. Pixel-level accuracy of GPU 1D ODS warp renderer against exact raytraced ground truth
4. Wrap-seam continuity across theta = +-180° (thin pole crossing columns W-1 <-> 0)
5. Pole fade (|phi| >= 80° strictly identical between Left and Right eyes, smooth 60°->80° taper)
6. Quest 3 calibration panorama sanity (8192x8192 baseline JPEG, eye badges, ladder sign)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from vr360.calibration.synthetic_gt import SyntheticSceneSpec, render_synthetic_ods_gt
from vr360.config import ComfortConfig
from vr360.geometry.spherical import erp_angles
from vr360.io.images import get_turbojpeg
from vr360.stereo.comfort import comfort_angular_shift
from vr360.stereo.renderer import render_ods_1d


def _circular_mean_x(mask: torch.Tensor) -> float:
    """Compute circular mean column coordinate in [0, W) of a 2D boolean mask."""
    _, w = mask.shape
    ys, xs = torch.where(mask)
    assert xs.numel() > 0, "Mask is empty"
    ang = xs.to(torch.float64) * (2.0 * math.pi / float(w))
    mean_ang = math.atan2(torch.sin(ang).mean().item(), torch.cos(ang).mean().item())
    if mean_ang < 0:
        mean_ang += 2.0 * math.pi
    return mean_ang * (float(w) / (2.0 * math.pi))


def _circular_delta_x(x_after: float, x_before: float, width: int) -> float:
    """Signed shortest circular difference (x_after - x_before) in (-W/2, W/2]."""
    d = (x_after - x_before) % float(width)
    if d > 0.5 * width:
        d -= float(width)
    return d


def _best_row_shift_xcorr(a: torch.Tensor, b: torch.Tensor, max_lag: int = 40) -> float:
    """Estimate signed shift `s` such that b(x) ~= a(x - s) (i.e. a shifted right by +s)."""
    # a, b shape: [C, H_band, W]
    a_f = a.float() - a.float().mean()
    b_f = b.float() - b.float().mean()
    best_lag = 0
    best_score = -1e18
    for lag in range(-max_lag, max_lag + 1):
        shifted = torch.roll(a_f, shifts=lag, dims=2)
        score = float((shifted * b_f).sum().item())
        if score > best_score:
            best_score = score
            best_lag = lag
    return float(best_lag)


@pytest.fixture(scope="module")
def synthetic_gt():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = SyntheticSceneSpec(ipd_m=0.064, cam_height_m=1.6)
    gt = render_synthetic_ods_gt(height=512, width=1024, spec=spec, device=device)
    _, phi = erp_angles(512, 1024, device=device)
    cfg = ComfortConfig(
        ipd_m=spec.ipd_m,
        pole_fade_start_deg=spec.pole_fade_start_deg,
        pole_fade_end_deg=spec.pole_fade_end_deg,
        far_infinity_m=1e5,
    )
    delta_raw = comfort_angular_shift(gt.radial_distance_m, phi, config=cfg, apply_soft_knee=False)
    rendered_black = render_ods_1d(gt.rgb_center, gt.radial_distance_m, delta_raw, fill_mode="black")
    rendered_bg = render_ods_1d(gt.rgb_center, gt.radial_distance_m, delta_raw, fill_mode="background")
    return {
        "spec": spec,
        "gt": gt,
        "phi": phi,
        "delta_raw": delta_raw,
        "rendered_black": rendered_black,
        "rendered_bg": rendered_bg,
        "width": 1024,
        "height": 512,
    }


def test_eye_sign_and_infinity_zero_disparity(synthetic_gt) -> None:
    """Verify Left shifts RIGHT (+x), Right shifts LEFT (-x), and sky at inf shifts 0."""
    gt = synthetic_gt["gt"]
    rendered = synthetic_gt["rendered_black"]
    w = synthetic_gt["width"]

    # Object id 10 is front_1p5m sphere at theta = 0°
    c_x = _circular_mean_x(gt.object_id_center == 10)
    l_gt_x = _circular_mean_x(gt.object_id_left == 10)
    r_gt_x = _circular_mean_x(gt.object_id_right == 10)

    dx_l_gt = _circular_delta_x(l_gt_x, c_x, w)
    dx_r_gt = _circular_delta_x(r_gt_x, c_x, w)

    # Exact raytraced ODS sign: Left eye shifts RIGHT (+), Right eye shifts LEFT (-)
    assert dx_l_gt > 2.5, f"Expected Left GT shift > 0 (rightward), got {dx_l_gt:.3f} px"
    assert dx_r_gt < -2.5, f"Expected Right GT shift < 0 (leftward), got {dx_r_gt:.3f} px"
    assert abs(dx_l_gt + dx_r_gt) < 0.25, "Left and Right shifts should be symmetric"

    # Measure shift produced by our 1D ODS warp renderer on the front sphere itself
    # Warp the sphere indicator mask with the exact same 1D renderer to get exact rendered centroid
    sphere_indicator = (gt.object_id_center == 10).float().unsqueeze(0).expand(3, -1, -1)
    ren_ind = render_ods_1d(sphere_indicator, gt.radial_distance_m, synthetic_gt["delta_raw"], fill_mode="black")
    l_ren_x = _circular_mean_x(ren_ind.left_rgb[0] > 0.5)
    r_ren_x = _circular_mean_x(ren_ind.right_rgb[0] > 0.5)
    dx_l_ren = _circular_delta_x(l_ren_x, c_x, w)
    dx_r_ren = _circular_delta_x(r_ren_x, c_x, w)
    assert dx_l_ren > 2.5, f"Expected rendered Left shift > 2.5 px, got {dx_l_ren:.3f}"
    assert dx_r_ren < -2.5, f"Expected rendered Right shift < -2.5 px, got {dx_r_ren:.3f}"
    assert abs(dx_l_ren + dx_r_ren) < 0.25, "Rendered Left and Right shifts must be symmetric"

    # Also verify RGB texture correlation on tight front-sphere crop (excluding background floor)
    h = synthetic_gt["height"]
    y0, y1 = h // 2 - 18, h // 2 + 18
    x0, x1 = w // 2 - 22, w // 2 + 22
    dx_l_rgb = _best_row_shift_xcorr(
        gt.rgb_center[:, y0:y1, x0:x1], rendered.left_rgb[:, y0:y1, x0:x1], max_lag=12
    )
    dx_r_rgb = _best_row_shift_xcorr(
        gt.rgb_center[:, y0:y1, x0:x1], rendered.right_rgb[:, y0:y1, x0:x1], max_lag=12
    )
    assert dx_l_rgb >= 3.0 and abs(dx_l_rgb - dx_l_ren) <= 1.0
    assert dx_r_rgb <= -3.0 and abs(dx_r_rgb - dx_r_ren) <= 1.0

    # Unoccluded sky pixels (object_id == 0 in center, left, right, and not disoccluded): strictly ZERO disparity
    sky_band = (
        (gt.object_id_center == 0)
        & (gt.object_id_left == 0)
        & (gt.object_id_right == 0)
        & (~rendered.left_disocclusion)
        & (~rendered.right_disocclusion)
    )
    sky_band[:60, :] = False  # exclude polar cap
    sky_band[220:, :] = False  # keep mid-upper sky
    assert int(sky_band.sum().item()) > 10000
    sky_diff_gt = (gt.rgb_left_gt[:, sky_band] - gt.rgb_right_gt[:, sky_band]).abs().max().item()
    sky_diff_ren = (rendered.left_rgb[:, sky_band] - rendered.right_rgb[:, sky_band]).abs().max().item()
    assert sky_diff_gt < 1e-5, f"Sky GT should have zero disparity, got max diff {sky_diff_gt}"
    assert sky_diff_ren < 1e-5, f"Sky render should have zero disparity, got max diff {sky_diff_ren}"


def test_scale_disparity_magnitude_matches_ods_formula(synthetic_gt) -> None:
    """Verify stereo shift magnitudes across 1.0m, 1.5m, 2.5m, 4.5m match exact ODS arcsin(r/rho)."""
    spec = synthetic_gt["spec"]
    gt = synthetic_gt["gt"]
    w = synthetic_gt["width"]

    # Map sphere object IDs (10..13) -> center distances
    # (10: front 1.5m, 11: near_right 1.0m, 12: mid_left 2.5m, 13: far_right 4.5m)
    measured_lr_disparities: dict[str, float] = {}
    for idx in range(4):
        sp = spec.spheres[idx]
        oid = 10 + idx

        # 1. Exact raytraced GT sphere silhouette centroid shifts by the sphere CENTER distance D_center
        cx, cy, cz = sp.center
        rho_center = math.hypot(cx, cz)
        expected_gt_lr_px = 2.0 * math.asin((0.5 * spec.ipd_m) / rho_center) * (w / (2.0 * math.pi))

        l_x = _circular_mean_x(gt.object_id_left == oid)
        r_x = _circular_mean_x(gt.object_id_right == oid)
        actual_lr_px = _circular_delta_x(l_x, r_x, w)
        measured_lr_disparities[sp.name] = actual_lr_px

        assert abs(actual_lr_px - expected_gt_lr_px) < 0.30, (
            f"GT silhouette scale mismatch on {sp.name}: measured L-R={actual_lr_px:.2f}px "
            f"vs exact sphere-center ODS {expected_gt_lr_px:.2f}px"
        )

        # 2. Verify 1D ODS renderer shifts a smooth textured patch at constant d=rho_center to sub-pixel precision (< 0.10 px)
        dev = gt.rgb_center.device
        theta, phi = erp_angles(synthetic_gt["height"], w, device=dev)
        theta_c = math.atan2(cx, cz)
        dtheta = torch.remainder(theta - theta_c + math.pi, 2.0 * math.pi) - math.pi
        row_eq = synthetic_gt["height"] // 2
        bump = torch.exp(-0.5 * (dtheta / 0.08) ** 2)[None, :].expand(synthetic_gt["height"], w)
        const_d = torch.full((synthetic_gt["height"], w), rho_center, device=dev)
        delta_const = comfort_angular_shift(
            const_d,
            phi,
            config=ComfortConfig(ipd_m=spec.ipd_m, far_infinity_m=1e5),
            apply_soft_knee=False,
        )
        ren_bump = render_ods_1d(bump.unsqueeze(0).expand(3, -1, -1), const_d, delta_const, fill_mode="black")
        # Intensity-weighted circular centroid along the equator row (phi = 0)
        ang = torch.arange(w, device=dev, dtype=torch.float64) * (2.0 * math.pi / float(w))
        wl = ren_bump.left_rgb[0, row_eq].to(torch.float64)
        wr = ren_bump.right_rgb[0, row_eq].to(torch.float64)
        xl = (math.atan2((wl * torch.sin(ang)).sum().item(), (wl * torch.cos(ang)).sum().item()) % (2.0 * math.pi)) * (w / (2.0 * math.pi))
        xr = (math.atan2((wr * torch.sin(ang)).sum().item(), (wr * torch.cos(ang)).sum().item()) % (2.0 * math.pi)) * (w / (2.0 * math.pi))
        ren_lr_px = _circular_delta_x(xl, xr, w)
        assert abs(ren_lr_px - expected_gt_lr_px) < 0.10, (
            f"Rendered 1D ODS sub-pixel scale mismatch on {sp.name}: rendered L-R={ren_lr_px:.3f}px "
            f"vs exact ODS {expected_gt_lr_px:.3f}px"
        )

    # Strictly monotonic decrease in disparity with distance
    assert (
        measured_lr_disparities["near_right_1p0m"]
        > measured_lr_disparities["front_1p5m"]
        > measured_lr_disparities["mid_left_2p5m"]
        > measured_lr_disparities["far_right_4p5m"]
        > 0.0
    )


def test_1d_renderer_matches_exact_raytraced_gt(synthetic_gt) -> None:
    """Verify crack-free 1D ODS warp matches exact raytraced Left/Right GT on visible pixels."""
    gt = synthetic_gt["gt"]
    rendered = synthetic_gt["rendered_black"]

    # Evaluate on valid (non-disoccluded) pixels away from 2-px silhouette boundaries
    # (where finite pixel discretization of hard analytic edges differs slightly)
    for eye_name, ren_rgb, gt_rgb, disocc in (
        ("left", rendered.left_rgb, gt.rgb_left_gt, rendered.left_disocclusion),
        ("right", rendered.right_rgb, gt.rgb_right_gt, rendered.right_disocclusion),
    ):
        valid = ~disocc
        # Exclude 1-px gradient edges of GT so we test true photometric/geometric alignment
        gt_grad = (
            (gt_rgb[:, :, 1:] - gt_rgb[:, :, :-1]).abs().mean(dim=0)
        )
        smooth_mask = torch.ones_like(valid)
        smooth_mask[:, 1:] &= gt_grad < 0.15
        smooth_mask[:, :-1] &= gt_grad < 0.15
        eval_mask = valid & smooth_mask

        mae = (ren_rgb[:, eval_mask] - gt_rgb[:, eval_mask]).abs().mean().item()
        mse = ((ren_rgb[:, eval_mask] - gt_rgb[:, eval_mask]) ** 2).mean().item()
        psnr = -10.0 * math.log10(max(mse, 1e-12))

        assert mae < 0.015, f"{eye_name} eye MAE too high vs raytraced GT: {mae:.4f}"
        assert psnr > 26.0, f"{eye_name} eye PSNR too low vs raytraced GT: {psnr:.2f} dB"


def test_wrap_seam_thin_pole_continuity(synthetic_gt) -> None:
    """Verify thin vertical pole straddling theta = +-180° wraps cleanly across x=0 <-> x=W-1."""
    gt = synthetic_gt["gt"]
    rendered_bg = synthetic_gt["rendered_bg"]
    w = synthetic_gt["width"]
    h = synthetic_gt["height"]

    # Object id 100 is wrap_seam_pole centered at x=0 / W-1 (theta = +-180°, d ~= 1.43m)
    mask_c = gt.object_id_center == 100
    # Confirm pole genuinely touches BOTH x=0 and x=W-1 in center ERP
    assert bool(mask_c[:, 0].any()) and bool(mask_c[:, w - 1].any())

    c_x = _circular_mean_x(mask_c)
    l_gt_x = _circular_mean_x(gt.object_id_left == 100)
    r_gt_x = _circular_mean_x(gt.object_id_right == 100)

    dx_l_gt = _circular_delta_x(l_gt_x, c_x, w)
    dx_r_gt = _circular_delta_x(r_gt_x, c_x, w)
    assert dx_l_gt > 2.5 and dx_r_gt < -2.5

    # Roll image by W//2 so the +-180° wrap seam sits in the middle for correlation check
    y0, y1 = h // 2 - 48, h // 2 + 48
    c_rolled = torch.roll(gt.rgb_center, shifts=w // 2, dims=2)[:, y0:y1, w // 2 - 64 : w // 2 + 64]
    l_rolled = torch.roll(rendered_bg.left_rgb, shifts=w // 2, dims=2)[:, y0:y1, w // 2 - 64 : w // 2 + 64]
    r_rolled = torch.roll(rendered_bg.right_rgb, shifts=w // 2, dims=2)[:, y0:y1, w // 2 - 64 : w // 2 + 64]

    dx_l_ren = _best_row_shift_xcorr(c_rolled, l_rolled, max_lag=20)
    dx_r_ren = _best_row_shift_xcorr(c_rolled, r_rolled, max_lag=20)
    assert abs(dx_l_ren - dx_l_gt) <= 1.0, f"Wrap-seam Left shift mismatch: {dx_l_ren} vs {dx_l_gt:.2f}"
    assert abs(dx_r_ren - dx_r_gt) <= 1.0, f"Wrap-seam Right shift mismatch: {dx_r_ren} vs {dx_r_gt:.2f}"

    # Verify zero black seam or discontinuity at column 0 vs W-1 on rendered output
    seam_col_diff_l = (rendered_bg.left_rgb[:, y0:y1, 0] - rendered_bg.left_rgb[:, y0:y1, w - 1]).abs().mean().item()
    seam_col_diff_gt = (gt.rgb_left_gt[:, y0:y1, 0] - gt.rgb_left_gt[:, y0:y1, w - 1]).abs().mean().item()
    assert seam_col_diff_l < seam_col_diff_gt + 0.08


def test_pole_fade_zero_disparity_in_polar_caps(synthetic_gt) -> None:
    """Verify |phi| >= 80° has strictly zero disparity in both raytraced GT and 1D warp renderer."""
    gt = synthetic_gt["gt"]
    phi = synthetic_gt["phi"]
    rendered = synthetic_gt["rendered_bg"]

    polar_rows = phi.abs() >= math.radians(80.0)
    assert bool(polar_rows.any())

    # Confirm zenith_pole_sphere (id 14) sits inside the polar cap
    assert bool((gt.object_id_center[polar_rows] == 14).any())

    # Exact zero disparity in polar caps for BOTH GT and rendered output
    gt_polar_diff = (gt.rgb_left_gt[:, polar_rows, :] - gt.rgb_right_gt[:, polar_rows, :]).abs().max().item()
    ren_polar_diff = (rendered.left_rgb[:, polar_rows, :] - rendered.right_rgb[:, polar_rows, :]).abs().max().item()
    assert gt_polar_diff < 1e-6, f"GT polar cap should be strictly mono, got diff {gt_polar_diff}"
    assert ren_polar_diff < 1e-6, f"Rendered polar cap should be strictly mono, got diff {ren_polar_diff}"

    # Verify shift is active at 55° on the floor and smoothly attenuated at 70° -> 0 at 80°
    row_55 = int(torch.argmin((phi - math.radians(-55.0)).abs()).item())
    row_70 = int(torch.argmin((phi - math.radians(-70.0)).abs()).item())
    row_82 = int(torch.argmin((phi - math.radians(-82.0)).abs()).item())
    s55 = rendered.shift_px[row_55].mean().item()
    s70 = rendered.shift_px[row_70].mean().item()
    s82 = rendered.shift_px[row_82].mean().item()
    assert s55 > s70 > 0.0
    assert s82 == 0.0


def test_calibration_panoramas_exist_and_eye_order_correct() -> None:
    """Verify generated Quest 3 calibration panoramas exist, are 8K TB baseline, and have right sign."""
    cal_dir = Path("/home/alexc/Workspace/vr360/output/calibration")
    expected_files = [
        cal_dir / "quest3_calibration_360_TB.jpg",
        cal_dir / "quest3_calibration_TB_360.jpg",
        cal_dir / "quest3_calibration_3dv.jpg",
    ]
    for p in expected_files:
        assert p.exists(), f"Missing calibration panorama: {p}"

    # Decode primary calibration variant at 1/4 scale (2048x2048) via TurboJPEG to verify layout & sign
    tj = get_turbojpeg()
    raw = expected_files[0].read_bytes()
    w, h, _, _ = tj.decode_header(raw)
    assert (w, h) == (8192, 8192), f"Expected 8192x8192 TB calibration image, got {w}x{h}"

    img = tj.decode(raw, scaling_factor=(1, 4))  # 2048 x 2048 BGR
    top_left_eye = img[:1024]  # TOP = LEFT eye
    bot_right_eye = img[1024:]  # BOTTOM = RIGHT eye

    # Monocular eye badges at phi=+21° should differ strongly between top and bottom halves
    y_badge = int(round((0.5 - 21.0 / 180.0) * 1024))
    badge_diff = np.abs(
        top_left_eye[y_badge - 30 : y_badge + 30].astype(np.float32)
        - bot_right_eye[y_badge - 30 : y_badge + 30].astype(np.float32)
    ).mean()
    assert badge_diff > 2.0, "Top (Left) and Bottom (Right) monocular eye badges should differ"

    # Depth ladder 1.0 m card at theta=-15°, horizon: Left eye MUST be shifted RIGHT relative to Right eye!
    # At 2048 width, 1.0 m per-eye shift is ~10.4 px -> L-R shift ~= +21 px (Left shifted right of Right).
    y_h = 512
    x_1m = int(round(((-15.0 + 180.0) / 360.0) * 2048))
    band_l = torch.from_numpy(top_left_eye[y_h - 45 : y_h + 45, x_1m - 75 : x_1m + 75].copy()).permute(2, 0, 1)
    band_r = torch.from_numpy(bot_right_eye[y_h - 45 : y_h + 45, x_1m - 75 : x_1m + 75].copy()).permute(2, 0, 1)
    # _best_row_shift_xcorr(a, b) returns s where b(x) ~= a(x - s), i.e., a shifted right by +s matches b.
    # Here top_left_eye is shifted RIGHT relative to bot_right_eye, so rolling bot_right_eye RIGHT by +21 matches top_left_eye!
    lr_shift = _best_row_shift_xcorr(band_r, band_l, max_lag=35)
    assert 17.0 <= lr_shift <= 25.0, f"Calibration 1.0m card L-R shift wrong: {lr_shift} px (expected ~+21 px)"
