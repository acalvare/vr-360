"""Metric scale calibration, sky -> infinity, nadir -> ground plane, and wrap-seam cleanup (M1).

Implements PLAN.md §2:
1. Ground-plane camera-height fit in elevation [-75°, -45°] (excluding nadir selfie-stick cap)
2. Robust metric model votes (e.g., MoGe-2 median log-scale alignment) combined via log-space median
3. Sky/distant clamping cleanly to +inf (zero stereo disparity, zero cloud noise)
4. Nadir cap smoothly forced onto fitted ground plane (no selfie-stick near-clamping)
5. Circular wrap-seam consistency across theta = +-180°
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from vr360.config import ScaleConfig
from vr360.geometry.spherical import erp_angles
from vr360.stereo.comfort import smoothstep


@dataclass
class CalibratedDepth:
    """Metric-calibrated spherical radial distance with sky/nadir cleanup."""

    radial_m: torch.Tensor  # [H, W] float32 in meters (+inf for sky)
    sky_mask: torch.Tensor  # [H, W] bool (True = sky / infinity)
    scale_factor: float
    fitted_cam_height_m: float
    telemetry: dict[str, Any]


def estimate_ground_plane_scale(
    raw_distance: torch.Tensor,
    phi: torch.Tensor,
    *,
    cam_height_m: float = 1.60,
    floor_min_deg: float = -75.0,
    floor_max_deg: float = -45.0,
) -> tuple[float, float, dict[str, Any]]:
    """Estimate multiplicative metric scale s such that s * raw_distance matches flat floor at -cam_height_m.

    For a flat horizontal ground plane at y = -h_cam, radial distance at elevation phi < 0 is:
        d_ground(phi) = h_cam / (-sin(phi))
    so y_raw = raw_distance * (-sin(phi)) is constant (= h_cam / s) across ground pixels.
    Objects sitting above the ground (tables, knees, boat seats) yield smaller y_raw; we use
    an upper-median / IRLS planar mode to lock onto the true floor and report inlier confidence.
    """
    d = raw_distance.to(torch.float32)
    phi_1d = phi[:, 0] if phi.ndim == 2 else phi
    phi_1d = phi_1d.to(device=d.device, dtype=torch.float32)

    floor_rows = (phi_1d >= math.radians(floor_min_deg)) & (phi_1d <= math.radians(floor_max_deg))
    if not bool(floor_rows.any()):
        return 1.0, 0.0, {"floor_valid": False}

    d_band = d[floor_rows]
    neg_sin = (-torch.sin(phi_1d[floor_rows]))[:, None]
    y_raw = d_band * neg_sin  # Implied unscaled camera height per pixel

    valid = torch.isfinite(y_raw) & (y_raw > 1e-4) & (y_raw < 1e4)
    if int(valid.sum().item()) < 64:
        return 1.0, 0.0, {"floor_valid": False}

    vals = y_raw[valid]
    # Subsample cleanly if large (e.g., > 200k elements)
    if vals.numel() > 200_000:
        step = max(1, vals.numel() // 200_000)
        vals = vals[::step]

    log_y = torch.log(vals)
    # Initial guess at 60th percentile prefers ground over raised tables/knees/seats
    center = float(torch.quantile(log_y, 0.60).item())
    # 5 iterations of Huber-weighted IRLS around the dominant floor plane
    for _ in range(5):
        resid = log_y - center
        mad = float(torch.median(torch.abs(resid)).item())
        sigma = max(0.06, 1.4826 * mad)
        # Asymmetric slight preference away from much closer raised foreground occluders
        weights = 1.0 / (1.0 + (resid / sigma) ** 2)
        center = float((weights * log_y).sum().item() / max(float(weights.sum().item()), 1e-8))

    inliers = torch.abs(log_y - center) < 0.22  # within ~+-25% of fitted flat plane
    inlier_frac = float(inliers.float().mean().item())
    inlier_mad = float(torch.median(torch.abs(log_y[inliers] - center)).item()) if bool(inliers.any()) else 1.0

    y_fitted_raw = math.exp(center)
    scale_floor = cam_height_m / max(y_fitted_raw, 1e-6)
    # Confidence is high when a large fraction of the floor band forms a tight planar mode
    confidence = max(0.0, min(1.0, inlier_frac * math.exp(-3.0 * inlier_mad)))

    return scale_floor, confidence, {
        "floor_valid": True,
        "scale_floor": round(scale_floor, 4),
        "inlier_frac": round(inlier_frac, 4),
        "inlier_mad_log": round(inlier_mad, 4),
        "confidence": round(confidence, 4),
    }


def compute_metric_model_vote(
    raw_distance: torch.Tensor,
    metric_ref_m: torch.Tensor,
    phi: torch.Tensor,
    *,
    ref_valid_mask: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Compute multiplicative scale aligning raw_distance to a metric reference model (e.g. MoGe-2)."""
    d_raw = raw_distance.to(torch.float32)
    d_ref = metric_ref_m.to(device=d_raw.device, dtype=torch.float32)
    if d_ref.shape != d_raw.shape:
        d_ref = torch.nn.functional.interpolate(
            d_ref.unsqueeze(0).unsqueeze(0),
            size=d_raw.shape,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        if ref_valid_mask is not None:
            ref_valid_mask = (
                torch.nn.functional.interpolate(
                    ref_valid_mask.float().unsqueeze(0).unsqueeze(0),
                    size=d_raw.shape,
                    mode="nearest",
                ).squeeze(0).squeeze(0)
                > 0.5
            )

    phi_1d = phi[:, 0] if phi.ndim == 2 else phi
    eq_rows = torch.abs(phi_1d.to(d_raw.device)) <= math.radians(60.0)
    valid = (
        eq_rows[:, None]
        & torch.isfinite(d_raw)
        & torch.isfinite(d_ref)
        & (d_raw > 1e-4)
        & (d_ref > 0.35)
        & (d_ref < 35.0)
    )
    if ref_valid_mask is not None:
        valid = valid & ref_valid_mask.to(d_raw.device)

    if int(valid.sum().item()) < 256:
        return 1.0, 0.0

    ratios = torch.log(d_ref[valid]) - torch.log(d_raw[valid])
    med = float(torch.median(ratios).item())
    mad = float(torch.median(torch.abs(ratios - med)).item())
    conf = max(0.0, min(1.0, math.exp(-1.5 * mad)))
    return math.exp(med), conf


def combine_metric_scales(
    *,
    floor_scale: float,
    floor_conf: float,
    model_votes: list[tuple[str, float, float]] | None = None,
    is_already_metric: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Combine ground-plane scale vote with metric model votes robustly in log-space."""
    votes: list[tuple[str, float, float]] = []
    if is_already_metric:
        # Native metric model (e.g. MoGe-2) carries strong prior weight = 1.0 at scale = 1.0
        votes.append(("native_metric", 1.0, 1.0))
        # Allow a gentle bounded cross-check from floor plane only if high-confidence
        if floor_conf >= 0.45 and 0.65 <= floor_scale <= 1.55:
            votes.append(("ground_plane", floor_scale, 0.35 * floor_conf))
    else:
        if floor_conf > 0.15 and math.isfinite(floor_scale) and floor_scale > 0:
            votes.append(("ground_plane", floor_scale, max(0.25, floor_conf)))
        if model_votes:
            for name, sc, cf in model_votes:
                if cf > 0.1 and math.isfinite(sc) and sc > 0:
                    votes.append((name, sc, cf))

    if not votes:
        return 1.0, {"votes": [], "final_scale": 1.0}

    # Weighted median in log-space (robust to outliers)
    log_items = sorted((math.log(sc), max(w, 1e-4), name, sc) for name, sc, w in votes)
    total_w = sum(item[1] for item in log_items)
    cum = 0.0
    chosen_log = log_items[0][0]
    for idx, (lg, w, _, _) in enumerate(log_items):
        cum += w
        if cum >= 0.5 * total_w:
            # Interpolate smoothly when exactly two equal-weight votes exist
            if abs(cum - 0.5 * total_w) < 1e-6 and idx + 1 < len(log_items):
                chosen_log = 0.5 * (lg + log_items[idx + 1][0])
            else:
                chosen_log = lg
            break

    final_scale = math.exp(chosen_log)
    return final_scale, {
        "votes": [{"source": n, "scale": round(sc, 4), "weight": round(w, 3)} for n, sc, w in votes],
        "final_scale": round(final_scale, 4),
    }


def enforce_circular_seam_continuity(
    radial_m: torch.Tensor,
    *,
    blend_width_px: int = 16,
    max_seam_log_gap: float = 0.30,
) -> torch.Tensor:
    """Remove subtle residual depth mismatch across +-180° without destroying real occlusion cliffs.

    Strictly skips rows where either side is sky (+inf) OR where |log(d[:,0]) - log(d[:,-1])|
    exceeds `max_seam_log_gap` (indicating a genuine foreground/background silhouette landing
    right on the wrap seam).
    """
    _, w = radial_m.shape
    bw = min(blend_width_px, w // 16)
    if bw < 2:
        return radial_m

    d = radial_m.to(torch.float32)
    is_inf = torch.isinf(d)
    d_fin = torch.where(is_inf, torch.full_like(d, 100.0), d.clamp_min(1e-3))
    log_d = torch.log(d_fin)

    edge_diff = log_d[:, 0] - log_d[:, -1]  # [H]
    smooth_row = (~is_inf[:, 0]) & (~is_inf[:, -1]) & (torch.abs(edge_diff) < max_seam_log_gap)
    if not bool(smooth_row.any()):
        return radial_m

    eff_diff = torch.where(smooth_row, edge_diff, torch.zeros_like(edge_diff))
    ramp = torch.linspace(1.0, 0.0, bw, device=d.device, dtype=torch.float32)[None, :]  # [1, bw]
    smooth_ramp = 0.5 * (1.0 - torch.cos(math.pi * ramp))  # C1 cosine ramp: 1 at seam, 0 at bw

    log_d = log_d.clone()
    log_d[:, :bw] -= 0.5 * eff_diff[:, None] * smooth_ramp
    log_d[:, -bw:] += 0.5 * eff_diff[:, None] * torch.flip(smooth_ramp, dims=[1])

    out = torch.exp(log_d)
    return torch.where(is_inf, torch.full_like(out, float("inf")), out)


def calibrate_metric_depth(
    raw_distance: torch.Tensor,
    *,
    is_already_metric: bool = False,
    model_sky_mask: torch.Tensor | None = None,
    metric_ref_m: torch.Tensor | None = None,
    metric_ref_valid: torch.Tensor | None = None,
    config: ScaleConfig | None = None,
) -> CalibratedDepth:
    """Full M1 metric scale calibration, sky -> +inf, nadir -> ground plane, and seam cleanup."""
    cfg = config or ScaleConfig()
    h, w = raw_distance.shape
    device = raw_distance.device
    _, phi = erp_angles(h, w, device=device, dtype=torch.float32)

    d_raw = raw_distance.to(torch.float32)

    # 1. Ground-plane camera-height scale fit (-75° .. -45°, excluding nadir cap)
    floor_scale, floor_conf, floor_diag = estimate_ground_plane_scale(
        d_raw,
        phi,
        cam_height_m=cfg.cam_height_m,
        floor_min_deg=cfg.floor_elev_min_deg,
        floor_max_deg=cfg.floor_elev_max_deg,
    )

    # 2. Optional metric model vote (e.g., MoGe-2 vote when calibrating DA²)
    model_votes: list[tuple[str, float, float]] = []
    if metric_ref_m is not None and not is_already_metric:
        ref_scale, ref_conf = compute_metric_model_vote(
            d_raw, metric_ref_m, phi, ref_valid_mask=metric_ref_valid
        )
        if ref_conf > 0.1:
            # Give MoGe-2 strong vote weight alongside floor fit
            model_votes.append(("moge2_metric", ref_scale, 1.2 * ref_conf))

    # 3. Combine scale votes robustly in log-space
    scale_factor, vote_diag = combine_metric_scales(
        floor_scale=floor_scale,
        floor_conf=floor_conf,
        model_votes=model_votes,
        is_already_metric=is_already_metric,
    )

    # Sanity guard for extreme degenerate scale-invariant predictions (e.g. sky-only or ocean-only)
    if not is_already_metric and not model_votes and floor_conf < 0.18:
        band = (phi >= math.radians(-50.0)) & (phi <= math.radians(10.0))
        med_raw = float(torch.median(d_raw[band][torch.isfinite(d_raw[band])]).item())
        scale_factor = cfg.fallback_median_distance_m / max(med_raw, 1e-4)
        vote_diag["fallback_used"] = True

    radial_m = (d_raw * scale_factor).clamp_min(cfg.min_distance_m)

    # 4. Sky -> optical infinity (+inf -> strict Delta = 0)
    sky_mask = torch.isinf(d_raw) | (radial_m >= cfg.sky_distance_m)
    if model_sky_mask is not None:
        sm = model_sky_mask.to(device=device)
        if sm.shape != (h, w):
            sm = (
                torch.nn.functional.interpolate(
                    sm.float().unsqueeze(0).unsqueeze(0),
                    size=(h, w),
                    mode="nearest",
                ).squeeze(0).squeeze(0)
                > 0.5
            )
        sky_mask = sky_mask | sm

    # 5. Nadir cap cleanup: force nadir selfie-stick/logo patch smoothly onto the LOCAL floor height
    # Measure local nadir height directly from the -68°..-78° ring around nadir so boat/overlook
    # decks never inherit a bogus 3.5 m pit from a rejected far-water floor_scale!
    fitted_h = cfg.cam_height_m
    nadir_ring = (phi >= math.radians(-78.0)) & (phi <= math.radians(-68.0))
    if bool(nadir_ring.any()):
        ring_d = radial_m[nadir_ring]
        ring_y = ring_d * (-torch.sin(phi[nadir_ring]))[:, None]
        ring_ok = torch.isfinite(ring_y) & (~sky_mask[nadir_ring]) & (ring_y > 0.25) & (ring_y < 6.0)
        if int(ring_ok.sum().item()) >= 64:
            fitted_h = max(0.45, min(2.5, float(torch.median(ring_y[ring_ok]).item())))
        elif floor_diag.get("floor_valid") and floor_conf >= 0.45 and 0.65 <= floor_scale <= 1.55:
            fitted_h = max(0.45, min(2.5, cfg.cam_height_m * (scale_factor / max(floor_scale, 1e-6))))

    neg_sin_phi = (-torch.sin(phi)).clamp_min(0.15)
    d_ground_nadir = (fitted_h / neg_sin_phi)[:, None].expand(h, w)
    # Blend weight = 0 above nadir_blend_start_deg (-75°), 1 below nadir_blend_end_deg (-80°)
    nadir_w = smoothstep(
        math.radians(-cfg.nadir_blend_start_deg),
        math.radians(-cfg.nadir_blend_end_deg),
        -phi,
    )[:, None]
    radial_clean = torch.where(
        sky_mask,
        torch.full_like(radial_m, float("inf")),
        radial_m,
    )
    # Only apply nadir blend on finite pixels in the lower hemisphere
    finite_nadir = torch.where(
        torch.isfinite(radial_clean),
        radial_clean,
        d_ground_nadir,
    )
    radial_clean = torch.where(
        nadir_w > 0.0,
        finite_nadir * (1.0 - nadir_w) + d_ground_nadir * nadir_w,
        radial_clean,
    )
    # Never mark nadir floor as sky
    sky_mask = sky_mask & (phi[:, None] > math.radians(-65.0))
    radial_clean = torch.where(sky_mask, torch.full_like(radial_clean, float("inf")), radial_clean)

    # 6. Enforce circular seam continuity ONLY for non-metric/non-circular models (MoGe-2 is already
    #    natively circular via wrap_x Poisson + yaw=-180° view, and gated against real cliffs!).
    if not is_already_metric:
        radial_clean = enforce_circular_seam_continuity(radial_clean, blend_width_px=max(8, w // 128))

    finite_vals = radial_clean[torch.isfinite(radial_clean)]
    if finite_vals.numel() > 0:
        sub = finite_vals[:: max(1, finite_vals.numel() // 100_000)]
        p02, p50, p98 = [round(float(x), 3) for x in torch.quantile(sub, torch.tensor([0.02, 0.50, 0.98], device=device))]
    else:
        p02, p50, p98 = 0.0, 0.0, 0.0

    return CalibratedDepth(
        radial_m=radial_clean,
        sky_mask=sky_mask,
        scale_factor=scale_factor,
        fitted_cam_height_m=fitted_h,
        telemetry={
            "scale_factor": round(scale_factor, 4),
            "fitted_cam_height_m": round(fitted_h, 3),
            "sky_pct": round(100.0 * float(sky_mask.float().mean().item()), 2),
            "finite_p02_p50_p98_m": [p02, p50, p98],
            "floor_fit": floor_diag,
            "scale_votes": vote_diag,
        },
    )
