"""Validated ODS stereo comfort mapping (PLAN.md §1 + Quest 3 M0 calibration).

Implements:
- Smooth pole merge: w(phi) = 1 - smoothstep(phi_0, phi_1, |phi|), default 50° -> 75°
- Safe eye-circle radius with near-axis guard: r_eff = min((IPD/2) * w(phi), 0.8 * rho)
- Exact ODS angular shift: Delta = arcsin(r_eff / rho)
- Automatic per-photo Delta_max derived from 1st-2nd percentile near distance (excluding nadir/sky),
  strictly capped at the Quest 3 VAC comfort ceiling (~0.965 m equivalent, 1.90 deg/eye),
  with zero hyperstereo boost in auto mode.
- C1-continuous comfort soft knee + smooth far-horizon taper pinned strictly to Delta = 0 at infinity:
    Delta_eff = Delta                                                if Delta <= Delta_k
    Delta_eff = Delta_k + (Delta_max - Delta_k) * tanh((Delta - Delta_k) / (Delta_max - Delta_k))
- Stereo azimuth convention (theta increasing to the right):
    theta_L = theta + Delta_eff
    theta_R = theta - Delta_eff
"""

from __future__ import annotations

import math
from typing import Any

import torch

from vr360.config import ComfortConfig


def smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    """Standard C1 Hermite smoothstep from 0 at edge0 to 1 at edge1."""
    if edge1 <= edge0:
        raise ValueError(f"smoothstep requires edge1 > edge0, got {edge0} >= {edge1}")
    t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def pole_merge_weight(
    phi: torch.Tensor,
    *,
    start_deg: float = 50.0,
    end_deg: float = 75.0,
) -> torch.Tensor:
    """Return pole-merge weight w(phi) in [0, 1]: 1 near equator, 0 beyond end_deg."""
    abs_phi = torch.abs(phi)
    return 1.0 - smoothstep(math.radians(start_deg), math.radians(end_deg), abs_phi)


def compute_auto_delta_max_rad(
    radial_distance: torch.Tensor,
    phi: torch.Tensor,
    config: ComfortConfig | None = None,
) -> tuple[float, dict[str, Any]]:
    """Derive automatic per-photo Delta_max from the spherical-area cos(phi)-weighted 98.5th
    percentile of raw guarded angular shift across |phi| < pole_fade_end_deg (including sky=0).

    Strictly caps at `config.max_shift_deg` (Quest 3 VAC ceiling, ~0.965 m equivalent)
    and never applies hyperstereo boost.
    """
    cfg = config or ComfortConfig()
    d = radial_distance.to(torch.float32)
    phi_1d = phi[:, 0] if phi.ndim == 2 else phi
    phi_1d = phi_1d.to(device=d.device, dtype=torch.float32)

    phi_lim = cfg.auto_phi_limit_deg if cfg.auto_phi_limit_deg is not None else cfg.pole_fade_end_deg
    valid_rows = torch.abs(phi_1d) < math.radians(phi_lim)
    d_band = d[valid_rows]
    phi_band = phi_1d[valid_rows]

    # Subsample deterministically for fast weighted percentile on 8K/12K grids
    d_sub = d_band[::4, ::4]
    phi_sub = phi_band[::4]

    delta_k_rad = math.radians(cfg.knee_start_deg)
    delta_ceil_rad = math.radians(cfg.max_shift_deg)

    if d_sub.numel() < 64:
        return delta_ceil_rad, {
            "near_percentile_m": float("inf"),
            "raw_near_deg": 0.0,
            "auto_delta_max_deg": cfg.max_shift_deg,
            "knee_start_deg": cfg.knee_start_deg,
        }

    # Compute raw guarded angular shift delta(d, phi) across ALL pixels in |phi| < 75° (sky -> 0.0)
    raw_delta = comfort_angular_shift(
        d_sub,
        phi_sub,
        config=cfg,
        apply_soft_knee=False,
        auto_delta_max=False,
        apply_far_taper=True,
    )
    # Spherical-area solid-angle weight proportional to cos(phi)
    w_sphere = torch.cos(phi_sub).clamp_min(1e-4)[:, None].expand_as(raw_delta).reshape(-1)
    vals = raw_delta.reshape(-1)

    q_hi = 1.0 - max(0.005, min(0.05, cfg.auto_near_percentile / 100.0))
    order = torch.argsort(vals)
    v_sorted = vals[order]
    w_sorted = w_sphere[order]
    cdf = torch.cumsum(w_sorted, dim=0)
    total_w = float(cdf[-1].item())
    idx = int(torch.searchsorted(cdf, q_hi * total_w).clamp(0, v_sorted.numel() - 1).item())
    raw_near_rad = float(v_sorted[idx].item())
    d_near = (0.5 * cfg.ipd_m) / max(math.sin(raw_near_rad), 1e-6) if raw_near_rad > 1e-6 else float("inf")

    min_span_rad = math.radians(0.25)
    auto_max_rad = min(delta_ceil_rad, max(delta_k_rad + min_span_rad, raw_near_rad * 1.10))

    info = {
        "near_percentile_m": round(d_near, 3) if math.isfinite(d_near) else float("inf"),
        "raw_near_deg": round(math.degrees(raw_near_rad), 3),
        "auto_delta_max_deg": round(math.degrees(auto_max_rad), 3),
        "knee_start_deg": round(cfg.knee_start_deg, 3),
        "equivalent_min_dist_m": round((0.5 * cfg.ipd_m) / max(math.sin(auto_max_rad), 1e-6), 3),
    }
    return auto_max_rad, info


def comfort_angular_shift(
    radial_distance: torch.Tensor,
    phi: torch.Tensor,
    config: ComfortConfig | None = None,
    *,
    apply_soft_knee: bool = True,
    auto_delta_max: bool = False,
    apply_far_taper: bool = False,
) -> torch.Tensor:
    """Compute per-eye ODS azimuth shift Delta_eff >= 0 in radians.

    Args:
        radial_distance: Metric radial distance d [H, W] in meters (float, > 0 or +inf).
        phi: Elevation angle in radians, shape [H] or [H, 1] or [H, W].
        config: ComfortConfig (uses validated defaults if None).
        apply_soft_knee: If False, returns raw guarded ODS arcsin(r_eff / rho) without
            the comfort knee (useful for exact analytic ground-truth verification).
        auto_delta_max: If True (and apply_soft_knee=True), derives per-photo Delta_max
            from the 1st-2nd percentile near distance capped at config.max_shift_deg.
        apply_far_taper: If True, smoothly tapers disparity to 0 across
            [far_taper_start_m, far_infinity_m] so distant mountain/sky transitions have
            no abrupt step.

    Returns:
        Per-eye shift Delta_eff [H, W] in radians (>= 0).
        Left eye maps theta -> theta + Delta_eff; Right eye maps theta -> theta - Delta_eff.
    """
    cfg = config or ComfortConfig()
    d = radial_distance.to(torch.float32)

    if phi.ndim == 1:
        phi_2d = phi[:, None].to(device=d.device, dtype=torch.float32)
    else:
        phi_2d = phi.to(device=d.device, dtype=torch.float32)

    # Horizontal radial distance rho = d * cos(phi)
    cos_phi = torch.cos(phi_2d).clamp_min(1e-6)
    is_inf = torch.isinf(d) | (d >= cfg.far_infinity_m)
    d_safe = torch.where(is_inf, torch.full_like(d, 1e6), d.clamp_min(1e-4))
    rho = d_safe * cos_phi

    # Smoothstep pole merge w(phi) in [0, 1]
    w = pole_merge_weight(
        phi_2d,
        start_deg=cfg.pole_fade_start_deg,
        end_deg=cfg.pole_fade_end_deg,
    )
    r_eye = 0.5 * cfg.ipd_m * w

    # Near-axis / nadir guard: r_eff <= 0.8 * rho prevents asin domain errors / NaNs
    r_eff = torch.minimum(r_eye, cfg.rho_guard_ratio * rho)
    sin_delta = (r_eff / rho.clamp_min(1e-6)).clamp(0.0, cfg.rho_guard_ratio)
    delta = torch.asin(sin_delta)

    # Smooth C1 far-horizon taper into strict infinity pin
    if apply_far_taper and cfg.far_infinity_m > cfg.far_taper_start_m:
        far_w = 1.0 - smoothstep(cfg.far_taper_start_m, cfg.far_infinity_m, d_safe)
        delta = delta * far_w

    # Pin infinity strictly to 0 disparity (never diverges eyes)
    delta = torch.where(is_inf, torch.zeros_like(delta), delta)

    if not apply_soft_knee:
        return delta

    delta_k = math.radians(cfg.knee_start_deg)
    if auto_delta_max:
        delta_max, _ = compute_auto_delta_max_rad(d, phi_2d, cfg)
    else:
        delta_max = math.radians(cfg.max_shift_deg)
    if delta_max <= delta_k:
        raise ValueError("ComfortConfig.max_shift_deg must be > knee_start_deg")

    span = delta_max - delta_k
    excess = (delta - delta_k).clamp_min(0.0)
    delta_soft = delta_k + span * torch.tanh(excess / span)
    delta_eff = torch.where(delta <= delta_k, delta, delta_soft)
    return torch.where(is_inf, torch.zeros_like(delta_eff), delta_eff)


def compute_auto_comfort_shift(
    radial_distance: torch.Tensor,
    phi: torch.Tensor,
    config: ComfortConfig | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Full production M1+ comfort mapping returning (delta_eff_rad, telemetry_dict)."""
    cfg = config or ComfortConfig()
    auto_max_rad, info = compute_auto_delta_max_rad(radial_distance, phi, cfg)
    eff_cfg = ComfortConfig(
        ipd_m=cfg.ipd_m,
        pole_fade_start_deg=cfg.pole_fade_start_deg,
        pole_fade_end_deg=cfg.pole_fade_end_deg,
        knee_start_deg=cfg.knee_start_deg,
        max_shift_deg=math.degrees(auto_max_rad),
        auto_near_percentile=cfg.auto_near_percentile,
        auto_phi_limit_deg=cfg.auto_phi_limit_deg,
        rho_guard_ratio=cfg.rho_guard_ratio,
        far_taper_start_m=cfg.far_taper_start_m,
        far_infinity_m=cfg.far_infinity_m,
    )
    delta = comfort_angular_shift(
        radial_distance,
        phi,
        config=eff_cfg,
        apply_soft_knee=True,
        auto_delta_max=False,
        apply_far_taper=True,
    )
    return delta, info
