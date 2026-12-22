"""Tests for ODS comfort mapping: C1 soft knee, smoothstep pole fade, rho>r guard, infinity pin."""

from __future__ import annotations

import math

import pytest
import torch

from vr360.config import ComfortConfig
from vr360.stereo.comfort import comfort_angular_shift, pole_merge_weight


def test_pole_merge_smoothstep_bounds_and_c1_smoothness() -> None:
    """Verify smoothstep(60°, 80°, |phi|) equals 1 <=60°, 0 >=80°, and has zero boundary slope."""
    phi_deg = torch.linspace(-90.0, 90.0, 1801)
    phi_rad = torch.deg2rad(phi_deg)
    w = pole_merge_weight(phi_rad, start_deg=60.0, end_deg=80.0)

    # Identically 1.0 in equatorial band |phi| <= 60°
    assert torch.allclose(w[phi_deg.abs() <= 60.0], torch.ones_like(w[phi_deg.abs() <= 60.0]))
    # Identically 0.0 in polar caps |phi| >= 80°
    assert torch.allclose(w[phi_deg.abs() >= 80.0], torch.zeros_like(w[phi_deg.abs() >= 80.0]))
    # Strictly monotonic decrease from 60° to 80°
    ramp = w[(phi_deg >= 60.0) & (phi_deg <= 80.0)]
    diffs = ramp[1:] - ramp[:-1]
    assert (diffs <= 1e-7).all()
    assert ramp[len(ramp) // 2].item() == pytest.approx(0.5, abs=1e-3)

    # C1 smoothness at 60° and 80°: finite-difference slope near both boundaries is ~0
    eps = 1e-3
    for edge in (60.0, 80.0):
        p = torch.deg2rad(torch.tensor([edge - eps, edge, edge + eps]))
        wp = pole_merge_weight(p, start_deg=60.0, end_deg=80.0)
        slope_left = abs((wp[1] - wp[0]).item() / math.radians(eps))
        slope_right = abs((wp[2] - wp[1]).item() / math.radians(eps))
        assert slope_left < 1e-2
        assert slope_right < 1e-2


def test_rho_guard_no_nans_near_nadir_closeup() -> None:
    """Extreme close-ups near nadir (rho < IPD/2) must never produce NaN or Inf."""
    cfg = ComfortConfig()
    phi = torch.deg2rad(torch.tensor([-89.99, -85.0, -70.0, -55.0, 0.0, 70.0, 89.99]))
    dists = torch.tensor([0.001, 0.01, 0.05, 0.2, 0.5, 1.0, 10.0, float("inf")])
    d_grid = dists[None, :].expand(len(phi), len(dists))

    for soft in (False, True):
        delta = comfort_angular_shift(d_grid, phi, config=cfg, apply_soft_knee=soft)
        assert torch.isfinite(delta).all()
        assert (delta >= 0.0).all()
        # Polar caps >= 80° MUST be identically zero even for 1 mm close-ups
        assert torch.all(delta[phi.abs() >= math.radians(80.0)] == 0.0)
        # Infinity column MUST be identically zero everywhere
        assert torch.all(delta[:, -1] == 0.0)


def test_c1_soft_knee_linearity_continuity_and_asymptote() -> None:
    """Verify soft knee is exact linear below Delta_k, C1 at Delta_k, and capped at Delta_max."""
    cfg = ComfortConfig(ipd_m=0.064, knee_start_deg=1.25, max_shift_deg=2.50, far_infinity_m=50.0)
    phi = torch.zeros(1)

    # Distances spanning very near (0.05 m) to far (100 m)
    dists = torch.tensor([0.05, 0.2, 0.5, 1.0, 1.4, 2.0, 5.0, 20.0, 50.0, 100.0, float("inf")])[None, :]
    raw = comfort_angular_shift(dists, phi, config=cfg, apply_soft_knee=False)[0]
    soft = comfort_angular_shift(dists, phi, config=cfg, apply_soft_knee=True)[0]

    delta_k = math.radians(cfg.knee_start_deg)
    delta_max = math.radians(cfg.max_shift_deg)

    # Exact identity below knee
    below = raw <= delta_k
    assert torch.allclose(soft[below], raw[below], atol=1e-7)

    # Strictly bounded by delta_max everywhere
    assert (soft <= delta_max + 1e-7).all()
    # Approaches delta_max smoothly for extreme closeups
    assert soft[0].item() > delta_k and soft[0].item() <= delta_max

    # Infinity / far_infinity_m strictly pinned to 0 (no divergence)
    assert soft[-1].item() == 0.0
    assert soft[-2].item() == 0.0
    assert soft[-3].item() == 0.0

    # Verify C1 derivative continuity right across d_k where raw == delta_k
    d_k = (0.5 * cfg.ipd_m) / math.sin(delta_k)
    eps = 1e-4
    probe_d = torch.tensor([[d_k * (1.0 + eps), d_k, d_k * (1.0 - eps)]])
    s = comfort_angular_shift(probe_d, phi, config=cfg, apply_soft_knee=True)[0]
    r = comfort_angular_shift(probe_d, phi, config=cfg, apply_soft_knee=False)[0]
    # Derivative d(soft)/d(raw) on left and right of delta_k should both equal 1.0
    deriv_below = (s[1] - s[0]) / (r[1] - r[0])
    deriv_above = (s[2] - s[1]) / (r[2] - r[1])
    assert abs(deriv_below.item() - 1.0) < 1e-3
    assert abs(deriv_above.item() - 1.0) < 1e-3
