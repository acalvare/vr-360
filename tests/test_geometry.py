"""Tests for spherical geometry, z -> r radial conversion, and circular wrap sampling."""

from __future__ import annotations

import math

import torch

from vr360.geometry.spherical import (
    erp_angles,
    erp_to_tangent,
    planar_z_to_radial_r,
    radial_r_to_planar_z,
    sample_erp_circular,
)


def test_planar_z_to_radial_r_exact_on_sphere_and_plane() -> None:
    """Verify r = z / cos(alpha) recovers exact radial distance for a constant-radius sphere."""
    h, w = 256, 256
    fov_x = math.radians(90.0)
    tan_half = math.tan(0.5 * fov_x)

    xs = ((torch.arange(w, dtype=torch.float32) + 0.5) / w * 2.0 - 1.0) * tan_half
    ys = (1.0 - (torch.arange(h, dtype=torch.float32) + 0.5) / h * 2.0) * tan_half
    gx = xs[None, :].expand(h, w)
    gy = ys[:, None].expand(h, w)
    cos_alpha = torch.rsqrt(1.0 + gx * gx + gy * gy)

    # Case 1: Sphere of constant radial distance R = 3.0 m centered at camera origin.
    # Planar z varies from 3.0 m at center down to ~1.732 m at corners!
    r_true_sphere = torch.full((h, w), 3.0, dtype=torch.float32)
    z_sphere = r_true_sphere * cos_alpha
    assert z_sphere.min().item() < 1.80  # Confirm strong planar distortion in 90° FOV corners

    r_recovered = planar_z_to_radial_r(z_sphere, fov_x_rad=fov_x)
    assert torch.allclose(r_recovered, r_true_sphere, atol=1e-5)

    # Case 2: Flat plane perpendicular to optical axis at z = 2.0 m.
    z_plane = torch.full((h, w), 2.0, dtype=torch.float32)
    r_plane = planar_z_to_radial_r(z_plane, fov_x_rad=fov_x)
    r_plane_expected = 2.0 * torch.sqrt(1.0 + gx * gx + gy * gy)
    assert torch.allclose(r_plane, r_plane_expected, atol=1e-5)

    # Inverse check: radial_r_to_planar_z(planar_z_to_radial_r(z)) == z
    z_roundtrip = radial_r_to_planar_z(r_plane, fov_x_rad=fov_x)
    assert torch.allclose(z_roundtrip, z_plane, atol=1e-5)


def test_sample_erp_circular_no_wrap_seam_artifact() -> None:
    """Verify circular ERP sampling smoothly crosses theta = +-pi without edge clamping."""
    h, w = 128, 256
    theta, _ = erp_angles(h, w)
    # Create a smooth periodic function of azimuth: cos(theta), sin(theta)
    erp = torch.stack(
        (
            torch.cos(theta)[None, :].expand(h, w),
            torch.sin(theta)[None, :].expand(h, w),
        ),
        dim=0,
    )

    # Sample densely right across the +-pi wrap seam
    query_theta = torch.linspace(math.pi - 0.15, math.pi + 0.15, 65)[None, :].expand(16, 65)
    query_phi = torch.zeros_like(query_theta)
    sampled = sample_erp_circular(erp, query_theta, query_phi, mode="bilinear")

    expected = torch.stack((torch.cos(query_theta), torch.sin(query_theta)), dim=0)
    max_err = (sampled - expected).abs().max().item()
    assert max_err < 2e-3, f"Circular wrap seam error too large: {max_err}"


def test_erp_to_tangent_cardinal_directions() -> None:
    """Verify tangent camera looking at yaw=+-pi hits the rear wrap seam cleanly."""
    h, w = 256, 512
    theta, phi = erp_angles(h, w)
    # Paint a bright marker right on the +-180° seam (cos(theta) < -0.98)
    rear_marker = (torch.cos(theta)[None, :] < -0.98) & (torch.abs(phi)[:, None] < 0.25)
    erp = rear_marker.float().unsqueeze(0)  # [1, H, W]

    rear_view = erp_to_tangent(erp, yaw_rad=math.pi, pitch_rad=0.0, fov_x_rad=math.radians(60), out_h=64, out_w=64)
    front_view = erp_to_tangent(erp, yaw_rad=0.0, pitch_rad=0.0, fov_x_rad=math.radians(60), out_h=64, out_w=64)

    assert rear_view[0, 32, 32].item() > 0.99
    assert front_view.max().item() < 1e-4
