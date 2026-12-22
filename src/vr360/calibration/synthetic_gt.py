"""Analytic closed-form raytraced 360° ODS ground-truth test scene (no Blender needed).

Renders exact closed-form ray intersections for:
- Sky dome at d = +inf (zero disparity)
- Checkerboard ground plane at y = -cam_height_m
- Textured 3D spheres at known distances and elevations (including polar cap > 80°)
- Thin textured vertical cylinder straddling the theta = +-180° wrap seam

Supports rendering:
- Center monocular ERP (RGB + exact metric radial distance d in meters)
- Exact ODS Left and Right eye ERPs from true eye-circle origins:
    O_L(theta, phi) = -r_eye(phi) * r_hat(theta)
    O_R(theta, phi) = +r_eye(phi) * r_hat(theta)
  where r_eye(phi) = (IPD / 2) * w(phi) uses the smoothstep pole merge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from vr360.geometry.spherical import erp_angles, erp_rays
from vr360.stereo.comfort import pole_merge_weight


@dataclass(frozen=True)
class SyntheticSphere:
    """Analytic 3D sphere primitive."""

    name: str
    center: tuple[float, float, float]  # (x, y, z) in meters
    radius: float
    color_a: tuple[float, float, float]
    color_b: tuple[float, float, float]
    stripe_freq: float = 12.0


@dataclass(frozen=True)
class SyntheticVerticalCylinder:
    """Finite vertical cylinder parallel to Y axis (e.g., thin pole on +-180° wrap seam)."""

    name: str
    center_xz: tuple[float, float]  # (cx, cz) in meters
    radius: float
    y_min: float
    y_max: float
    color_a: tuple[float, float, float]
    color_b: tuple[float, float, float]


@dataclass(frozen=True)
class SyntheticSceneSpec:
    """Default analytic test scene exercising eye sign, scale, wrap seam, floor, sky, and poles."""

    cam_height_m: float = 1.6
    ipd_m: float = 0.064
    pole_fade_start_deg: float = 60.0
    pole_fade_end_deg: float = 80.0
    spheres: tuple[SyntheticSphere, ...] = field(
        default_factory=lambda: (
            # Front center sphere (theta=0°, phi=0°), center at z=1.5m, front surface at 1.25m
            SyntheticSphere(
                name="front_1p5m",
                center=(0.0, 0.0, 1.5),
                radius=0.25,
                color_a=(0.95, 0.22, 0.18),
                color_b=(0.98, 0.85, 0.20),
                stripe_freq=10.0,
            ),
            # Front-right near sphere (theta=+45°, phi=0°), center dist=1.0m
            SyntheticSphere(
                name="near_right_1p0m",
                center=(1.0 * math.sin(math.radians(45)), 0.0, 1.0 * math.cos(math.radians(45))),
                radius=0.16,
                color_a=(0.15, 0.85, 0.35),
                color_b=(0.05, 0.35, 0.15),
                stripe_freq=12.0,
            ),
            # Front-left mid sphere (theta=-45°, phi=0°), center dist=2.5m
            SyntheticSphere(
                name="mid_left_2p5m",
                center=(2.5 * math.sin(math.radians(-45)), 0.0, 2.5 * math.cos(math.radians(-45))),
                radius=0.35,
                color_a=(0.18, 0.55, 0.96),
                color_b=(0.88, 0.95, 1.00),
                stripe_freq=10.0,
            ),
            # Far right sphere (theta=+90°, phi=+5°), center dist=4.5m
            SyntheticSphere(
                name="far_right_4p5m",
                center=(4.5 * math.cos(math.radians(5)), 4.5 * math.sin(math.radians(5)), 0.0),
                radius=0.55,
                color_a=(0.82, 0.32, 0.90),
                color_b=(0.35, 0.12, 0.45),
                stripe_freq=10.0,
            ),
            # Zenith polar cap sphere (phi=+84°, inside > 80° mono cap -> must have 0 disparity)
            SyntheticSphere(
                name="zenith_pole_sphere",
                center=(0.0, 2.0 * math.sin(math.radians(84)), 2.0 * math.cos(math.radians(84))),
                radius=0.22,
                color_a=(1.0, 0.55, 0.05),
                color_b=(0.25, 0.12, 0.02),
                stripe_freq=10.0,
            ),
        )
    )
    cylinders: tuple[SyntheticVerticalCylinder, ...] = field(
        default_factory=lambda: (
            # Thin vertical pole directly on the theta = +-180° wrap seam (x=0, z=-1.5m)
            SyntheticVerticalCylinder(
                name="wrap_seam_pole",
                center_xz=(0.0, -1.5),
                radius=0.075,
                y_min=-1.6,
                y_max=1.4,
                color_a=(0.98, 0.92, 0.10),
                color_b=(0.08, 0.08, 0.10),
            ),
        )
    )


@dataclass
class SyntheticODSGroundTruth:
    """Exact raytraced center + ODS Left/Right ground truth tensors."""

    rgb_center: torch.Tensor  # [3, H, W] float32 in [0, 1]
    radial_distance_m: torch.Tensor  # [H, W] float32 (meters, +inf for sky)
    object_id_center: torch.Tensor  # [H, W] int32 (0=sky, 1=floor, 10+=spheres, 100+=cylinders)
    rgb_left_gt: torch.Tensor  # [3, H, W] float32 in [0, 1]
    rgb_right_gt: torch.Tensor  # [3, H, W] float32 in [0, 1]
    object_id_left: torch.Tensor  # [H, W] int32
    object_id_right: torch.Tensor  # [H, W] int32


def _trace_rays(
    origins: torch.Tensor,  # [H, W, 3]
    dirs: torch.Tensor,  # [H, W, 3] unit vectors
    spec: SyntheticSceneSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytically intersect all primitives for a grid of rays.

    Returns:
        rgb [3, H, W], hit_t [H, W] (+inf for sky), object_id [H, W] int32.
    """
    h, w, _ = dirs.shape
    device = dirs.device
    dtype = dirs.dtype

    ox, oy, oz = origins[..., 0], origins[..., 1], origins[..., 2]
    dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]

    inf_t = torch.full((h, w), float("inf"), device=device, dtype=dtype)
    best_t = inf_t.clone()
    obj_id = torch.zeros((h, w), device=device, dtype=torch.int32)

    # 1. Sky background at d = +inf (smooth sky gradient + meridian guide stripes)
    sky_t = dy.clamp(0.0, 1.0)
    sky_r = 0.14 + 0.16 * (1.0 - sky_t)
    sky_g = 0.28 + 0.34 * (1.0 - sky_t)
    sky_b = 0.52 + 0.36 * (1.0 - sky_t)
    az = torch.atan2(dx, dz)
    # Subtle azimuth bands in sky at infinity to verify 0 disparity on sky
    sky_band = (torch.cos(az * 12.0) > 0.92) & (dy > 0.05) & (dy < 0.75)
    rgb = torch.stack((sky_r, sky_g, sky_b), dim=0)
    rgb = torch.where(
        sky_band.unsqueeze(0),
        torch.tensor([0.85, 0.92, 1.0], device=device, dtype=dtype)[:, None, None],
        rgb,
    )

    # 2. Ground plane at y = -cam_height_m
    t_floor = (-spec.cam_height_m - oy) / torch.where(dy < -1e-6, dy, torch.full_like(dy, -1e-6))
    hit_floor = (dy < -1e-6) & (t_floor > 1e-4) & (t_floor < 1e4) & (t_floor < best_t)
    if bool(hit_floor.any()):
        fx = ox + t_floor * dx
        fz = oz + t_floor * dz
        # 0.5 m world checkerboard
        checker = ((torch.floor(fx * 2.0).to(torch.long) + torch.floor(fz * 2.0).to(torch.long)) & 1) == 0
        # Distance fade toward horizon
        fade = torch.exp(-t_floor / 25.0).clamp(0.25, 1.0)
        c_hi = torch.tensor([0.62, 0.64, 0.68], device=device, dtype=dtype)[:, None, None]
        c_lo = torch.tensor([0.24, 0.26, 0.30], device=device, dtype=dtype)[:, None, None]
        floor_rgb = torch.where(checker.unsqueeze(0), c_hi, c_lo) * fade.unsqueeze(0)
        rgb = torch.where(hit_floor.unsqueeze(0), floor_rgb, rgb)
        best_t = torch.where(hit_floor, t_floor, best_t)
        obj_id = torch.where(hit_floor, torch.ones_like(obj_id), obj_id)

    # Simple directional light for 3D shading cues
    light_dir = torch.tensor([0.4, 0.75, 0.52], device=device, dtype=dtype)
    light_dir = light_dir / light_dir.norm()

    # 3. Spheres
    for idx, sp in enumerate(spec.spheres):
        cx, cy, cz = sp.center
        ocx = ox - cx
        ocy = oy - cy
        ocz = oz - cz
        b = ocx * dx + ocy * dy + ocz * dz
        c_val = ocx * ocx + ocy * ocy + ocz * ocz - sp.radius * sp.radius
        disc = b * b - c_val
        valid_disc = disc > 0.0
        sqrt_disc = torch.sqrt(disc.clamp_min(0.0))
        t0 = -b - sqrt_disc
        t1 = -b + sqrt_disc
        t_hit = torch.where(t0 > 1e-4, t0, t1)
        hit = valid_disc & (t_hit > 1e-4) & (t_hit < best_t)
        if bool(hit.any()):
            px = ox + t_hit * dx
            py = oy + t_hit * dy
            pz = oz + t_hit * dz
            nx = (px - cx) / sp.radius
            ny = (py - cy) / sp.radius
            nz = (pz - cz) / sp.radius
            # Procedural azimuth-stripe pattern on sphere surface for crisp correspondence
            local_az = torch.atan2(nx, nz)
            local_el = torch.asin(ny.clamp(-1.0, 1.0))
            stripe = ((torch.sin(local_az * sp.stripe_freq) * torch.cos(local_el * 4.0)) >= 0.0)
            ca = torch.tensor(sp.color_a, device=device, dtype=dtype)[:, None, None]
            cb = torch.tensor(sp.color_b, device=device, dtype=dtype)[:, None, None]
            base_col = torch.where(stripe.unsqueeze(0), ca, cb)
            ndotl = (nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]).clamp(0.0, 1.0)
            shaded = base_col * (0.45 + 0.55 * ndotl).unsqueeze(0)
            rgb = torch.where(hit.unsqueeze(0), shaded, rgb)
            best_t = torch.where(hit, t_hit, best_t)
            obj_id = torch.where(hit, torch.full_like(obj_id, 10 + idx), obj_id)

    # 4. Vertical cylinders (e.g., thin pole crossing +-180° wrap seam)
    for idx, cyl in enumerate(spec.cylinders):
        cx, cz = cyl.center_xz
        ocx = ox - cx
        ocz = oz - cz
        a = dx * dx + dz * dz
        b = ocx * dx + ocz * dz
        c_val = ocx * ocx + ocz * ocz - cyl.radius * cyl.radius
        disc = b * b - a * c_val
        valid_disc = (disc > 0.0) & (a > 1e-8)
        sqrt_disc = torch.sqrt(disc.clamp_min(0.0))
        a_safe = torch.where(a > 1e-8, a, torch.ones_like(a))
        t0 = (-b - sqrt_disc) / a_safe
        t1 = (-b + sqrt_disc) / a_safe
        # Check y bounds for t0 first, then t1
        y0 = oy + t0 * dy
        y1 = oy + t1 * dy
        ok0 = valid_disc & (t0 > 1e-4) & (y0 >= cyl.y_min) & (y0 <= cyl.y_max)
        ok1 = valid_disc & (t1 > 1e-4) & (y1 >= cyl.y_min) & (y1 <= cyl.y_max)
        t_hit = torch.where(ok0, t0, torch.where(ok1, t1, inf_t))
        hit = (ok0 | ok1) & (t_hit < best_t)
        if bool(hit.any()):
            px = ox + t_hit * dx
            py = oy + t_hit * dy
            pz = oz + t_hit * dz
            nx = (px - cx) / cyl.radius
            nz = (pz - cz) / cyl.radius
            local_az = torch.atan2(nx, nz)
            # Barber-pole helical stripes
            barber = torch.sin(py * 10.0 + local_az * 2.0) >= 0.0
            ca = torch.tensor(cyl.color_a, device=device, dtype=dtype)[:, None, None]
            cb = torch.tensor(cyl.color_b, device=device, dtype=dtype)[:, None, None]
            base_col = torch.where(barber.unsqueeze(0), ca, cb)
            ndotl = (nx * light_dir[0] + nz * light_dir[2]).clamp(0.0, 1.0)
            shaded = base_col * (0.45 + 0.55 * ndotl).unsqueeze(0)
            rgb = torch.where(hit.unsqueeze(0), shaded, rgb)
            best_t = torch.where(hit, t_hit, best_t)
            obj_id = torch.where(hit, torch.full_like(obj_id, 100 + idx), obj_id)

    return rgb.clamp(0.0, 1.0), best_t, obj_id


def render_synthetic_ods_gt(
    height: int = 512,
    width: int = 1024,
    spec: SyntheticSceneSpec | None = None,
    *,
    device: torch.device | str = "cpu",
) -> SyntheticODSGroundTruth:
    """Render exact analytic monocular center + Left/Right ODS ground-truth ERPs."""
    cfg = spec or SyntheticSceneSpec()
    dev = torch.device(device)

    theta, phi = erp_angles(height, width, device=dev, dtype=torch.float32)
    dirs = erp_rays(height, width, device=dev, dtype=torch.float32)

    # Center camera origin = (0, 0, 0)
    zero_origin = torch.zeros_like(dirs)
    rgb_c, dist_c, id_c = _trace_rays(zero_origin, dirs, cfg)

    # Exact ODS eye origins with smoothstep pole fade:
    # r_hat(theta) = (cos(theta), 0, -sin(theta))
    # O_L = -r_eye(phi) * r_hat(theta), O_R = +r_eye(phi) * r_hat(theta)
    w_phi = pole_merge_weight(
        phi,
        start_deg=cfg.pole_fade_start_deg,
        end_deg=cfg.pole_fade_end_deg,
    )
    r_eye = (0.5 * cfg.ipd_m * w_phi)[:, None]  # [H, 1]
    rx = torch.cos(theta)[None, :].expand(height, width)
    rz = -torch.sin(theta)[None, :].expand(height, width)
    ry = torch.zeros_like(rx)
    r_hat = torch.stack((rx, ry, rz), dim=-1)  # [H, W, 3]

    origin_l = -r_eye[..., None] * r_hat
    origin_r = +r_eye[..., None] * r_hat

    rgb_l, _, id_l = _trace_rays(origin_l, dirs, cfg)
    rgb_r, _, id_r = _trace_rays(origin_r, dirs, cfg)

    return SyntheticODSGroundTruth(
        rgb_center=rgb_c,
        radial_distance_m=dist_c,
        object_id_center=id_c,
        rgb_left_gt=rgb_l,
        rgb_right_gt=rgb_r,
        object_id_left=id_l,
        object_id_right=id_r,
    )
