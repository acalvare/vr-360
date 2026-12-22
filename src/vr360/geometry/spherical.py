"""Spherical geometry primitives for 360° equirectangular (ERP) imagery.

Coordinate conventions (right-handed world axes with +Y up, +Z forward, +X right):
- Pixel centers:
    u = (x + 0.5) / W in (0, 1)
    v = (y + 0.5) / H in (0, 1)
- Azimuth theta in (-pi, +pi), increasing left-to-right:
    theta = (u - 0.5) * 2 * pi
    theta = 0      -> forward (+Z)
    theta = +pi/2  -> right (+X)
    theta = -pi/2  -> left (-X)
    theta = +-pi   -> backward (-Z), wrap seam between x=0 and x=W-1
- Elevation phi in (-pi/2, +pi/2), increasing bottom-to-top:
    phi = (0.5 - v) * pi
    phi = +pi/2 -> zenith (+Y)
    phi = 0     -> horizon
    phi = -pi/2 -> nadir (-Y)
- Unit ray direction from origin:
    d_hat(theta, phi) = (cos(phi)*sin(theta), sin(phi), cos(phi)*cos(theta))
- Horizontal right tangent vector (unit):
    r_hat(theta) = (cos(theta), 0, -sin(theta))
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def erp_angles(
    height: int,
    width: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 1D azimuth theta [W] and elevation phi [H] tensors in radians."""
    u = (torch.arange(width, device=device, dtype=dtype) + 0.5) / float(width)
    v = (torch.arange(height, device=device, dtype=dtype) + 0.5) / float(height)
    theta = (u - 0.5) * (2.0 * math.pi)
    phi = (0.5 - v) * math.pi
    return theta, phi


def erp_pixel_to_angles(
    x: torch.Tensor,
    y: torch.Tensor,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert continuous pixel coordinates (x, y) to (theta, phi) in radians."""
    u = (x + 0.5) / float(width)
    v = (y + 0.5) / float(height)
    theta = (u - 0.5) * (2.0 * math.pi)
    phi = (0.5 - v) * math.pi
    return theta, phi


def erp_rays(
    height: int,
    width: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return unit ray directions [H, W, 3] = (dx, dy, dz) for an ERP grid."""
    theta, phi = erp_angles(height, width, device=device, dtype=dtype)
    cos_phi = torch.cos(phi)[:, None]
    sin_phi = torch.sin(phi)[:, None].expand(height, width)
    dx = cos_phi * torch.sin(theta)[None, :]
    dz = cos_phi * torch.cos(theta)[None, :]
    return torch.stack((dx, sin_phi, dz), dim=-1)


def planar_z_to_radial_r(
    z_depth: torch.Tensor,
    fov_x_rad: float,
    fov_y_rad: float | None = None,
) -> torch.Tensor:
    """Convert perspective pinhole planar depth z to spherical radial distance r = z / cos(alpha).

    In a perspective pinhole camera with focal lengths (fx, fy) in normalized sensor units,
    a pixel at offset (nx, ny) on the z=1 image plane has ray direction proportional to
    (nx, ny, 1), so cos(alpha) = 1 / sqrt(1 + nx^2 + ny^2) and r = z * sqrt(1 + nx^2 + ny^2).

    Args:
        z_depth: Tensor of shape [..., H, W] containing planar depth z along optical axis.
        fov_x_rad: Horizontal field of view in radians.
        fov_y_rad: Vertical field of view in radians. If None, derived from aspect ratio
            assuming square pixels: tan(fov_y/2) = tan(fov_x/2) * (H / W).

    Returns:
        Tensor of shape [..., H, W] with true radial distance r = z / cos(alpha).
    """
    h, w = z_depth.shape[-2], z_depth.shape[-1]
    device, dtype = z_depth.device, z_depth.dtype

    tan_half_x = math.tan(0.5 * fov_x_rad)
    if fov_y_rad is None:
        tan_half_y = tan_half_x * (float(h) / float(w))
    else:
        tan_half_y = math.tan(0.5 * fov_y_rad)

    xs = ((torch.arange(w, device=device, dtype=dtype) + 0.5) / float(w) * 2.0 - 1.0) * tan_half_x
    ys = (1.0 - (torch.arange(h, device=device, dtype=dtype) + 0.5) / float(h) * 2.0) * tan_half_y
    sec_alpha = torch.sqrt(1.0 + xs[None, :] ** 2 + ys[:, None] ** 2)
    return z_depth * sec_alpha


def radial_r_to_planar_z(
    r_dist: torch.Tensor,
    fov_x_rad: float,
    fov_y_rad: float | None = None,
) -> torch.Tensor:
    """Inverse of planar_z_to_radial_r: z = r * cos(alpha)."""
    h, w = r_dist.shape[-2], r_dist.shape[-1]
    device, dtype = r_dist.device, r_dist.dtype

    tan_half_x = math.tan(0.5 * fov_x_rad)
    if fov_y_rad is None:
        tan_half_y = tan_half_x * (float(h) / float(w))
    else:
        tan_half_y = math.tan(0.5 * fov_y_rad)

    xs = ((torch.arange(w, device=device, dtype=dtype) + 0.5) / float(w) * 2.0 - 1.0) * tan_half_x
    ys = (1.0 - (torch.arange(h, device=device, dtype=dtype) + 0.5) / float(h) * 2.0) * tan_half_y
    cos_alpha = torch.rsqrt(1.0 + xs[None, :] ** 2 + ys[:, None] ** 2)
    return r_dist * cos_alpha


def sample_erp_circular(
    erp: torch.Tensor,
    theta: torch.Tensor,
    phi: torch.Tensor,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Wrap-safe sampling of an ERP image [C, H, W] or [B, C, H, W] at (theta, phi).

    Handles the horizontal azimuth wrap seam seamlessly by padding 1 column circularly
    on both sides before calling grid_sample, preventing any border artifact at +-180 deg.
    """
    squeeze_batch = False
    if erp.ndim == 3:
        erp = erp.unsqueeze(0)
        squeeze_batch = True
    if theta.ndim == 2:
        theta = theta.unsqueeze(0).expand(erp.shape[0], -1, -1)
        phi = phi.unsqueeze(0).expand(erp.shape[0], -1, -1)

    _, _, h, w = erp.shape
    # Circular pad by 1 column left and right -> width becomes w + 2
    erp_pad = torch.cat((erp[..., -1:], erp, erp[..., :1]), dim=-1)

    # Map theta in (-pi, pi] cleanly into [0, 1) -> pixel center u_px in [0, w)
    u_frac = torch.remainder(theta / (2.0 * math.pi) + 0.5, 1.0)
    # Pixel index in original grid: x in [-0.5, w - 0.5] maps to padded index x_pad = x + 1.0
    # In grid_sample(align_corners=False) over width W_pad = w + 2:
    # pixel center idx maps to grid_x = 2 * (idx + 0.5) / W_pad - 1
    # Since u_frac = (x + 0.5) / w, x + 0.5 = u_frac * w, so idx_pad + 0.5 = u_frac * w + 1.0
    grid_x = 2.0 * (u_frac * float(w) + 1.0) / float(w + 2) - 1.0

    # Vertical coordinate: v = 0.5 - phi / pi in [0, 1] -> grid_y = 2*v - 1 = -2*phi/pi
    grid_y = (-2.0 / math.pi) * phi.clamp(-0.5 * math.pi, 0.5 * math.pi)

    grid = torch.stack((grid_x, grid_y), dim=-1).to(dtype=erp_pad.dtype)
    sampled = F.grid_sample(
        erp_pad,
        grid,
        mode=mode,
        padding_mode="border",
        align_corners=False,
    )
    return sampled.squeeze(0) if squeeze_batch else sampled


def erp_to_tangent(
    erp: torch.Tensor,
    yaw_rad: float,
    pitch_rad: float,
    fov_x_rad: float,
    out_h: int,
    out_w: int,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Extract a perspective tangent view from an ERP tensor [C, H, W].

    Camera looks toward (yaw_rad, pitch_rad) with zero roll.
    """
    device, dtype = erp.device, torch.float32
    tan_half_x = math.tan(0.5 * fov_x_rad)
    tan_half_y = tan_half_x * (float(out_h) / float(out_w))

    xs = ((torch.arange(out_w, device=device, dtype=dtype) + 0.5) / float(out_w) * 2.0 - 1.0) * tan_half_x
    ys = (1.0 - (torch.arange(out_h, device=device, dtype=dtype) + 0.5) / float(out_h) * 2.0) * tan_half_y

    # Camera-local rays: (+x right, +y up, +z forward)
    gx = xs[None, :].expand(out_h, out_w)
    gy = ys[:, None].expand(out_h, out_w)
    gz = torch.ones_like(gx)

    # Rotate by pitch around +X (upward pitch increases +Y for forward +Z):
    # y' = y * cos(p) + z * sin(p)
    # z' = -y * sin(p) + z * cos(p)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    rx = gx
    ry = gy * cp + gz * sp
    rz = -gy * sp + gz * cp

    # Rotate by yaw around +Y (positive yaw turns right, toward +X):
    # x'' = x' * cos(y) + z' * sin(y)
    # z'' = -x' * sin(y) + z' * cos(y)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    wx = rx * cy + rz * sy
    wy = ry
    wz = -rx * sy + rz * cy

    norm = torch.sqrt(wx * wx + wy * wy + wz * wz).clamp_min(1e-12)
    theta = torch.atan2(wx, wz)
    phi = torch.asin((wy / norm).clamp(-1.0, 1.0))
    return sample_erp_circular(erp, theta, phi, mode=mode)


def rotate_erp_horizon(
    erp: torch.Tensor,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> torch.Tensor:
    """Apply manual horizon leveling (roll/pitch/yaw in degrees) to an ERP tensor [C, H, W]."""
    if roll_deg == 0.0 and pitch_deg == 0.0 and yaw_deg == 0.0:
        return erp

    _, h, w = erp.shape
    rays = erp_rays(h, w, device=erp.device, dtype=torch.float32)
    x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]

    # Inverse rotation applied to target rays to look up source ERP
    roll = math.radians(roll_deg)
    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)

    # Roll around Z
    cr, sr = math.cos(roll), math.sin(roll)
    x, y = x * cr - y * sr, x * sr + y * cr
    # Pitch around X
    cp, sp = math.cos(pitch), math.sin(pitch)
    y, z = y * cp + z * sp, -y * sp + z * cp
    # Yaw around Y
    cy, sy = math.cos(yaw), math.sin(yaw)
    x, z = x * cy + z * sy, -x * sy + z * cy

    theta = torch.atan2(x, z)
    phi = torch.asin(y.clamp(-1.0, 1.0))
    return sample_erp_circular(erp, theta, phi, mode="bilinear")
