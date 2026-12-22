"""Configuration for Option 1 2-layer 6DoF 3D scene export and Quest 3 WebXR playback."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SixDoFConfig:
    """Parameters governing 2-layer 6DoF LDI construction and compact scene packaging."""

    # Maximum equirectangular texture resolution per layer (auto-capped at native for X2/X3/X5 18MP)
    tex_width: int = 8192
    tex_height: int = 4096
    allow_upscale: bool = False

    # Spherical displacement mesh grid resolutions (rendered natively at 90 FPS on Quest 3 WebXR)
    fg_mesh_width: int = 1024
    fg_mesh_height: int = 512
    bg_mesh_width: int = 512
    bg_mesh_height: int = 256

    # Physical 6DoF head-box movement budget (meters from capture center in X, Y, and Z)
    head_box_m: float = 0.25  # ~10 inches isotropic reveal margin left/right/up/down
    vignette_start_m: float = 0.35  # Gentle comfort fade begins past ~14 inches
    vignette_end_m: float = 0.55  # Full fade past ~22 inches

    # Metric 3D shell depth bounds (meters)
    min_depth_m: float = 0.45
    sky_depth_m: float = 60.0

    # Discontinuity & skirt tuning
    disp_jump_thresh: float = 0.05  # Minimum disparity jump (1/m) for occlusion cliffs
    cliff_log_thresh: float = 0.16  # Minimum log-depth jump to drop stretched triangles
    skirt_cells: int = 2  # Outward foreground-depth skirt cells so 8K alpha cuts silhouettes cleanly

    # Encoding settings
    jpeg_quality: int = 92
    thumb_width: int = 512
    thumb_height: int = 256
