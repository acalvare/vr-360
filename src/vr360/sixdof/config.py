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

    # Spherical displacement mesh grid resolutions (sharp & smooth at 72-90 FPS on Quest 3 WebXR)
    fg_mesh_width: int = 1536
    fg_mesh_height: int = 768
    bg_mesh_width: int = 768
    bg_mesh_height: int = 384

    # Physical 6DoF head-box movement budget (meters from capture center in X, Y, and Z)
    head_box_m: float = 0.22  # ~9 inches isotropic reveal margin left/right/up/down
    vignette_start_m: float = 0.35  # Gentle comfort fade begins past ~14 inches
    vignette_end_m: float = 0.55  # Full fade past ~22 inches

    # Metric 3D shell depth bounds with C1 Quest 3 eye-comfort near knee (matches validated 3DoF comfort)
    comfort_knee_start_m: float = 1.75  # Linear metric depth above 1.75 m
    min_depth_m: float = 0.95  # Asymptotic comfortable near ceiling (~0.95 m prevents Quest 3 eye strain)
    sky_depth_m: float = 60.0

    # Discontinuity & skirt tuning
    disp_jump_thresh: float = 0.05  # Minimum disparity jump (1/m) for occlusion cliffs
    cliff_log_thresh: float = 0.24  # Drops real occlusion cliffs without tearing slanted faces/shoulders
    skirt_cells: int = 2  # Outward foreground-depth skirt cells so 8K alpha cuts silhouettes cleanly

    # Encoding settings
    jpeg_quality: int = 92
    thumb_width: int = 512
    thumb_height: int = 256
