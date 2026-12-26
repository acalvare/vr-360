"""Configuration defaults for the vr360 stereoscopic 360° ODS pipeline.

Incorporates verified Quest 3 M0 headset calibration defaults:
- Output filename suffix: `_TB_360.jpg` (auto-detected cleanly in Quest 3 player)
- Comfort ceiling: `max_shift_deg = 1.90` (~0.965 m equivalent at IPD=64 mm)
- Overhead/underfoot pole fade: `50° -> 75°` smoothstep
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ComfortConfig:
    """Validated ODS comfort mapping parameters (PLAN.md §1 + Quest 3 M0 feedback)."""

    ipd_m: float = 0.064
    pole_fade_start_deg: float = 50.0
    pole_fade_end_deg: float = 75.0
    # Soft-knee angular shift parameters (per-eye degrees at IPD=64 mm):
    #   knee_start_deg = 1.05 deg -> linear down to ~1.75 m (~23.9 px/eye at 8K)
    #   max_shift_deg  = 1.90 deg -> asymptotic ceiling ~0.965 m (~43.2 px/eye at 8K)
    knee_start_deg: float = 1.05
    max_shift_deg: float = 1.90
    auto_near_percentile: float = 1.5  # 1st-2nd percentile excluding nadir/sky
    auto_phi_limit_deg: float | None = None  # None -> pole_fade_end_deg; video uses 40° to exclude floor
    rho_guard_ratio: float = 0.8  # r_eff <= 0.8 * rho prevents asin NaNs near nadir/axis
    far_taper_start_m: float = 30.0  # Smooth C1 fade to 0 starts here
    far_infinity_m: float = 50.0  # Distances >= far_infinity_m clamp strictly to 0 shift


@dataclass(frozen=True)
class ScaleConfig:
    """Metric scale estimation, sky clamping, and nadir cleanup (PLAN.md §2)."""

    cam_height_m: float = 1.60  # Default handheld X6 height
    floor_elev_min_deg: float = -75.0
    floor_elev_max_deg: float = -45.0
    nadir_blend_start_deg: float = -75.0  # Strictly inside mono pole cap (|phi| >= 75°)
    nadir_blend_end_deg: float = -78.0
    sky_distance_m: float = 50.0  # Aligned with ComfortConfig.far_infinity_m
    min_distance_m: float = 0.30
    fallback_median_distance_m: float = 3.0


@dataclass(frozen=True)
class SnappingConfig:
    """Multiscale bimodal discontinuity edge snapping + boundary alpha (PLAN.md §2)."""

    enabled: bool = True
    disp_jump_abs: float = 0.055  # Min absolute disparity jump (1/m) to trigger snapping
    disp_jump_rel: float = 0.16  # Min relative disparity jump (d_hi - d_lo) / (d_hi + 0.05)
    color_sigma: float = 0.075  # Opponent-color Gaussian affinity sigma
    alpha_band_px: int = 2  # Narrow soft boundary alpha fringe (when ViTMatte is disabled)
    alpha_min_color_sep: float = 0.08
    fg_dilate_px: int = 0  # 0 when ViTMatte handles hair/silhouette matting (eliminates floating outline!)


@dataclass(frozen=True)
class MattingConfig:
    """Depth-trimap-guided ViTMatte hair-level alpha matting + regularized FG color recovery."""

    enabled: bool = True
    model_id: str = "hustvl/vitmatte-base-composition-1k"
    min_fg_disp: float = 0.22  # Depth-gate ViTMatte strictly to near/midground (d_fg <= 4.5 m)
    trimap_in_px_8k: int = 4  # Tight inward band (protects ears/thin poles; relies on multi-level snapping)
    trimap_out_px_8k: int = 10  # Focused outward band (catches wispy hair without grabbing distant dark heads)
    disp_jump_abs: float = 0.055
    disp_jump_rel: float = 0.16
    crop_size: int = 1024
    crop_overlap: int = 128
    crop_batch_size: int = 2
    alpha_bg_cutoff: float = 0.11  # <= cutoff stays strictly on background depth (ZERO floating veil)
    alpha_fg_cutoff: float = 0.96  # >= cutoff stays opaque foreground
    decontam_fade_end: float = 0.30  # Smoothly taper FG color decontamination back to raw RGB below this alpha
    fg_color_reg: float = 0.06  # Regularizer lambda in closed-form FG color solver (zero dark ringing)
    bf16: bool = True


@dataclass(frozen=True)
class IOConfig:
    """I/O, resolution, and metadata configuration (PLAN.md §4 + Quest 3 10K validation)."""

    work_width: int = 10240  # Max per-eye width (10240x10240 Over-Under; Quest 3 Skybox sweet spot)
    work_height: int = 5120
    allow_upscale: bool = False  # Never artificially upscale lower-res X2/X3/X5 18MP exports past native
    jpeg_quality: int = 95
    output_suffix: str = "_TB_360.jpg"
    strip_gps: bool = False
    turbojpeg_lib_path: str | None = None
    exiftool_path: str | None = None


@dataclass(frozen=True)
class BaselineDepthConfig:
    """DA² SphereViT depth configuration."""

    model_id: str = "haodongli/DA-2"
    m0_median_distance_m: float = 3.0
    min_distance_m: float = 0.30
    circular_two_pass: bool = True  # Eliminates +-180° wrap-seam depth step
    fp16: bool = True


@dataclass(frozen=True)
class MoGe2Config:
    """MoGe-2 multi-view spherical panorama depth configuration (high-res equatorial)."""

    model_id: str = "microsoft/moge-2-vitl"
    eq_view_resolution: int = 1024  # High-res 8 equatorial views for sharp people/hats/silhouettes
    dome_view_resolution: int = 640  # 6 upper/lower dome views
    merge_width: int = 3072
    merge_height: int = 1536
    eq_resolution_level: int = 9
    dome_resolution_level: int = 7
    eq_batch_size: int = 2
    dome_batch_size: int = 3
    fov_deg: float = 95.0  # Generous overlap across views
    fp16: bool = True


@dataclass(frozen=True)
class LDIConfig:
    """Source-space two-layer LDI, context-sanitized LaMa, and grain matching (PLAN.md §3)."""

    enabled: bool = True
    lama_repo_id: str = "michaelgold/big-lama"
    lama_filename: str = "big-lama.safetensors"
    band_margin_px: int = 6  # Extra horizontal margin beyond +-Delta_max
    disp_jump_thresh: float = 0.05  # Disparity discontinuity defining LDI occlusion edges
    crop_size: int = 1024  # Batched 1K LaMa crops (never full 8K in one pass)
    crop_overlap: int = 128
    crop_batch_size: int = 4
    grain_match: bool = True
    grain_strength: float = 0.85


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration container."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    comfort: ComfortConfig = field(default_factory=ComfortConfig)
    scale: ScaleConfig = field(default_factory=ScaleConfig)
    snapping: SnappingConfig = field(default_factory=SnappingConfig)
    matting: MattingConfig = field(default_factory=MattingConfig)
    io: IOConfig = field(default_factory=IOConfig)
    da2: BaselineDepthConfig = field(default_factory=BaselineDepthConfig)
    moge2: MoGe2Config = field(default_factory=MoGe2Config)
    ldi: LDIConfig = field(default_factory=LDIConfig)
