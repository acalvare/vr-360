"""Configuration defaults for the 2D -> 3D 360° Over-Under video pipeline.

Validated Quest 3 / Skybox VR Video M0 hardware limits:
- `quest3` preset: max `5760x5760` Over-Under (`5760x2880` per eye), verified smooth at 50 & 59.94 fps
  (`6144x6144` exceeds Quest 3's hardware video decoder ceiling).
- `pcvr` preset: max `7680x7680` Over-Under (`7680x3840` per eye) for RTX PCVR playback, keeping
  lower-res 6K (`6016x3008`) sources at exact native resolution unless `allow_upscale=True`.
- Codec: 10-bit AV1 (`av1_nvenc`, ~24% smaller than HEVC and verified smooth in Skybox VR) or
  10-bit HEVC (`hevc_nvenc`, Main 10 `hvc1`), preserving BT.709 color and original audio.
"""

from __future__ import annotations

from dataclasses import dataclass

VIDEO_PRESETS: dict[str, tuple[int, int]] = {
    "quest3": (5760, 2880),  # 5760x5760 Over-Under (max smooth Quest 3 Skybox decode @ 50/60fps)
    "pcvr": (7680, 3840),  # 7680x7680 Over-Under (full native 8K per eye for RTX PCVR)
}


@dataclass(frozen=True)
class VideoConfig:
    """End-to-end 3D 360° video processing & NVENC encoding settings."""

    # Target per-eye 2:1 equirectangular cap (stacked Top-Bottom -> work_width x 2*work_height)
    work_width: int = 5760
    work_height: int = 2880
    allow_upscale: bool = False
    output_suffix: str = "_TB_360.mp4"

    # Hardware NVENC encoding (10-bit BT.709)
    codec: str = "av1"  # "av1" (av1_nvenc) or "hevc" (hevc_nvenc Main 10)
    nvenc_preset: str = "p5"
    cq: int | None = None  # None -> auto (23 for av1, 20 for hevc)
    bitrate_mbps: int | None = None  # None -> auto (75 for av1, 100 for hevc at 5760^2)

    # Metric Video Depth Anything 8-view (6 equatorial @ 92° FOV, 30° yaw-shifted off stitch lines + 2 poles)
    encoder: str = "vitl"  # "vitl" (sharpest) or "vits" (turbo, ~5x faster)
    eq_views: int = 6  # 6 equatorial faces (every 60°, centered at +-90° stitch lines)
    eq_yaw_offset_deg: float = 30.0  # Places Insta360 +-90° stitch seams at face centers, not blend zones
    eq_face_size: int = 518
    pole_face_size: int = 280
    eq_fov_deg: float = 92.0
    pole_fov_deg: float = 105.0
    depth_width: int = 1440
    depth_height: int = 720
    depth_stride: int = 1  # 1 = every frame, 2 = 2x speed via midpoint temporal interpolation
    infer_len: int = 32  # Video Depth Anything temporal window length
    overlap: int = 10  # Temporal window overlap
    interp_len: int = 8  # Cosine blend length across consecutive temporal windows

    # Local-burst MoGe-2 scale-only metric calibration (time-varying a(t), b=0)
    moge_calibrate: bool = True
    moge_keyframes: int = 2  # Minimum anchors on short clips; long clips sample every moge_anchor_interval_s
    moge_anchor_interval_s: float = 25.0  # Spacing between MoGe-2 anchors on long videos
    moge_burst_frames: int = 24  # Real consecutive frames per anchor (uncontaminated VDA window)
    moge_max_slope_log_per_s: float = 0.08  # Smooth log-scale rate limit (<= ~8%/sec)

    # Video comfort & stereo rendering
    comfort_auto_phi_limit_deg: float = 40.0  # Exclude floor (-50°..-58°) from auto ceiling (P1-4)
    comfort_knee_deg: float = 1.35  # Linear down to ~1.35 m; still capped strictly at 1.90° Quest 3 ceiling
    render_mode: str = "smooth"  # "smooth" (shimmer-free continuous FG-preserving mesh warp) or "ldi" (2-layer LDI)
    smooth_fg_dilate_weight: float = 0.65  # Soft 1-px FG dilation before blur (keeps ears/poles crisp on FG)
    smooth_blur_radius: int = 3  # Gaussian blur radius at 1440x720 depth grid
    smooth_blur_sigma: float = 1.6  # Gaussian blur sigma at 1440x720 depth grid
    snap_edges: bool = True
    temporal_disp_ema: float = 0.28  # Strong motion-gated temporal disparity lock on static/slow regions
    temporal_disp_hr_ema: float = 0.24  # Full-res motion-gated temporal lock (ldi mode)
    temporal_bg_plate_ema: float = 0.10  # Temporal Layer-1 background plate update rate (ldi mode)
    snap_temporal_hysteresis: float = 1.35  # Prior bonus for previous-frame FG/BG label (ldi mode)
    ldi_fill: bool = True
    ldi_scale: float = 0.5  # Half-res LDI geometry + full-res depth-guarded mirror texture fill
    comfort_ema_seconds: float = 4.0  # Slow comfort-ceiling smoothing (zero depth pumping)
    sky_far_m: float = 50.0  # Calibrated infinity pin aligned with ComfortConfig.far_infinity_m

    # Crash-safe segmented output & telemetry (P0-3)
    segment_seconds: float = 60.0  # Checkpoint long clips (>60s) into resumable segments (0 = single fragmented file)
    write_telemetry: bool = False  # Write per-chunk JSON telemetry next to output (also enabled via CLI)

    # Optional slice trimming (useful for quick 6s spot tests)
    start_s: float | None = None
    duration_s: float | None = None
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
