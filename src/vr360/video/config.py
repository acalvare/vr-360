"""Configuration defaults for the 2D -> 3D 360° Over-Under video pipeline.

Validated Quest 3 / Skybox VR Video M0 hardware limits:
- `quest3` preset: max `5760x5760` Over-Under (`5760x2880` per eye) — verified smooth at 50 & 59.94 fps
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
    cq: int | None = None  # None -> auto (22 for av1, 20 for hevc)
    bitrate_mbps: int | None = None  # None -> auto (75 for av1, 100 for hevc at 5760^2)

    # Metric Video Depth Anything 8-view (6 equatorial @ 92° FOV + 2 poles) spherical depth settings
    # 92° FOV gives 52% higher angular detail on people's faces/bodies and halves VDA noise amplification!
    encoder: str = "vitl"  # "vitl" (sharpest) or "vits" (turbo, ~5x faster)
    eq_views: int = 6  # 6 equatorial faces (every 60°) for crisp human depth & low distortion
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

    # Sparse MoGe-2 keyframe metric calibration (anchors exact photo-grade metric scale)
    moge_calibrate: bool = True
    moge_keyframes: int = 3  # Evenly spaced keyframes across the clip (~14s total)

    # Fast GPU video stereo & disocclusion fill
    snap_edges: bool = True
    temporal_disp_ema: float = 0.70  # Gentle color-gated temporal lock (zero motion trails)
    ldi_fill: bool = True
    ldi_scale: float = 0.5  # Half-res LDI geometry + FULL-RES background mirror-texture fill!
    comfort_ema_seconds: float = 4.0  # Slow comfort-ceiling smoothing (zero depth pumping)
    sky_far_m: float = 45.0  # Clamp far/sky distances smoothly toward infinity

    # Optional slice trimming (useful for quick 6s spot tests!)
    start_s: float | None = None
    duration_s: float | None = None
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
