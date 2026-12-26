"""Streaming 10-bit BT.709 GPU video I/O using hardware NVDEC/NVENC ffmpeg pipes.

Zero intermediate PNG files on disk:
- Decodes arbitrary-length 360° clips as exact 10-bit `yuv420p10le` chunks into GPU float32 RGB.
- Encodes Over-Under stereoscopic frames as exact GPU-converted 10-bit `p010le` piped straight
  into RTX 4090 `av1_nvenc` or `hevc_nvenc` (`Main 10`, `hvc1`), copying original audio untouched
  and preserving `BT.709` color signaling.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_DEFAULT_FFMPEG_CANDIDATES = (
    Path.home() / ".local" / "bin" / "ffmpeg",
    Path("/usr/bin/ffmpeg"),
    Path("/usr/local/bin/ffmpeg"),
)

_DEFAULT_FFPROBE_CANDIDATES = (
    Path.home() / ".local" / "bin" / "ffprobe",
    Path("/usr/bin/ffprobe"),
    Path("/usr/local/bin/ffprobe"),
)

_VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv")
_STEREO_VIDEO_SUFFIXES = ("_tb_360", "_360_tb", "_3dv")


@dataclass(frozen=True)
class VideoInfo:
    """Metadata probed from an input equirectangular 360° video."""

    path: Path
    width: int
    height: int
    fps_str: str
    fps: float
    frame_count: int
    duration_s: float
    codec_name: str
    pix_fmt: str
    has_audio: bool
    color_space: str
    color_primaries: str
    color_transfer: str
    color_range: str = "tv"
    avg_fps: float = 0.0
    is_vfr: bool = False


def find_ffmpeg(explicit_path: str | None = None) -> str:
    """Locate the ffmpeg binary (preferring user-space NVENC build in ~/.local/bin)."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return str(p)
        raise FileNotFoundError(f"Configured ffmpeg not found: {explicit_path}")
    for candidate in _DEFAULT_FFMPEG_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    which = shutil.which("ffmpeg")
    if which:
        return which
    raise FileNotFoundError("ffmpeg executable not found in ~/.local/bin or PATH")


def find_ffprobe(explicit_path: str | None = None) -> str:
    """Locate the ffprobe binary (preferring user-space build in ~/.local/bin)."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return str(p)
        raise FileNotFoundError(f"Configured ffprobe not found: {explicit_path}")
    for candidate in _DEFAULT_FFPROBE_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    which = shutil.which("ffprobe")
    if which:
        return which
    raise FileNotFoundError("ffprobe executable not found in ~/.local/bin or PATH")


def probe_video(path: str | Path, *, ffprobe_path: str | None = None) -> VideoInfo:
    """Probe video stream dimensions, framerate, color space, and audio presence via ffprobe."""
    path = Path(path)
    exe = find_ffprobe(ffprobe_path)
    cmd = [
        exe,
        "-hide_banner",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)

    v_stream: dict[str, Any] | None = None
    has_audio = False
    for st in data.get("streams", []):
        if st.get("codec_type") == "video" and v_stream is None:
            v_stream = st
        elif st.get("codec_type") == "audio":
            has_audio = True

    if v_stream is None:
        raise ValueError(f"No video stream found in {path}")

    width = int(v_stream["width"])
    height = int(v_stream["height"])
    r_fps_str = str(v_stream.get("r_frame_rate") or "0/1")
    avg_fps_str = str(v_stream.get("avg_frame_rate") or "0/1")

    def _safe_frac(s: str) -> tuple[str, float]:
        try:
            f = Fraction(s)
            if f > 0:
                return s, float(f)
        except (ValueError, ZeroDivisionError):
            pass
        return "", 0.0

    r_str, r_fps = _safe_frac(r_fps_str)
    a_str, a_fps = _safe_frac(avg_fps_str)
    # Only fall back to avg_frame_rate if r_frame_rate is missing or a bogus VFR timebase (>240 fps)
    is_vfr = bool(r_fps > 0 and a_fps > 0 and (r_fps > 240.0 or (abs(r_fps - a_fps) / max(a_fps, 1e-3) > 0.05 and r_fps > 120.0)))
    if is_vfr:
        fps_str, fps = a_str, a_fps
    elif r_fps > 0:
        fps_str, fps = r_str, r_fps
    elif a_fps > 0:
        fps_str, fps = a_str, a_fps
    else:
        fps_str, fps = "30/1", 30.0

    fmt = data.get("format", {})
    duration_s = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = v_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        frame_count = int(nb_frames_raw)
    else:
        frame_count = max(1, int(round(duration_s * fps))) if duration_s > 0 else 0

    color_transfer = str(v_stream.get("color_transfer", "bt709") or "bt709").lower()
    color_range = str(v_stream.get("color_range", "tv") or "tv").lower()

    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps_str=fps_str,
        fps=fps,
        frame_count=frame_count,
        duration_s=duration_s,
        codec_name=str(v_stream.get("codec_name", "")),
        pix_fmt=str(v_stream.get("pix_fmt", "")),
        has_audio=has_audio,
        color_space=str(v_stream.get("color_space", "bt709") or "bt709"),
        color_primaries=str(v_stream.get("color_primaries", "bt709") or "bt709"),
        color_transfer=color_transfer,
        color_range=color_range,
        avg_fps=a_fps if a_fps > 0 else fps,
        is_vfr=is_vfr,
    )


def validate_video_color_profile(info: VideoInfo) -> None:
    """Fail loudly on unsupported HDR/log transfer profiles rather than mis-tagging as BT.709."""
    trc = info.color_transfer.lower()
    if trc in ("smpte2084", "arib-std-b67"):
        raise ValueError(
            f"Unsupported HDR transfer ({info.color_transfer}) in {info.path.name}. "
            "Export as SDR BT.709 (Rec.709) from Insta360 Studio first."
        )


def resolve_video_dimensions(
    src_w: int,
    src_h: int,
    *,
    max_width: int,
    max_height: int,
    allow_upscale: bool = False,
) -> tuple[int, int]:
    """Choose working 2:1 per-eye (width, height) cleanly divisible by 16/8 without upscaling native."""
    if max_width != 2 * max_height:
        raise ValueError(f"Target per-eye video dimensions must be 2:1, got {max_width}x{max_height}")
    if allow_upscale or src_w >= max_width:
        w = max(512, (max_width // 16) * 16)
        return w, w // 2
    w = max(512, (src_w // 16) * 16)
    return w, w // 2


def discover_erp_videos(
    input_dir: Path,
    *,
    recursive: bool = True,
    ffprobe_path: str | None = None,
) -> tuple[list[VideoInfo], list[tuple[Path, str]]]:
    """Discover valid 2:1 equirectangular videos and cleanly report skipped files (.insv, flat, stereo)."""
    it = input_dir.rglob("*") if recursive else input_dir.iterdir()
    all_files = sorted(p for p in it if p.is_file() and ":Zone.Identifier" not in p.name)
    candidates = [p for p in all_files if p.suffix.lower() in _VIDEO_EXTENSIONS]
    insv_files = [p for p in all_files if p.suffix.lower() == ".insv"]

    valid: list[VideoInfo] = []
    skipped: list[tuple[Path, str]] = [
        (p, "raw Insta360 .insv file (export as 2:1 stitched MP4 in Insta360 Studio first)")
        for p in insv_files
    ]
    for p in candidates:
        stem_low = p.stem.lower()
        if any(stem_low.endswith(suf) for suf in _STEREO_VIDEO_SUFFIXES):
            skipped.append((p, "already a stereo 360° output"))
            continue
        try:
            info = probe_video(p, ffprobe_path=ffprobe_path)
        except Exception as exc:
            skipped.append((p, f"unreadable video ({exc})"))
            continue
        aspect = info.width / float(max(info.height, 1))
        if abs(aspect - 2.0) > 0.02:
            skipped.append((p, f"not 2:1 360° equirectangular ({info.width}x{info.height})"))
            continue
        valid.append(info)
    return valid, skipped


def yuv420p10le_to_rgb_f32_gpu(
    raw_bytes: bytes,
    height: int,
    width: int,
    *,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Convert one 10-bit BT.709 limited-range `yuv420p10le` frame buffer to [3, H, W] float32 RGB in [0, 1]."""
    y_elems = height * width
    uv_h, uv_w = height // 2, width // 2
    uv_elems = uv_h * uv_w
    expected = (y_elems + 2 * uv_elems) * 2
    if len(raw_bytes) != expected:
        raise ValueError(f"Expected {expected} bytes for yuv420p10le {width}x{height}, got {len(raw_bytes)}")

    # Transfer compact uint16 to GPU FIRST, then cast to float32 on GPU (avoids 100 MB CPU cast!)
    buf_u16 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint16).to(device=device)
    buf = buf_u16.to(torch.float32)
    y_u16 = buf[:y_elems].reshape(height, width)
    u_u16 = buf[y_elems : y_elems + uv_elems].reshape(uv_h, uv_w)
    v_u16 = buf[y_elems + uv_elems :].reshape(uv_h, uv_w)

    # Upsample chromaplanes smoothly to full resolution
    uv = torch.stack((u_u16, v_u16), dim=0).unsqueeze(0)  # [1, 2, H/2, W/2]
    uv_up = F.interpolate(uv, size=(height, width), mode="bilinear", align_corners=False).squeeze(0)

    # BT.709 10-bit limited (TV) range: Y in [64, 940] (span 876), Cb/Cr in [64, 960] (center 512, span 896)
    y_n = (y_u16 - 64.0) / 876.0
    cb_n = (uv_up[0] - 512.0) / 896.0
    cr_n = (uv_up[1] - 512.0) / 896.0

    # Exact ITU-R BT.709 matrix (Kr = 0.2126, Kb = 0.0722)
    r = y_n + 1.5748 * cr_n
    g = y_n - 0.18732427 * cb_n - 0.46812427 * cr_n
    b = y_n + 1.8556 * cb_n

    return torch.stack((r, g, b), dim=0).clamp_(0.0, 1.0)


def rgb_f32_to_p010le_gpu(
    top_rgb: torch.Tensor,  # [3, H, W] float32 in [0, 1] (Left eye)
    bot_rgb: torch.Tensor,  # [3, H, W] float32 in [0, 1] (Right eye)
) -> bytes:
    """Convert stacked Top+Bottom [3, H, W] float32 RGB tensors on GPU directly into 10-bit BT.709 `p010le` bytes."""
    if top_rgb.shape != bot_rgb.shape:
        raise ValueError(f"Top/Bottom eye shape mismatch: {tuple(top_rgb.shape)} vs {tuple(bot_rgb.shape)}")

    _, h, w = top_rgb.shape
    tb_h = 2 * h
    out_y = np.empty((tb_h, w), dtype="<u2")
    out_uv = np.empty((tb_h // 2, w), dtype="<u2")  # Interleaved U, V per half-row (w uint16s = w/2 pairs)

    # Process top eye and bottom eye sequentially to keep peak VRAM tiny even at 8K PCVR (`7680x7680`)!
    for eye_idx, eye in enumerate((top_rgb, bot_rgb)):
        r = eye[0].clamp(0.0, 1.0)
        g = eye[1].clamp(0.0, 1.0)
        b = eye[2].clamp(0.0, 1.0)

        # ITU-R BT.709 RGB -> limited-range 10-bit YCbCr, then left-shifted 6 bits for P010LE MSB alignment!
        y_n = 0.2126 * r + 0.7152 * g + 0.0722 * b
        y_10 = torch.round(64.0 + 876.0 * y_n).clamp(0.0, 1023.0).to(torch.int32)
        y_p010 = (y_10 << 6).to(torch.uint16).cpu().numpy()

        # 2x2 box average RGB before chroma subsampling (clean, alias-free 4:2:0)
        rgb_sub = F.avg_pool2d(eye.clamp(0.0, 1.0).unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
        rs, gs, bs = rgb_sub[0], rgb_sub[1], rgb_sub[2]
        ys = 0.2126 * rs + 0.7152 * gs + 0.0722 * bs
        cb_n = (bs - ys) / 1.8556
        cr_n = (rs - ys) / 1.5748

        u_10 = torch.round(512.0 + 896.0 * cb_n).clamp(0.0, 1023.0).to(torch.int32)
        v_10 = torch.round(512.0 + 896.0 * cr_n).clamp(0.0, 1023.0).to(torch.int32)
        uv_p010 = torch.stack((u_10 << 6, v_10 << 6), dim=-1).reshape(h // 2, w).to(torch.uint16).cpu().numpy()

        y0 = eye_idx * h
        uv0 = eye_idx * (h // 2)
        out_y[y0 : y0 + h, :] = y_p010
        out_uv[uv0 : uv0 + (h // 2), :] = uv_p010

    return out_y.tobytes() + out_uv.tobytes()


class VideoFrameReader:
    """Streaming 10-bit `yuv420p10le` hardware-accelerated video decoder via ffmpeg stdout pipe."""

    def __init__(
        self,
        video_path: Path,
        *,
        target_width: int,
        target_height: int,
        start_s: float | None = None,
        duration_s: float | None = None,
        fps_str: str | None = None,
        in_color_range: str | None = None,
        hwaccel: bool = True,
        ffmpeg_path: str | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        self.width = int(target_width)
        self.height = int(target_height)
        self.start_s = start_s
        self.duration_s = duration_s
        self.fps_str = fps_str
        self.in_color_range = in_color_range
        self.hwaccel = hwaccel
        self.ffmpeg_exe = find_ffmpeg(ffmpeg_path)
        self.frame_bytes = (self.width * self.height + 2 * (self.width // 2) * (self.height // 2)) * 2
        self._proc: subprocess.Popen[bytes] | None = None
        self._hit_eof: bool = False

    def __enter__(self) -> VideoFrameReader:
        cmd: list[str] = [self.ffmpeg_exe, "-hide_banner", "-loglevel", "error"]
        if self.hwaccel:
            cmd.extend(["-hwaccel", "cuda"])
        if self.start_s is not None and self.start_s > 0:
            cmd.extend(["-ss", f"{self.start_s:.6f}"])
        cmd.extend(["-i", str(self.video_path)])
        if self.duration_s is not None and self.duration_s > 0:
            cmd.extend(["-t", f"{self.duration_s:.6f}"])
        scale_filter = f"scale={self.width}:{self.height}:flags=bilinear:out_range=tv"
        if self.in_color_range in ("pc", "jpeg", "full"):
            scale_filter = f"scale={self.width}:{self.height}:flags=bilinear:in_range=full:out_range=tv"
        if self.fps_str:
            cmd.extend(["-fps_mode", "cfr", "-r", self.fps_str])
        cmd.extend(
            [
                "-vf",
                scale_filter,
                "-pix_fmt",
                "yuv420p10le",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def read_frame_raw(self) -> bytes | None:
        """Read one raw `yuv420p10le` frame buffer, or None at EOF."""
        assert self._proc is not None and self._proc.stdout is not None
        chunks: list[bytes] = []
        rem = self.frame_bytes
        while rem > 0:
            chunk = self._proc.stdout.read(rem)
            if not chunk:
                break
            chunks.append(chunk)
            rem -= len(chunk)
        if not chunks:
            self._hit_eof = True
            return None
        buf = b"".join(chunks)
        if len(buf) < self.frame_bytes:
            self._hit_eof = True
            return None
        return buf

    def read_frame_gpu(self, device: torch.device | str = "cuda") -> torch.Tensor | None:
        """Read one decoded frame directly as [3, H, W] float32 RGB in [0, 1] on `device`."""
        raw = self.read_frame_raw()
        if raw is None:
            return None
        return yuv420p10le_to_rgb_f32_gpu(raw, self.height, self.width, device=device)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdout is not None:
                self._proc.stdout.close()
            if not self._hit_eof and self._proc.poll() is None:
                self._proc.terminate()
            self._proc.wait(timeout=10)
            if exc_type is None and self._hit_eof and self._proc.returncode not in (0, None):
                stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
                if stderr.strip():
                    raise RuntimeError(f"ffmpeg decode failed ({self._proc.returncode}): {stderr.strip()}")
        finally:
            if self._proc.poll() is None:
                self._proc.kill()
            if self._proc.stderr is not None:
                self._proc.stderr.close()
            self._proc = None


class VideoFrameWriter:
    """Streaming 10-bit `p010le` Over-Under NVENC (`av1_nvenc` / `hevc_nvenc`) encoder via ffmpeg stdin pipe."""

    def __init__(
        self,
        out_path: Path,
        *,
        eye_width: int,
        eye_height: int,
        fps_str: str,
        codec: str = "av1",
        nvenc_preset: str = "p5",
        cq: int | None = None,
        bitrate_mbps: int | None = None,
        audio_source_path: Path | None = None,
        start_s: float | None = None,
        duration_s: float | None = None,
        fragmented: bool = False,
        ffmpeg_path: str | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.eye_width = int(eye_width)
        self.eye_height = int(eye_height)
        self.tb_height = 2 * self.eye_height
        self.fps_str = fps_str
        self.codec = codec.lower()
        self.nvenc_preset = nvenc_preset
        self.cq = cq
        self.bitrate_mbps = bitrate_mbps
        self.audio_source_path = audio_source_path
        self.start_s = start_s
        self.duration_s = duration_s
        self.fragmented = bool(fragmented)
        self.ffmpeg_exe = find_ffmpeg(ffmpeg_path)
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_q: queue.Queue[bytes | None] | None = None
        self._writer_thread: threading.Thread | None = None
        self._writer_err: BaseException | None = None

    def __enter__(self) -> VideoFrameWriter:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        # Scale default target bitrate gently with pixel area relative to 5760^2
        area_scale = (self.eye_width * self.tb_height) / float(5760 * 5760)
        if self.codec == "av1":
            v_codec = "av1_nvenc"
            cq = 23 if self.cq is None else self.cq
            br = max(25, int(round((75 if self.bitrate_mbps is None else self.bitrate_mbps) * area_scale)))
            codec_args = [
                "-c:v",
                v_codec,
                "-preset",
                self.nvenc_preset,
                "-pix_fmt",
                "p010le",
                "-rc",
                "vbr",
                "-cq",
                str(cq),
                "-b:v",
                f"{br}M",
                "-maxrate",
                f"{int(round(br * 1.45))}M",
                "-bufsize",
                f"{int(round(br * 2.0))}M",
            ]
        elif self.codec == "hevc":
            v_codec = "hevc_nvenc"
            cq = 20 if self.cq is None else self.cq
            br = max(30, int(round((100 if self.bitrate_mbps is None else self.bitrate_mbps) * area_scale)))
            codec_args = [
                "-c:v",
                v_codec,
                "-preset",
                self.nvenc_preset,
                "-profile:v",
                "main10",
                "-pix_fmt",
                "p010le",
                "-rc",
                "vbr",
                "-cq",
                str(cq),
                "-b:v",
                f"{br}M",
                "-maxrate",
                f"{int(round(br * 1.45))}M",
                "-bufsize",
                f"{int(round(br * 2.0))}M",
                "-tag:v",
                "hvc1",
            ]
        else:
            raise ValueError(f"Unsupported video codec {self.codec!r}; expected 'av1' or 'hevc'")

        cmd: list[str] = [
            self.ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "p010le",
            "-s:v",
            f"{self.eye_width}x{self.tb_height}",
            "-r",
            self.fps_str,
            "-i",
            "-",
        ]
        if self.audio_source_path is not None:
            if self.start_s is not None and self.start_s > 0:
                cmd.extend(["-ss", f"{self.start_s:.6f}"])
            cmd.extend(["-i", str(self.audio_source_path)])
            if self.duration_s is not None and self.duration_s > 0:
                cmd.extend(["-t", f"{self.duration_s:.6f}"])
            cmd.extend(["-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-shortest"])
        else:
            cmd.extend(["-map", "0:v:0"])

        gop_frames = max(24, int(round(float(Fraction(self.fps_str)) * 2.0)))
        movflags = "+frag_keyframe+empty_moov+default_base_moof" if self.fragmented else "+faststart"
        cmd.extend(
            [
                *codec_args,
                "-g",
                str(gop_frames),
                "-color_range",
                "tv",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                "-movflags",
                movflags,
                str(self.out_path),
            ]
        )
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._write_q = queue.Queue(maxsize=4)
        self._writer_err = None

        def _drain_loop() -> None:
            assert self._proc is not None and self._proc.stdin is not None and self._write_q is not None
            try:
                while True:
                    item = self._write_q.get()
                    if item is None:
                        break
                    self._proc.stdin.write(item)
            except BaseException as exc:  # noqa: BLE001
                self._writer_err = exc

        self._writer_thread = threading.Thread(target=_drain_loop, daemon=True)
        self._writer_thread.start()
        return self

    def write_eye_pair(self, left_rgb: torch.Tensor, right_rgb: torch.Tensor) -> None:
        """Encode one Over-Under stereo frame pair asynchronously via background NVENC pipe thread."""
        if self._writer_err is not None:
            raise RuntimeError(f"Async NVENC writer failed: {self._writer_err}") from self._writer_err
        assert self._write_q is not None
        payload = rgb_f32_to_p010le_gpu(left_rgb, right_rgb)
        self._write_q.put(payload)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is None:
            return
        stderr_txt = ""
        try:
            if self._write_q is not None and self._writer_thread is not None:
                self._write_q.put(None)
                self._writer_thread.join(timeout=120)
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=120)
            if self._proc.stderr is not None:
                stderr_txt = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
            if exc_type is None:
                if self._writer_err is not None:
                    raise RuntimeError(f"Async NVENC writer failed: {self._writer_err}") from self._writer_err
                if self._proc.returncode != 0:
                    raise RuntimeError(f"ffmpeg encode failed ({self._proc.returncode}): {stderr_txt}")
        finally:
            if self._proc.poll() is None:
                self._proc.kill()
            if self._proc.stderr is not None:
                self._proc.stderr.close()
            self._proc = None
            self._write_q = None
            self._writer_thread = None


def remux_faststart_mp4(
    src_mp4: Path,
    dst_mp4: Path,
    *,
    ffmpeg_path: str | None = None,
) -> None:
    """Losslessly remux a fragmented MP4 into a standard +faststart MP4 via -c copy."""
    exe = find_ffmpeg(ffmpeg_path)
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_mp4),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True)


def concat_mp4_segments(
    segment_paths: list[Path],
    dst_mp4: Path,
    *,
    audio_source_path: Path | None = None,
    start_s: float | None = None,
    duration_s: float | None = None,
    ffmpeg_path: str | None = None,
) -> None:
    """Losslessly concatenate independent video-only segments and mux original audio with +faststart."""
    if not segment_paths:
        raise ValueError("concat_mp4_segments requires at least one segment")
    exe = find_ffmpeg(ffmpeg_path)
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    list_file = segment_paths[0].parent / "concat_list.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in segment_paths]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd: list[str] = [
        exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
    ]
    if audio_source_path is not None:
        if start_s is not None and start_s > 0:
            cmd.extend(["-ss", f"{start_s:.6f}"])
        cmd.extend(["-i", str(audio_source_path)])
        if duration_s is not None and duration_s > 0:
            cmd.extend(["-t", f"{duration_s:.6f}"])
        cmd.extend(["-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy", "-shortest"])
    else:
        cmd.extend(["-map", "0:v:0", "-c:v", "copy"])
    cmd.extend(["-movflags", "+faststart", str(dst_mp4)])
    subprocess.run(cmd, check=True)
