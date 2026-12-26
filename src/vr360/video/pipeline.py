"""End-to-end streaming 2D -> 3D 360° video conversion pipeline with local-burst MoGe-2 calibration."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from vr360.config import ComfortConfig, MoGe2Config
from vr360.depth.moge2 import _weighted_median_1d
from vr360.geometry.spherical import erp_angles
from vr360.video.config import VideoConfig
from vr360.video.depth import SphericalVideoDepthEstimator
from vr360.video.io import (
    VideoFrameReader,
    VideoFrameWriter,
    VideoInfo,
    concat_mp4_segments,
    probe_video,
    remux_faststart_mp4,
    resolve_video_dimensions,
    validate_video_color_profile,
    yuv420p10le_to_rgb_f32_gpu,
)
from vr360.video.render import VideoStereoRenderer


@dataclass(frozen=True)
class CalibrationCurve:
    """Smooth time-varying scale-only disparity calibration `disp_true(t) = a(t) * disp_vda(t)` (b = 0)."""

    times_s: tuple[float, ...]
    log_scales: tuple[float, ...]
    pearson_r: float
    max_anchor_jump_log: float

    @property
    def mean_scale(self) -> float:
        if not self.log_scales:
            return 1.0
        return math.exp(sum(self.log_scales) / float(len(self.log_scales)))

    def scale_at_times(self, query_times_s: list[float], *, device: torch.device) -> torch.Tensor:
        """Linearly interpolate `log(a(t))` at each frame timestamp and return `[T]` float32 scale tensor."""
        if not self.times_s or not self.log_scales:
            return torch.ones(len(query_times_s), device=device, dtype=torch.float32)
        if len(self.times_s) == 1:
            return torch.full((len(query_times_s),), math.exp(self.log_scales[0]), device=device, dtype=torch.float32)

        ts = self.times_s
        ls = self.log_scales
        out: list[float] = []
        for t in query_times_s:
            if t <= ts[0]:
                out.append(math.exp(ls[0]))
            elif t >= ts[-1]:
                out.append(math.exp(ls[-1]))
            else:
                # Find enclosing anchor pair
                lo = 0
                while lo + 1 < len(ts) and ts[lo + 1] < t:
                    lo += 1
                hi = min(len(ts) - 1, lo + 1)
                dt = max(1e-6, ts[hi] - ts[lo])
                w = (t - ts[lo]) / dt
                out.append(math.exp((1.0 - w) * ls[lo] + w * ls[hi]))
        return torch.tensor(out, device=device, dtype=torch.float32)


def _apply_slope_limit(times_s: list[float], log_scales: list[float], max_slope_per_s: float) -> list[float]:
    """Clamp anchor-to-anchor log-scale slope cleanly (forward-backward pass) to prevent scale pumping."""
    if len(log_scales) <= 1 or max_slope_per_s <= 0:
        return list(log_scales)
    vals = list(log_scales)
    # Forward pass
    for i in range(1, len(vals)):
        lim = max_slope_per_s * max(0.5, times_s[i] - times_s[i - 1])
        vals[i] = max(vals[i - 1] - lim, min(vals[i - 1] + lim, vals[i]))
    # Backward pass (symmetric, zero phase lag)
    for i in range(len(vals) - 2, -1, -1):
        lim = max_slope_per_s * max(0.5, times_s[i + 1] - times_s[i])
        vals[i] = max(vals[i + 1] - lim, min(vals[i + 1] + lim, vals[i]))
    return vals


@torch.inference_mode()
def calibrate_video_depth_from_moge2(
    info: VideoInfo,
    *,
    config: VideoConfig,
    depth_estimator: SphericalVideoDepthEstimator,
    device: torch.device,
    echo: Callable[[str], None] = print,
) -> CalibrationCurve:
    """Fit time-varying scale-only log-median calibration against MoGe-2 using local consecutive VDA bursts (P0-2).

    Each anchor decodes a real local burst of consecutive frames (matching streaming cold-start VDA
    temporal attention rather than mixing unrelated keyframes) and fits a spherical-area weighted
    log-median `log(d_vda) - log(d_moge)` strictly excluding sky and extreme near/far outliers.
    """
    from vr360.depth.moge2 import MoGe2DepthEstimator

    t_cal0 = time.perf_counter()
    start = float(config.start_s or 0.0)
    avail = max(0.2, info.duration_s - start)
    eff_dur = min(avail, float(config.duration_s)) if (config.duration_s and config.duration_s > 0) else avail

    # Choose anchor timestamps: 1-2 anchors on short clips, every `moge_anchor_interval_s` on long clips
    if eff_dur <= 2.5:
        n_anchors = 1
    else:
        by_interval = max(2, int(round(eff_dur / max(5.0, float(config.moge_anchor_interval_s)))) + 1)
        n_anchors = max(int(config.moge_keyframes), by_interval)
        n_anchors = min(n_anchors, 24)

    burst_n = max(4, min(int(config.moge_burst_frames), int(config.infer_len)))
    burst_dur_s = min(eff_dur * 0.85, float(burst_n) / max(1.0, info.fps))
    if n_anchors == 1:
        anchor_starts = [start + max(0.0, 0.5 * (eff_dur - burst_dur_s))]
    else:
        span_end = max(start, start + eff_dur - burst_dur_s)
        anchor_starts = [start + (span_end - start) * (i / float(n_anchors - 1)) for i in range(n_anchors)]

    moge_w = min(3840, info.width)
    moge_w = max(512, (moge_w // 16) * 16)
    moge_h = moge_w // 2
    hd, wd = config.depth_height, config.depth_width

    # 1. Run clean local consecutive VDA bursts first (before loading MoGe-2 to keep peak VRAM low!)
    burst_mid_rgb: list[torch.Tensor] = []  # CPU tensors [3, moge_h, moge_w]
    burst_mid_vda: list[torch.Tensor] = []  # CPU tensors [Hd, Wd]
    burst_mid_times: list[float] = []

    depth_estimator.set_disparity_calibration(1.0, 0.0)
    for t_b0 in anchor_starts:
        faces_per_frame: list[list[torch.Tensor]] = []
        mid_rgb_cpu: torch.Tensor | None = None
        target_mid = burst_n // 2
        with VideoFrameReader(
            info.path,
            target_width=moge_w,
            target_height=moge_h,
            start_s=t_b0,
            duration_s=max(0.25, burst_dur_s + 0.15),
            fps_str=info.fps_str,
            in_color_range=info.color_range,
            hwaccel=(device.type == "cuda"),
            ffmpeg_path=config.ffmpeg_path,
        ) as rdr:
            for fi in range(burst_n):
                frame = rdr.read_frame_gpu(device)
                if frame is None:
                    break
                faces_per_frame.append(depth_estimator.project_erp_frame_to_faces_cpu(frame))
                if fi == target_mid or mid_rgb_cpu is None:
                    mid_rgb_cpu = frame.cpu()
                del frame

        if not faces_per_frame or mid_rgb_cpu is None:
            continue
        actual_n = len(faces_per_frame)
        actual_mid = min(target_mid, actual_n - 1)
        # Stack per-face tensors: 8 x [actual_n, 3, R, R]
        n_faces = len(faces_per_frame[0])
        stacked_faces = [torch.stack([faces_per_frame[t][f] for t in range(actual_n)], dim=0) for f in range(n_faces)]
        depth_estimator.reset_stream()
        # Use raw uncalibrated merge (`sky_far_m` is not triggered in raw mode because `scale_a=1.0`,
        # so temporarily allow wide raw range via uncalibrated radial depths)
        vda_burst = depth_estimator.process_window_step(
            preprojected_faces=stacked_faces,
            frame_scales=torch.ones(actual_n, device=device, dtype=torch.float32),
            apply_far_clamp=False,
            is_final=True,
        )
        burst_mid_vda.append(vda_burst[actual_mid].cpu())
        burst_mid_rgb.append(mid_rgb_cpu)
        burst_mid_times.append(t_b0 + float(actual_mid) / max(1.0, info.fps))
        del stacked_faces, faces_per_frame, vda_burst

    depth_estimator.reset_stream()
    if not burst_mid_vda:
        return CalibrationCurve(times_s=(start,), log_scales=(0.0,), pearson_r=0.0, max_anchor_jump_log=0.0)

    # 2. Run MoGe-2 on the exact middle frame of each burst and fit scale-only weighted log-median (P2-3)
    moge = MoGe2DepthEstimator(config=MoGe2Config(), device=device)
    moge.load()

    _, phi = erp_angles(hd, wd, device=device, dtype=torch.float32)
    eq_mask = (phi.abs() < math.radians(55.0))[:, None].expand(hd, wd)
    w_sphere = torch.cos(phi).clamp_min(1e-3)[:, None].expand(hd, wd)

    anchor_times: list[float] = []
    anchor_logs: list[float] = []
    corr_list: list[float] = []

    for bi, (t_mid, rgb_cpu, vda_cpu) in enumerate(zip(burst_mid_times, burst_mid_rgb, burst_mid_vda)):
        f_hi = rgb_cpu.to(device)
        m_pred = moge.predict(f_hi, upsample_to_input=False)
        d_moge = F.interpolate(m_pred.radial_distance_m[None, None], size=(hd, wd), mode="nearest")[0, 0]
        if m_pred.sky_mask is not None:
            sky_m = F.interpolate(m_pred.sky_mask.float()[None, None], size=(hd, wd), mode="nearest")[0, 0] > 0.5
        else:
            sky_m = torch.isinf(d_moge)
        d_vda = vda_cpu.to(device)

        valid = (
            eq_mask
            & (~sky_m)
            & torch.isfinite(d_moge)
            & torch.isfinite(d_vda)
            & (d_moge > 0.45)
            & (d_moge < 35.0)
            & (d_vda > 0.45)
            & (d_vda < 180.0)
        )
        if int(valid.sum().item()) > 512:
            # Exact scale-only log-median: d_cal = d_vda / a => log(a) = log(d_vda) - log(d_moge)
            log_ratio = torch.log(d_vda[valid]) - torch.log(d_moge[valid])
            w_val = w_sphere[valid]
            log_a = float(max(math.log(0.6), min(math.log(9.0), _weighted_median_1d(log_ratio, w_val))))
            anchor_times.append(t_mid)
            anchor_logs.append(log_a)

            dv = 1.0 / d_vda[valid]
            dm = 1.0 / d_moge[valid]
            if dv.numel() > 100:
                corr_list.append(float(torch.corrcoef(torch.stack((dv, dm)))[0, 1].item()))
        del f_hi, m_pred, d_moge, d_vda

    del moge, burst_mid_rgb, burst_mid_vda
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not anchor_logs:
        return CalibrationCurve(times_s=(start,), log_scales=(0.0,), pearson_r=0.0, max_anchor_jump_log=0.0)

    raw_jumps = [abs(anchor_logs[i] - anchor_logs[i - 1]) for i in range(1, len(anchor_logs))]
    max_jump = max(raw_jumps) if raw_jumps else 0.0
    smooth_logs = _apply_slope_limit(anchor_times, anchor_logs, config.moge_max_slope_log_per_s)
    mean_corr = sum(corr_list) / float(len(corr_list)) if corr_list else 0.0
    scales_str = ", ".join(f"{math.exp(x):.2f}x" for x in smooth_logs)
    dt_cal = time.perf_counter() - t_cal0
    echo(
        f"  MoGe-2 local-burst scale calibration ({len(smooth_logs)} anchor(s) in {dt_cal:.1f}s): "
        f"a=[{scales_str}], r={mean_corr:.3f}, max_jump={max_jump:.3f}"
    )
    return CalibrationCurve(
        times_s=tuple(anchor_times),
        log_scales=tuple(smooth_logs),
        pearson_r=mean_corr,
        max_anchor_jump_log=max_jump,
    )


def _resolve_video_comfort_cfg(config: VideoConfig, comfort_cfg: ComfortConfig | None) -> ComfortConfig:
    """Apply video-specific horizon-only auto ceiling (`|phi| < 40°`) and knee unless caller customized."""
    base = comfort_cfg or ComfortConfig()
    # Keep photo ComfortConfig defaults untouched; apply video tuning when using default ComfortConfig
    phi_lim = base.auto_phi_limit_deg if base.auto_phi_limit_deg is not None else config.comfort_auto_phi_limit_deg
    knee_deg = config.comfort_knee_deg if comfort_cfg is None else base.knee_start_deg
    return ComfortConfig(
        ipd_m=base.ipd_m,
        pole_fade_start_deg=base.pole_fade_start_deg,
        pole_fade_end_deg=base.pole_fade_end_deg,
        knee_start_deg=knee_deg,
        max_shift_deg=base.max_shift_deg,
        auto_near_percentile=base.auto_near_percentile,
        auto_phi_limit_deg=phi_lim,
        rho_guard_ratio=base.rho_guard_ratio,
        far_taper_start_m=base.far_taper_start_m,
        far_infinity_m=base.far_infinity_m,
    )


def _convert_segment_stream(
    info: VideoInfo,
    seg_out_path: Path,
    *,
    work_w: int,
    work_h: int,
    seg_start_s: float | None,
    seg_duration_s: float | None,
    include_audio: bool,
    config: VideoConfig,
    depth_estimator: SphericalVideoDepthEstimator,
    cal_curve: CalibrationCurve,
    eff_comfort: ComfortConfig,
    device: torch.device,
    echo: Callable[[str], None],
    telemetry_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Stream-convert one continuous video segment into a crash-safe fragmented MP4."""
    depth_estimator.reset_stream()
    renderer = VideoStereoRenderer(
        work_w,
        work_h,
        fps=info.fps,
        video_cfg=config,
        comfort_cfg=eff_comfort,
        device=device,
    )

    eff_dur = info.duration_s
    if seg_start_s is not None and seg_start_s > 0:
        eff_dur = max(0.0, eff_dur - seg_start_s)
    if seg_duration_s is not None and seg_duration_s > 0:
        eff_dur = min(eff_dur, seg_duration_s) if eff_dur > 0 else seg_duration_s
    est_total = max(1, int(round(eff_dur * info.fps))) if eff_dur > 0 else info.frame_count
    base_t0 = float(seg_start_s or 0.0)

    infer_len = config.infer_len
    frame_step = config.infer_len - config.overlap
    stride = max(1, int(config.depth_stride))

    pending_raw_frames: deque[bytes] = deque()
    depth_in_faces: list[list[torch.Tensor]] = []  # each item = 8 x [3, R, R] fp16 CPU tensors
    keyframe_spans: deque[int] = deque()
    keyframe_times: deque[float] = deque()

    t_start = time.perf_counter()
    t_depth_total = 0.0
    t_render_total = 0.0
    frames_read = 0
    frames_written = 0
    chunk_idx = 0
    prev_depth: torch.Tensor | None = None

    def _emit_depths_and_render(
        depths_k: torch.Tensor,  # [K, Hd, Wd] calibrated metric radial depth on GPU
        writer: VideoFrameWriter,
    ) -> float:
        nonlocal frames_written, prev_depth, t_render_total
        t_r0 = time.perf_counter()
        k_len = int(depths_k.shape[0])
        for ki in range(k_len):
            d_cur = depths_k[ki]
            span = keyframe_spans.popleft() if keyframe_spans else 1
            for s_idx in range(span):
                if not pending_raw_frames:
                    break
                raw_buf = pending_raw_frames.popleft()
                rgb_hr = yuv420p10le_to_rgb_f32_gpu(raw_buf, work_h, work_w, device=device)
                if span == 1 or prev_depth is None or s_idx == span - 1:
                    d_use = d_cur
                else:
                    alpha = float(s_idx + 1) / float(span)
                    disp_prev = torch.where(
                        torch.isinf(prev_depth), torch.zeros_like(prev_depth), 1.0 / prev_depth.clamp_min(0.20)
                    )
                    disp_cur = torch.where(
                        torch.isinf(d_cur), torch.zeros_like(d_cur), 1.0 / d_cur.clamp_min(0.20)
                    )
                    disp_mid = (1.0 - alpha) * disp_prev + alpha * disp_cur
                    d_use = torch.where(
                        disp_mid <= 1e-4, torch.full_like(disp_mid, float("inf")), 1.0 / disp_mid.clamp_min(1e-5)
                    )
                left_rgb, right_rgb = renderer.render_frame(rgb_hr, d_use)
                writer.write_eye_pair(left_rgb, right_rgb)
                frames_written += 1
                del rgb_hr, left_rgb, right_rgb
            prev_depth = d_cur
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_r = time.perf_counter() - t_r0
        t_render_total += dt_r
        return dt_r

    def _run_chunk(faces_chunk: list[list[torch.Tensor]], *, is_final: bool, writer: VideoFrameWriter) -> None:
        nonlocal t_depth_total, chunk_idx
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        n_kf = len(faces_chunk)
        # Predict how many keyframes will be emitted so we compute exact per-frame scales a(t)
        is_first_call = depth_estimator._prev_face_inputs is None
        interp_len = config.interp_len
        if n_kf == 0:
            emit_k = interp_len if (is_final and depth_estimator._tail_face_depths is not None) else 0
            stacked = None
        else:
            n_faces = len(faces_chunk[0])
            stacked = [torch.stack([faces_chunk[t][f] for t in range(n_kf)], dim=0) for f in range(n_faces)]
            if is_first_call:
                emit_k = n_kf if is_final else (infer_len - interp_len)
            elif is_final:
                emit_k = interp_len + n_kf
            else:
                emit_k = frame_step

        emit_ts = [keyframe_times.popleft() for _ in range(min(emit_k, len(keyframe_times)))]
        f_scales = cal_curve.scale_at_times(emit_ts, device=device) if emit_ts else None

        t_d0 = time.perf_counter()
        depths_out = depth_estimator.process_window_step(
            preprojected_faces=stacked,
            frame_scales=f_scales,
            is_final=is_final,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_d = time.perf_counter() - t_d0
        t_depth_total += dt_d
        del stacked

        dt_r = 0.0
        if depths_out.shape[0] > 0:
            dt_r = _emit_depths_and_render(depths_out, writer)
        del depths_out

        peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        chunk_tel = {
            "chunk_idx": chunk_idx,
            "frames_written": frames_written,
            "depth_s": round(dt_d, 3),
            "render_s": round(dt_r, 3),
            "peak_vram_gb": round(peak_gb, 2),
            "comfort_ceiling_deg": round(float(renderer.current_ceiling_deg), 3),
            **depth_estimator.last_chunk_telemetry,
        }
        telemetry_chunks.append(chunk_tel)
        chunk_idx += 1

    with (
        VideoFrameReader(
            info.path,
            target_width=work_w,
            target_height=work_h,
            start_s=seg_start_s,
            duration_s=seg_duration_s,
            fps_str=info.fps_str,
            in_color_range=info.color_range,
            hwaccel=(device.type == "cuda"),
            ffmpeg_path=config.ffmpeg_path,
        ) as reader,
        VideoFrameWriter(
            seg_out_path,
            eye_width=work_w,
            eye_height=work_h,
            fps_str=info.fps_str,
            codec=config.codec,
            nvenc_preset=config.nvenc_preset,
            cq=config.cq,
            bitrate_mbps=config.bitrate_mbps,
            audio_source_path=(info.path if (include_audio and info.has_audio) else None),
            start_s=seg_start_s,
            duration_s=seg_duration_s,
            fragmented=True,
            ffmpeg_path=config.ffmpeg_path,
        ) as writer,
    ):
        is_first_window = True
        since_last_kf = 0
        last_log_t = time.perf_counter()

        while True:
            raw = reader.read_frame_raw()
            if raw is None:
                break
            pending_raw_frames.append(raw)
            frames_read += 1
            since_last_kf += 1

            if frames_read == 1 or since_last_kf >= stride:
                # Project faces directly from full-res decoded frame (P1-7!)
                rgb_gpu = yuv420p10le_to_rgb_f32_gpu(raw, work_h, work_w, device=device)
                depth_in_faces.append(depth_estimator.project_erp_frame_to_faces_cpu(rgb_gpu))
                keyframe_spans.append(since_last_kf)
                keyframe_times.append(base_t0 + float(frames_read - 1) / max(1.0, info.fps))
                since_last_kf = 0
                del rgb_gpu

            needed = infer_len if is_first_window else frame_step
            if len(depth_in_faces) >= needed:
                chunk = depth_in_faces[:needed]
                depth_in_faces = depth_in_faces[needed:]
                is_first_window = False
                _run_chunk(chunk, is_final=False, writer=writer)

                now = time.perf_counter()
                if now - last_log_t >= 5.0:
                    fps_eff = frames_written / max(now - t_start, 1e-3)
                    vram_str = f" vram={telemetry_chunks[-1]['peak_vram_gb']:.1f}GB" if telemetry_chunks else ""
                    echo(
                        f"    progress: {frames_written}/{est_total} frames "
                        f"({fps_eff:.2f} fps | depth={t_depth_total:.1f}s render+enc={t_render_total:.1f}s{vram_str})"
                    )
                    last_log_t = now

        if since_last_kf > 0 and pending_raw_frames:
            rgb_gpu = yuv420p10le_to_rgb_f32_gpu(pending_raw_frames[-1], work_h, work_w, device=device)
            depth_in_faces.append(depth_estimator.project_erp_frame_to_faces_cpu(rgb_gpu))
            keyframe_spans.append(since_last_kf)
            keyframe_times.append(base_t0 + float(frames_read - 1) / max(1.0, info.fps))
            del rgb_gpu

        _run_chunk(depth_in_faces, is_final=True, writer=writer)
        depth_in_faces.clear()

    return {
        "frames_read": frames_read,
        "frames_written": frames_written,
        "depth_s": t_depth_total,
        "render_encode_s": t_render_total,
    }


def convert_single_video(
    info: VideoInfo,
    out_path: Path,
    *,
    config: VideoConfig,
    depth_estimator: SphericalVideoDepthEstimator,
    comfort_cfg: ComfortConfig | None = None,
    device: torch.device | str = "cuda",
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Stream-convert one 2:1 360° video into a crash-safe 10-bit Over-Under 3D MP4 (`*_TB_360.mp4`)."""
    validate_video_color_profile(info)
    dev = torch.device(device)
    work_w, work_h = resolve_video_dimensions(
        info.width,
        info.height,
        max_width=config.work_width,
        max_height=config.work_height,
        allow_upscale=config.allow_upscale,
    )

    t_start = time.perf_counter()
    if config.moge_calibrate:
        cal_curve = calibrate_video_depth_from_moge2(
            info,
            config=config,
            depth_estimator=depth_estimator,
            device=dev,
            echo=echo,
        )
    else:
        cal_curve = CalibrationCurve(times_s=(0.0,), log_scales=(0.0,), pearson_r=0.0, max_anchor_jump_log=0.0)
    depth_estimator.set_disparity_calibration(cal_curve.mean_scale, 0.0)
    eff_comfort = _resolve_video_comfort_cfg(config, comfort_cfg)

    eff_start = float(config.start_s or 0.0)
    avail = max(0.0, info.duration_s - eff_start)
    eff_dur = min(avail, float(config.duration_s)) if (config.duration_s and config.duration_s > 0) else avail

    telemetry_chunks: list[dict[str, Any]] = []
    use_segments = config.segment_seconds > 0 and eff_dur > (config.segment_seconds * 1.15)

    frames_written = 0
    t_depth_total = 0.0
    t_render_total = 0.0

    if use_segments:
        # Long clip (>60s): checkpoint independent resumable segments in `<stem>.parts/` (P0-3)
        parts_dir = out_path.parent / f".{out_path.stem}_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        seg_len = float(config.segment_seconds)
        n_segs = max(1, int(math.ceil(eff_dur / seg_len)))
        seg_paths: list[Path] = []
        for si in range(n_segs):
            s_t0 = eff_start + si * seg_len
            s_dur = min(seg_len, max(0.1, eff_start + eff_dur - s_t0))
            seg_file = parts_dir / f"seg_{si:04d}.mp4"
            seg_paths.append(seg_file)
            if seg_file.exists() and seg_file.stat().st_size > 0:
                try:
                    sp = probe_video(seg_file, ffprobe_path=config.ffprobe_path)
                    if sp.frame_count > 0:
                        echo(f"  [resume] segment {si + 1}/{n_segs} already complete ({sp.frame_count} frames)")
                        frames_written += sp.frame_count
                        continue
                except Exception:
                    pass
            echo(f"  segment {si + 1}/{n_segs} (t={s_t0:.1f}s..{s_t0 + s_dur:.1f}s)...")
            seg_tmp = seg_file.with_suffix(".tmp.mp4")
            seg_stats = _convert_segment_stream(
                info,
                seg_tmp,
                work_w=work_w,
                work_h=work_h,
                seg_start_s=s_t0,
                seg_duration_s=s_dur,
                include_audio=False,
                config=config,
                depth_estimator=depth_estimator,
                cal_curve=cal_curve,
                eff_comfort=eff_comfort,
                device=dev,
                echo=echo,
                telemetry_chunks=telemetry_chunks,
            )
            seg_tmp.replace(seg_file)
            frames_written += int(seg_stats["frames_written"])
            t_depth_total += float(seg_stats["depth_s"])
            t_render_total += float(seg_stats["render_encode_s"])

        concat_mp4_segments(
            seg_paths,
            out_path,
            audio_source_path=info.path if info.has_audio else None,
            start_s=config.start_s,
            duration_s=config.duration_s,
            ffmpeg_path=config.ffmpeg_path,
        )
        # Clean up completed segment scratch files after lossless concat succeeds
        for sp in seg_paths:
            sp.unlink(missing_ok=True)
        (parts_dir / "concat_list.txt").unlink(missing_ok=True)
        try:
            parts_dir.rmdir()
        except OSError:
            pass
    else:
        # Short clip: encode to crash-safe fragmented temp MP4, then fast lossless +faststart remux
        tmp_frag = out_path.with_suffix(".frag.tmp.mp4")
        seg_stats = _convert_segment_stream(
            info,
            tmp_frag,
            work_w=work_w,
            work_h=work_h,
            seg_start_s=config.start_s,
            seg_duration_s=config.duration_s,
            include_audio=True,
            config=config,
            depth_estimator=depth_estimator,
            cal_curve=cal_curve,
            eff_comfort=eff_comfort,
            device=dev,
            echo=echo,
            telemetry_chunks=telemetry_chunks,
        )
        frames_written = int(seg_stats["frames_written"])
        t_depth_total = float(seg_stats["depth_s"])
        t_render_total = float(seg_stats["render_encode_s"])
        remux_faststart_mp4(tmp_frag, out_path, ffmpeg_path=config.ffmpeg_path)
        tmp_frag.unlink(missing_ok=True)

    total_s = time.perf_counter() - t_start
    out_info = probe_video(out_path, ffprobe_path=config.ffprobe_path)
    out_mb = out_path.stat().st_size / (1024 * 1024)

    result = {
        "input": str(info.path),
        "output": str(out_path),
        "src_resolution": [info.width, info.height],
        "out_resolution": [out_info.width, out_info.height],
        "codec": out_info.codec_name,
        "pix_fmt": out_info.pix_fmt,
        "fps": round(out_info.fps, 3),
        "has_audio": out_info.has_audio,
        "frames_written": frames_written,
        "output_mb": round(out_mb, 2),
        "moge_calibration": {
            "times_s": [round(t, 2) for t in cal_curve.times_s],
            "scales_a": [round(math.exp(x), 4) for x in cal_curve.log_scales],
            "mean_a": round(cal_curve.mean_scale, 4),
            "b": 0.0,
            "pearson_r": round(cal_curve.pearson_r, 4),
            "max_anchor_jump_log": round(cal_curve.max_anchor_jump_log, 4),
        },
        "comfort": {
            "auto_phi_limit_deg": eff_comfort.auto_phi_limit_deg,
            "knee_start_deg": eff_comfort.knee_start_deg,
            "max_shift_deg": eff_comfort.max_shift_deg,
        },
        "depth_s": round(t_depth_total, 2),
        "render_encode_s": round(t_render_total, 2),
        "total_s": round(total_s, 2),
        "effective_fps": round(frames_written / max(total_s, 1e-3), 2),
        "chunks": telemetry_chunks,
    }
    if config.write_telemetry:
        tel_path = out_path.with_name(f"{out_path.stem}_telemetry.json")
        tel_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
