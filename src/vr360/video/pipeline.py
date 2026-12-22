"""End-to-end streaming 2D -> 3D 360° video conversion pipeline."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import torch

from vr360.config import ComfortConfig
from vr360.video.config import VideoConfig
from vr360.video.depth import SphericalVideoDepthEstimator
from vr360.video.io import (
    VideoFrameReader,
    VideoFrameWriter,
    VideoInfo,
    probe_video,
    resolve_video_dimensions,
)
from vr360.video.render import VideoStereoRenderer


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
    """Stream-convert one 2:1 360° video into a 10-bit Over-Under 3D MP4 (`*_TB_360.mp4`).

    Zero temporary frame files on disk: decodes small chunks of frames into GPU/CPU buffers,
    runs 32-frame overlapping temporal depth windows, renders crisp stereoscopic ODS frames,
    and pipes 10-bit `p010le` directly to RTX 4090 NVENC (`av1_nvenc` or `hevc_nvenc`) with
    original audio copied untouched.
    """
    dev = torch.device(device)
    work_w, work_h = resolve_video_dimensions(
        info.width,
        info.height,
        max_width=config.work_width,
        max_height=config.work_height,
        allow_upscale=config.allow_upscale,
    )

    depth_estimator.reset_stream()
    renderer = VideoStereoRenderer(
        work_w,
        work_h,
        fps=info.fps,
        video_cfg=config,
        comfort_cfg=comfort_cfg,
        device=dev,
    )

    # Compute expected output frame count for progress reporting
    eff_dur = info.duration_s
    if config.start_s is not None and config.start_s > 0:
        eff_dur = max(0.0, eff_dur - config.start_s)
    if config.duration_s is not None and config.duration_s > 0:
        eff_dur = min(eff_dur, config.duration_s) if eff_dur > 0 else config.duration_s
    est_total = max(1, int(round(eff_dur * info.fps))) if eff_dur > 0 else info.frame_count

    infer_len = config.infer_len
    frame_step = config.infer_len - config.overlap
    stride = max(1, int(config.depth_stride))

    # Pending CPU raw frame queue waiting for their aligned temporal depth window to emit
    pending_raw_frames: deque[bytes] = deque()
    # Depth-stride buffer holds sampled ERP frames (at `depth_width x depth_height`) for next depth step
    depth_in_frames: list[torch.Tensor] = []
    # Track how many real output frames belong to each sampled depth keyframe
    keyframe_spans: deque[int] = deque()

    t_start = time.perf_counter()
    t_depth_total = 0.0
    t_render_total = 0.0
    frames_read = 0
    frames_written = 0
    prev_depth: torch.Tensor | None = None

    # Temporary output path so interrupted runs never leave corrupt resume files!
    tmp_out = out_path.with_suffix(".tmp.mp4")

    def _emit_depths_and_render(
        depths_k: torch.Tensor,  # [K, Hd, Wd] metric radial depth on GPU
        writer: VideoFrameWriter,
    ) -> None:
        nonlocal frames_written, prev_depth, t_render_total
        from vr360.video.io import yuv420p10le_to_rgb_f32_gpu

        t_r0 = time.perf_counter()
        k_len = int(depths_k.shape[0])
        for ki in range(k_len):
            d_cur = depths_k[ki]
            span = keyframe_spans.popleft() if keyframe_spans else 1
            for s_idx in range(span):
                if not pending_raw_frames:
                    break
                raw_buf = pending_raw_frames.popleft()
                rgb_hr = yuv420p10le_to_rgb_f32_gpu(raw_buf, work_h, work_w, device=dev)
                if span == 1 or prev_depth is None or s_idx == span - 1:
                    d_use = d_cur
                else:
                    # Smooth harmonic midpoint depth blend in disparity space for intermediate frames!
                    alpha = float(s_idx + 1) / float(span)
                    disp_prev = torch.where(torch.isinf(prev_depth), torch.zeros_like(prev_depth), 1.0 / prev_depth.clamp_min(0.20))
                    disp_cur = torch.where(torch.isinf(d_cur), torch.zeros_like(d_cur), 1.0 / d_cur.clamp_min(0.20))
                    disp_mid = (1.0 - alpha) * disp_prev + alpha * disp_cur
                    d_use = torch.where(disp_mid <= 1e-4, torch.full_like(disp_mid, float("inf")), 1.0 / disp_mid.clamp_min(1e-5))
                left_rgb, right_rgb = renderer.render_frame(rgb_hr, d_use)
                writer.write_eye_pair(left_rgb, right_rgb)
                frames_written += 1
                del rgb_hr, left_rgb, right_rgb
            prev_depth = d_cur
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_render_total += time.perf_counter() - t_r0

    with (
        VideoFrameReader(
            info.path,
            target_width=work_w,
            target_height=work_h,
            start_s=config.start_s,
            duration_s=config.duration_s,
            hwaccel=(dev.type == "cuda"),
            ffmpeg_path=config.ffmpeg_path,
        ) as reader,
        VideoFrameWriter(
            tmp_out,
            eye_width=work_w,
            eye_height=work_h,
            fps_str=info.fps_str,
            codec=config.codec,
            nvenc_preset=config.nvenc_preset,
            cq=config.cq,
            bitrate_mbps=config.bitrate_mbps,
            audio_source_path=info.path if info.has_audio else None,
            start_s=config.start_s,
            duration_s=config.duration_s,
            ffmpeg_path=config.ffmpeg_path,
        ) as writer,
    ):
        from vr360.video.io import yuv420p10le_to_rgb_f32_gpu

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

            # Sample every `stride`-th frame for temporal video depth (always sample frame 0!)
            if frames_read == 1 or since_last_kf >= stride:
                rgb_gpu = yuv420p10le_to_rgb_f32_gpu(raw, work_h, work_w, device=dev)
                # Downscale to compact ERP size for fast cubemap face projection (1440x720)
                rgb_small = torch.nn.functional.interpolate(
                    rgb_gpu.unsqueeze(0),
                    size=(config.depth_height, config.depth_width),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
                depth_in_frames.append(rgb_small.cpu())
                keyframe_spans.append(since_last_kf)
                since_last_kf = 0
                del rgb_gpu, rgb_small

            needed = infer_len if is_first_window else frame_step
            if len(depth_in_frames) >= needed:
                batch_gpu = torch.stack(depth_in_frames[:needed], dim=0).to(dev)
                depth_in_frames = depth_in_frames[needed:]
                t_d0 = time.perf_counter()
                depths_out = depth_estimator.process_window_step(batch_gpu, is_final=False)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t_depth_total += time.perf_counter() - t_d0
                del batch_gpu
                is_first_window = False

                _emit_depths_and_render(depths_out, writer)
                del depths_out

                now = time.perf_counter()
                if now - last_log_t >= 5.0:
                    fps_eff = frames_written / max(now - t_start, 1e-3)
                    echo(
                        f"    progress: {frames_written}/{est_total} frames "
                        f"({fps_eff:.2f} fps | depth={t_depth_total:.1f}s render+enc={t_render_total:.1f}s)"
                    )
                    last_log_t = now

        # Flush any trailing frames after last keyframe
        if since_last_kf > 0 and pending_raw_frames:
            rgb_gpu = yuv420p10le_to_rgb_f32_gpu(pending_raw_frames[-1], work_h, work_w, device=dev)
            rgb_small = torch.nn.functional.interpolate(
                rgb_gpu.unsqueeze(0),
                size=(config.depth_height, config.depth_width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
            depth_in_frames.append(rgb_small.cpu())
            keyframe_spans.append(since_last_kf)
            del rgb_gpu, rgb_small

        # Final depth window flush (drains held overlap tail + remaining frames!)
        t_d0 = time.perf_counter()
        if depth_in_frames:
            batch_gpu = torch.stack(depth_in_frames, dim=0).to(dev)
            depth_in_frames.clear()
        else:
            batch_gpu = torch.empty((0, 3, config.depth_height, config.depth_width), device=dev)
        depths_final = depth_estimator.process_window_step(batch_gpu, is_final=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_depth_total += time.perf_counter() - t_d0
        del batch_gpu

        if depths_final.shape[0] > 0:
            _emit_depths_and_render(depths_final, writer)
        del depths_final

    tmp_out.replace(out_path)
    total_s = time.perf_counter() - t_start
    out_info = probe_video(out_path, ffprobe_path=config.ffprobe_path)
    out_mb = out_path.stat().st_size / (1024 * 1024)

    return {
        "input": str(info.path),
        "output": str(out_path),
        "work_eye_resolution": [work_w, work_h],
        "output_resolution": [out_info.width, out_info.height],
        "fps": round(out_info.fps, 3),
        "codec": out_info.codec_name,
        "pix_fmt": out_info.pix_fmt,
        "has_audio": out_info.has_audio,
        "frames_written": frames_written,
        "output_mb": round(out_mb, 2),
        "total_s": round(total_s, 2),
        "depth_s": round(t_depth_total, 2),
        "render_encode_s": round(t_render_total, 2),
        "effective_fps": round(frames_written / max(total_s, 1e-3), 2),
    }
