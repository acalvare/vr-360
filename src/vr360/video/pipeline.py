"""End-to-end streaming 2D -> 3D 360° video conversion pipeline with MoGe-2 keyframe calibration."""

from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from vr360.config import ComfortConfig, MoGe2Config
from vr360.geometry.spherical import erp_angles
from vr360.video.config import VideoConfig
from vr360.video.depth import SphericalVideoDepthEstimator
from vr360.video.io import (
    VideoFrameReader,
    VideoFrameWriter,
    VideoInfo,
    probe_video,
    resolve_video_dimensions,
    yuv420p10le_to_rgb_f32_gpu,
)
from vr360.video.render import VideoStereoRenderer


@torch.inference_mode()
def calibrate_video_depth_from_moge2(
    info: VideoInfo,
    *,
    config: VideoConfig,
    depth_estimator: SphericalVideoDepthEstimator,
    device: torch.device,
    echo: Callable[[str], None] = print,
) -> tuple[float, float, float]:
    """Fit a clip-locked affine disparity calibration (`disp_true = a * disp_vda + b`) against MoGe-2 keyframes.

    `Metric-Video-Depth-Anything` assumes a standard ~58° camera lens (`f=470px`), so wide 115°
    cubemap faces underestimate disparity by ~3-6x. Fitting `(a, b)` once across 3 sparse
    keyframes (~3s total) restores exact MoGe-2 photo-grade 3D stereo depth while preserving
    100% of Video Depth Anything's temporal stability!
    """
    from vr360.depth.moge2 import MoGe2DepthEstimator

    t_cal0 = time.perf_counter()
    start = float(config.start_s or 0.0)
    avail = max(0.2, info.duration_s - start)
    eff_dur = min(avail, float(config.duration_s)) if (config.duration_s and config.duration_s > 0) else avail

    n_kf = max(1, int(config.moge_keyframes))
    if n_kf == 1:
        fracs = [0.5]
    else:
        fracs = [0.15 + 0.70 * (i / float(n_kf - 1)) for i in range(n_kf)]
    kf_times = [start + eff_dur * fr for fr in fracs]

    # Sample keyframes at 3840x1920 (fast MoGe-2 resolution) -> also downsample to depth_width x depth_height
    kf_hi_list: list[torch.Tensor] = []
    kf_lr_list: list[torch.Tensor] = []
    moge_w = min(3840, info.width)
    moge_w = max(512, (moge_w // 16) * 16)
    moge_h = moge_w // 2

    for ts in kf_times:
        with VideoFrameReader(
            info.path,
            target_width=moge_w,
            target_height=moge_h,
            start_s=ts,
            duration_s=0.1,
            hwaccel=(device.type == "cuda"),
            ffmpeg_path=config.ffmpeg_path,
        ) as r:
            frame = r.read_frame_gpu(device)
        if frame is not None:
            kf_hi_list.append(frame)
            kf_lr = F.interpolate(
                frame.unsqueeze(0),
                size=(config.depth_height, config.depth_width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
            kf_lr_list.append(kf_lr)

    if not kf_hi_list:
        return 1.0, 0.0, 0.0

    # 1. Run raw uncalibrated Video Depth Anything on the sampled keyframes
    depth_estimator.set_disparity_calibration(1.0, 0.0)
    depth_estimator.reset_stream()
    vda_depths = depth_estimator.process_window_step(torch.stack(kf_lr_list, dim=0), is_final=True)  # [K, Hd, Wd]

    # 2. Run MoGe-2 metric depth on those exact keyframes, then immediately free MoGe-2 VRAM!
    moge = MoGe2DepthEstimator(config=MoGe2Config(), device=device)
    moge.load()

    hd, wd = config.depth_height, config.depth_width
    _, phi = erp_angles(hd, wd, device=device, dtype=torch.float32)
    eq_mask = (phi.abs() < math.radians(55.0))[:, None].expand(hd, wd)

    dv_all: list[torch.Tensor] = []
    dm_all: list[torch.Tensor] = []
    for ki, f_hi in enumerate(kf_hi_list):
        m_pred = moge.predict(f_hi, upsample_to_input=False)
        d_moge = F.interpolate(m_pred.radial_distance_m[None, None], size=(hd, wd), mode="nearest")[0, 0]
        if m_pred.sky_mask is not None:
            sky_m = F.interpolate(m_pred.sky_mask.float()[None, None], size=(hd, wd), mode="nearest")[0, 0] > 0.5
        else:
            sky_m = torch.isinf(d_moge)
        d_vda = vda_depths[ki]

        valid = (
            eq_mask
            & (~sky_m)
            & torch.isfinite(d_moge)
            & torch.isfinite(d_vda)
            & (d_moge > 0.40)
            & (d_moge < 35.0)
            & (d_vda > 0.40)
            & (d_vda < config.sky_far_m)
        )
        if int(valid.sum().item()) > 512:
            dv_all.append(1.0 / d_vda[valid])
            dm_all.append(1.0 / d_moge[valid])

    del moge, kf_hi_list, kf_lr_list, vda_depths
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not dv_all:
        return 1.0, 0.0, 0.0

    dv = torch.cat(dv_all, dim=0)
    dm = torch.cat(dm_all, dim=0)
    # Subsample up to 200k points for instantaneous robust IRLS (Huber) affine fit
    if dv.numel() > 200_000:
        step = dv.numel() // 200_000
        dv = dv[::step]
        dm = dm[::step]

    x_mat = torch.stack((dv, torch.ones_like(dv)), dim=1)
    sol = torch.linalg.lstsq(x_mat, dm).solution
    # 2 Huber IRLS passes so rare sky/edge outliers never pull the slope
    for _ in range(2):
        resid = (x_mat @ sol - dm).abs()
        delta_h = torch.quantile(resid, 0.75).clamp_min(0.02)
        w = torch.where(resid <= delta_h, torch.ones_like(resid), delta_h / resid.clamp_min(1e-6))
        sw = torch.sqrt(w)
        sol = torch.linalg.lstsq(x_mat * sw[:, None], dm * sw).solution

    a_disp = float(max(0.8, min(9.0, float(sol[0].item()))))
    b_disp = float(max(-0.20, min(0.10, float(sol[1].item()))))
    corr = float(torch.corrcoef(torch.stack((dv, dm)))[0, 1].item()) if dv.numel() > 10 else 0.0
    dt_cal = time.perf_counter() - t_cal0
    echo(f"  MoGe-2 metric calibration ({len(kf_times)} keyframes in {dt_cal:.1f}s): a={a_disp:.2f}x, b={b_disp:+.3f}, r={corr:.3f}")
    return a_disp, b_disp, corr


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
    """Stream-convert one 2:1 360° video into a 10-bit Over-Under 3D MP4 (`*_TB_360.mp4`)."""
    dev = torch.device(device)
    work_w, work_h = resolve_video_dimensions(
        info.width,
        info.height,
        max_width=config.work_width,
        max_height=config.work_height,
        allow_upscale=config.allow_upscale,
    )

    t_start = time.perf_counter()
    cal_a, cal_b, cal_r = 1.0, 0.0, 0.0
    if config.moge_calibrate:
        cal_a, cal_b, cal_r = calibrate_video_depth_from_moge2(
            info,
            config=config,
            depth_estimator=depth_estimator,
            device=dev,
            echo=echo,
        )
    depth_estimator.set_disparity_calibration(cal_a, cal_b)
    depth_estimator.reset_stream()

    renderer = VideoStereoRenderer(
        work_w,
        work_h,
        fps=info.fps,
        video_cfg=config,
        comfort_cfg=comfort_cfg,
        device=dev,
    )

    eff_dur = info.duration_s
    if config.start_s is not None and config.start_s > 0:
        eff_dur = max(0.0, eff_dur - config.start_s)
    if config.duration_s is not None and config.duration_s > 0:
        eff_dur = min(eff_dur, config.duration_s) if eff_dur > 0 else config.duration_s
    est_total = max(1, int(round(eff_dur * info.fps))) if eff_dur > 0 else info.frame_count

    infer_len = config.infer_len
    frame_step = config.infer_len - config.overlap
    stride = max(1, int(config.depth_stride))

    pending_raw_frames: deque[bytes] = deque()
    depth_in_frames: list[torch.Tensor] = []
    keyframe_spans: deque[int] = deque()

    t_depth_total = 0.0
    t_render_total = 0.0
    frames_read = 0
    frames_written = 0
    prev_depth: torch.Tensor | None = None

    tmp_out = out_path.with_suffix(".tmp.mp4")

    def _emit_depths_and_render(
        depths_k: torch.Tensor,  # [K, Hd, Wd] calibrated metric radial depth on GPU
        writer: VideoFrameWriter,
    ) -> None:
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
                rgb_hr = yuv420p10le_to_rgb_f32_gpu(raw_buf, work_h, work_w, device=dev)
                if span == 1 or prev_depth is None or s_idx == span - 1:
                    d_use = d_cur
                else:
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
                rgb_gpu = yuv420p10le_to_rgb_f32_gpu(raw, work_h, work_w, device=dev)
                rgb_small = F.interpolate(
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
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                is_first_window = False

                _emit_depths_and_render(depths_out, writer)
                del depths_out
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

                now = time.perf_counter()
                if now - last_log_t >= 5.0:
                    fps_eff = frames_written / max(now - t_start, 1e-3)
                    echo(
                        f"    progress: {frames_written}/{est_total} frames "
                        f"({fps_eff:.2f} fps | depth={t_depth_total:.1f}s render+enc={t_render_total:.1f}s)"
                    )
                    last_log_t = now

        if since_last_kf > 0 and pending_raw_frames:
            rgb_gpu = yuv420p10le_to_rgb_f32_gpu(pending_raw_frames[-1], work_h, work_w, device=dev)
            rgb_small = F.interpolate(
                rgb_gpu.unsqueeze(0),
                size=(config.depth_height, config.depth_width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
            depth_in_frames.append(rgb_small.cpu())
            keyframe_spans.append(since_last_kf)
            del rgb_gpu, rgb_small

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
        "moge_calibration": {"a": round(cal_a, 3), "b": round(cal_b, 4), "r": round(cal_r, 3)},
        "total_s": round(total_s, 2),
        "depth_s": round(t_depth_total, 2),
        "render_encode_s": round(t_render_total, 2),
        "effective_fps": round(frames_written / max(total_s, 1e-3), 2),
    }
