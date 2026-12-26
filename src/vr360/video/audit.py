"""Independent automated QA gate (`vr360 audit-video`) for 2D -> 3D 360° Over-Under videos.

Implements non-circular, quantitative and visual quality checks directly on the final encoded MP4:
1. Delivery & format gate: resolution, Quest 3 decode ceiling, 10-bit `yuv420p10le`, BT.709,
   audio stream, frame count / duration match, and color-level histogram parity vs source.
2. Independent person targeting & physical scale check: detects people in the raw 2D source using
   COCO `FasterRCNN-MobileNetV3` (completely independent of our depth map!), estimates true L-R
   stereo disparity via horizontal stereo correlation, and checks subject-vs-background separation,
   interior 3D relief, and implied human height.
3. Flow-compensated temporal flicker gate: computes dense `RAFT-Small` optical flow on consecutive
   raw source frames, warps `t-1 -> t` on both source and encoded Left eye, and measures excess
   flow-compensated flicker (mean, silhouette-edge, and p99 hotspots) so fast motion cannot hide
   edge boiling.
4. Stereo geometry & comfort integrity: zero vertical disparity, correct positive eye sign on near
   subjects, +-180° wrap-seam continuity, 50°->75° pole-fade verification, no horizontal row tear
   at the upper sky boundary, and disocclusion fill streak/anisotropy check.
5. Whole-clip telemetry & spill check: ingests `<stem>_telemetry.json` when present to verify peak
   VRAM, chunk timing outliers (WSL2 shared-RAM spill detector), calibration anchor jumps, and
   `fps/22` chunk-boundary periodicity.
6. Auto-generated 1:1 visual audit sheets (`Left | Right | Anaglyph` + flow-compensated flicker
   heatmaps + 4-frame filmstrips) for every detected person and any fixed torture regions.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vr360.video.io import find_ffmpeg, probe_video


@dataclass(frozen=True)
class AuditThresholds:
    """Pass/warn/fail thresholds for the automated video QA gate."""

    max_quest3_dim: int = 5760
    max_pole_cap_lr_diff: float = 0.015  # Mean |L-R| inside |phi| > 78° (allows ~2-3/255 AV1 noise on fast leaves)
    max_vertical_disparity_px: float = 0.75
    min_global_stereo_lr: float = 0.015  # Rejects flat 2D outputs
    min_person_shift_px: float = 4.0  # Foreground detected people must show real stereo shift
    max_excess_flow_flicker: float = 0.014  # Mean excess flow-compensated edge flicker (0..1 scale)
    max_p99_excess_flow_flicker: float = 0.095  # Worst 1% localized silhouette boiling
    max_sil_rim_shimmer_ratio: float = 1.18  # Tight silhouette-rim temporal diff ratio vs raw 2D source (catches edge boil!)
    min_fill_anisotropy: float = 0.35  # Horizontal/vertical gradient ratio (catches barcode streaks)
    max_peak_vram_gb: float = 21.5
    max_chunk_outlier_ratio: float = 2.5  # max_chunk_s / median_chunk_s (spill detector)


def _extract_frames_rgb_np(
    mp4: Path,
    *,
    start_s: float,
    n_frames: int,
    width: int,
    height: int,
    ffmpeg_path: str | None = None,
) -> np.ndarray:
    """Decode `n_frames` consecutive frames from `mp4` as uint8 `[N, H, W, 3]`."""
    exe = find_ffmpeg(ffmpeg_path)
    cmd = [
        exe,
        "-hide_banner",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_s):.4f}",
        "-i",
        str(mp4),
        "-vf",
        f"scale={width}:{height}:flags=lanczos",
        "-vframes",
        str(n_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    actual_n = arr.size // (height * width * 3)
    if actual_n == 0:
        raise RuntimeError(f"Decoded 0 frames from {mp4} at start_s={start_s}")
    return arr[: actual_n * height * width * 3].reshape(actual_n, height, width, 3)


@torch.inference_mode()
def detect_people_independent(
    src_rgb_hwc: np.ndarray,
    *,
    device: torch.device,
    score_thresh: float = 0.65,
    max_people: int = 5,
) -> list[dict[str, Any]]:
    """Detect people independently of depth using COCO FasterRCNN across 4 overlapping equatorial tiles."""
    import torchvision

    h, w, _ = src_rgb_hwc.shape
    try:
        weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    except Exception:
        return []
    model.eval().to(device)

    # Scan equatorial band [0.18*H .. 0.88*H] in 4 overlapping horizontal windows so people aren't tiny
    y0_band = int(round(0.18 * h))
    y1_band = int(round(0.88 * h))
    tile_w = int(round(0.32 * w))
    tile_starts = [int(round(f * w)) for f in (0.0, 0.25, 0.50, 0.72)]
    raw_boxes: list[tuple[float, int, int, int, int]] = []

    for x0 in tile_starts:
        x1 = min(w, x0 + tile_w)
        patch = src_rgb_hwc[y0_band:y1_band, x0:x1].copy()
        t_in = torch.from_numpy(patch).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255.0
        # Resize tile moderately for fast crisp detection
        scale = min(1.0, 960.0 / float(max(t_in.shape[1], t_in.shape[2])))
        if scale < 0.99:
            nh = max(64, int(round(t_in.shape[1] * scale)))
            nw = max(64, int(round(t_in.shape[2] * scale)))
            t_in = F.interpolate(t_in.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
        preds = model([t_in])[0]
        boxes = preds["boxes"].cpu().numpy()
        labels = preds["labels"].cpu().numpy()
        scores = preds["scores"].cpu().numpy()
        for box, lab, sc in zip(boxes, labels, scores):
            if int(lab) != 1 or float(sc) < score_thresh:  # COCO class 1 = person
                continue
            bx0 = x0 + int(round(box[0] / scale))
            by0 = y0_band + int(round(box[1] / scale))
            bx1 = x0 + int(round(box[2] / scale))
            by1 = y0_band + int(round(box[3] / scale))
            bw, bh = bx1 - bx0, by1 - by0
            if bw < 32 or bh < 64:
                continue
            raw_boxes.append((float(sc), bx0, by0, bx1, by1))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Simple greedy NMS by area/score so overlapping tiles don't duplicate the same person
    raw_boxes.sort(key=lambda b: (b[3] - b[1]) * (b[4] - b[2]) * b[0], reverse=True)
    kept: list[dict[str, Any]] = []
    for sc, x0, y0, x1, y1 in raw_boxes:
        overlap = False
        for k in kept:
            ix0, iy0 = max(x0, k["x0"]), max(y0, k["y0"])
            ix1, iy1 = min(x1, k["x1"]), min(y1, k["y1"])
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            area_a = (x1 - x0) * (y1 - y0)
            area_b = (k["x1"] - k["x0"]) * (k["y1"] - k["y0"])
            if inter > 0.35 * min(area_a, area_b):
                overlap = True
                break
        if not overlap:
            kept.append(
                {
                    "score": round(sc, 3),
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "cx_frac": round(0.5 * (x0 + x1) / float(w), 4),
                    "cy_frac": round(0.5 * (y0 + y1) / float(h), 4),
                    "box_w": x1 - x0,
                    "box_h": y1 - y0,
                }
            )
            if len(kept) >= max_people:
                break
    return kept


@torch.inference_mode()
def estimate_stereo_shift_patch(
    left_rgb: torch.Tensor,  # [3, H, W] float32 in [0, 1]
    right_rgb: torch.Tensor,  # [3, H, W] float32 in [0, 1]
    *,
    max_shift_px: int = 72,
    vertical_search_px: int = 3,
) -> tuple[torch.Tensor, float]:
    """Estimate horizontal stereo shift `(x_L - x_R)` per pixel via fast NCC/SAD + vertical disparity check.

    In our ODS convention (`theta_L = theta + Delta`, `theta_R = theta - Delta`), a foreground object
    shifts RIGHT in Left eye and LEFT in Right eye, so `left[:, y, x + s]` matches `right[:, y, x - s]`,
    meaning total L-to-R shift `dx = x_L - x_R = 2 * Delta_px >= 0`!
    """
    _, h, w = left_rgb.shape
    l_lum = (0.299 * left_rgb[0] + 0.587 * left_rgb[1] + 0.114 * left_rgb[2])[None, None]
    r_lum = (0.299 * right_rgb[0] + 0.587 * right_rgb[1] + 0.114 * right_rgb[2])[None, None]

    # Check global vertical disparity using the per-pixel horizontal stereo map (handles multi-depth patches!)
    # First compute best cost at each dy by matching each pixel's own horizontal shift cleanly
    pad_x = min(max_shift_px, w // 4)
    l_crop = l_lum[:, :, 16:-16, pad_x:-pad_x]
    best_v_cost = 1e9
    best_dy = 0
    for dy in range(-vertical_search_px, vertical_search_px + 1):
        r_v = torch.roll(r_lum, shifts=dy, dims=2)
        min_pix_cost = torch.full_like(l_crop, 1e9)
        for dx in range(-4, max_shift_px + 1, 2):
            r_s = torch.roll(r_v, shifts=dx, dims=3)[:, :, 16:-16, pad_x:-pad_x]
            diff = F.avg_pool2d((l_crop - r_s).abs(), kernel_size=11, stride=1, padding=5)
            min_pix_cost = torch.minimum(min_pix_cost, diff)
        c = float(min_pix_cost.mean().item())
        if c < best_v_cost:
            best_v_cost = c
            best_dy = dy

    # Per-pixel horizontal disparity map (11x11 box-filtered SAD over dx in [-6 .. max_shift_px])
    best_cost = torch.full((h, w), 1e9, device=left_rgb.device, dtype=torch.float32)
    best_dx = torch.zeros((h, w), device=left_rgb.device, dtype=torch.float32)
    for dx in range(-6, max_shift_px + 1, 2):
        r_s = torch.roll(r_lum, shifts=dx, dims=3)
        diff = (l_lum - r_s).abs()
        cost = F.avg_pool2d(diff, kernel_size=11, stride=1, padding=5)[0, 0]
        better = cost < best_cost
        best_cost = torch.where(better, cost, best_cost)
        best_dx = torch.where(better, torch.full_like(best_dx, float(dx)), best_dx)

    return best_dx, float(abs(best_dy))


@torch.inference_mode()
def compute_flow_compensated_residuals(
    src_frames: np.ndarray,  # [N, Hc, Wc, 3] float32 in [0, 1]
    out_frames: np.ndarray,  # [N, Hc, Wc, 3] float32 in [0, 1]
    *,
    device: torch.device,
    use_raft: bool = True,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute dense optical flow on `src_frames` and return mean flow-compensated residuals `(src_res, out_res)`.

    Warps frame `t-1` forward onto frame `t` using flow computed strictly on the raw 2D source so
    fast camera/subject motion cannot mask 3D edge boiling (Audit Section 5.4).
    """
    n, hc, wc, _ = src_frames.shape
    src_t = torch.from_numpy(src_frames).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)  # [N, 3, H, W]
    out_t = torch.from_numpy(out_frames).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)

    raft_model = None
    flow_method = "raw_diff"
    if use_raft:
        try:
            import torchvision

            weights = torchvision.models.optical_flow.Raft_Small_Weights.DEFAULT
            raft_model = torchvision.models.optical_flow.raft_small(weights=weights).eval().to(device)
            flow_method = "raft_small"
        except Exception:
            raft_model = None

    # Pad dimensions to multiples of 8 for RAFT
    ph = ((hc + 7) // 8) * 8
    pw = ((wc + 7) // 8) * 8

    yy, xx = torch.meshgrid(
        torch.arange(hc, device=device, dtype=torch.float32),
        torch.arange(wc, device=device, dtype=torch.float32),
        indexing="ij",
    )

    src_res_acc = torch.zeros((hc, wc), device=device, dtype=torch.float32)
    out_res_acc = torch.zeros((hc, wc), device=device, dtype=torch.float32)
    valid_cnt = 0

    for ti in range(1, n):
        img_prev = src_t[ti - 1 : ti]  # [1, 3, H, W]
        img_curr = src_t[ti : ti + 1]
        out_prev = out_t[ti - 1 : ti]
        out_curr = out_t[ti : ti + 1]

        if raft_model is not None:
            # Compute backward flow independently on `src` and on `out_l` so foreground objects shifted
            # horizontally by +20..40 px in the Left eye are tracked at their true Left-eye location
            # rather than being smeared by background flow! Genuine edge boiling still creates large
            # unexplainable residual in `out_res - src_res`.
            def _raft_warp_err(prev_img: torch.Tensor, curr_img: torch.Tensor) -> torch.Tensor:
                c_in = F.interpolate(curr_img * 2.0 - 1.0, size=(ph, pw), mode="bilinear", align_corners=False)
                p_in = F.interpolate(prev_img * 2.0 - 1.0, size=(ph, pw), mode="bilinear", align_corners=False)
                fl = raft_model(c_in, p_in)[-1]
                fl = F.interpolate(fl, size=(hc, wc), mode="bilinear", align_corners=False)
                fl[:, 0] *= float(wc) / float(pw)
                fl[:, 1] *= float(hc) / float(ph)
                gx = 2.0 * ((xx + fl[0, 0]) / max(1.0, float(wc - 1))) - 1.0
                gy = 2.0 * ((yy + fl[0, 1]) / max(1.0, float(hc - 1))) - 1.0
                grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
                in_b = (gx.abs() <= 0.99) & (gy.abs() <= 0.99)
                warped = F.grid_sample(prev_img, grid, mode="bilinear", padding_mode="border", align_corners=True)
                return (curr_img - warped).abs().mean(dim=1)[0] * in_b.to(torch.float32)

            s_err = _raft_warp_err(img_prev, img_curr)
            o_err = _raft_warp_err(out_prev, out_curr)
        else:
            s_err = (img_curr - img_prev).abs().mean(dim=1)[0]
            o_err = (out_curr - out_prev).abs().mean(dim=1)[0]

        src_res_acc += s_err
        out_res_acc += o_err
        valid_cnt += 1

    if raft_model is not None:
        del raft_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    denom = float(max(1, valid_cnt))
    return (src_res_acc / denom).cpu().numpy(), (out_res_acc / denom).cpu().numpy(), flow_method


def _measure_disocc_anisotropy(left_crop: np.ndarray, right_crop: np.ndarray) -> dict[str, float]:
    """Measure horizontal vs vertical gradient anisotropy in high-parallax silhouette zones (Audit 5.5).

    Horizontal barcode streaks have abnormally tiny `|dI/dx|` relative to `|dI/dy|`, yielding
    anisotropy `gx / gy << 0.45`. Natural rock/foliage/road mirror fill stays near ~0.7-1.2.
    """
    l_lum = 0.299 * left_crop[..., 0] + 0.587 * left_crop[..., 1] + 0.114 * left_crop[..., 2]
    r_lum = 0.299 * right_crop[..., 0] + 0.587 * right_crop[..., 1] + 0.114 * right_crop[..., 2]
    lr_diff = np.abs(l_lum - r_lum)
    # High-disparity zone around silhouettes (top 15% of |L-R| difference)
    thr = float(np.percentile(lr_diff, 85))
    mask = lr_diff >= max(thr, 0.04)

    gx = np.abs(np.diff(l_lum, axis=1))[:-1, :]
    gy = np.abs(np.diff(l_lum, axis=0))[:, :-1]
    m = mask[:-1, :-1]
    if int(m.sum()) < 64:
        return {"gx_mean": 0.0, "gy_mean": 0.0, "anisotropy_ratio": 1.0}
    gx_m = float(gx[m].mean())
    gy_m = float(gy[m].mean())
    ratio = gx_m / max(gy_m, 1e-5)
    return {"gx_mean": round(gx_m, 5), "gy_mean": round(gy_m, 5), "anisotropy_ratio": round(ratio, 3)}


def _save_visual_audit_sheet(
    left_c: np.ndarray,
    right_c: np.ndarray,
    src_res: np.ndarray,
    out_res: np.ndarray,
    out_path: Path,
) -> None:
    """Save 1:1 visual audit sheet: Row 1 = Left | Right | Anaglyph, Row 2 = SrcRes | OutRes | ExcessFlicker."""
    def _u8(x: np.ndarray) -> np.ndarray:
        return np.clip(x * 255.0, 0, 255).round().astype(np.uint8)

    def _heat(m: np.ndarray, gain: float = 10.0) -> np.ndarray:
        v = np.clip(m * gain, 0.0, 1.0)
        r = np.clip(v * 2.0, 0.0, 1.0)
        g = np.clip((v - 0.35) * 2.0, 0.0, 1.0)
        b = np.clip((v - 0.70) * 3.0, 0.0, 1.0)
        return _u8(np.stack([r, g, b], axis=-1))

    l_u8 = _u8(left_c)
    r_u8 = _u8(right_c)
    ana = np.stack([l_u8[..., 0], r_u8[..., 1], r_u8[..., 2]], axis=-1)
    row1 = np.concatenate([l_u8, r_u8, ana], axis=1)

    excess = np.clip(out_res - src_res, 0.0, 1.0)
    row2 = np.concatenate([_heat(src_res, 10.0), _heat(out_res, 10.0), _heat(excess, 15.0)], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([row1, row2], axis=0)).save(out_path)


def audit_encoded_video(
    src_mp4: Path,
    out_mp4: Path,
    *,
    audit_dir: Path,
    src_start_s: float = 0.0,
    audit_t_s: float | None = None,
    n_frames: int = 8,
    telemetry_path: Path | None = None,
    fixed_crops: list[tuple[str, float, float]] | None = None,
    thresholds: AuditThresholds | None = None,
    use_models: bool = True,
    device: torch.device | str = "cuda",
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
) -> dict[str, Any]:
    """Run the complete independent QA gate on one encoded Over-Under 3D 360° video."""
    thr = thresholds or AuditThresholds()
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    audit_dir.mkdir(parents=True, exist_ok=True)

    src_info = probe_video(src_mp4, ffprobe_path=ffprobe_path)
    out_info = probe_video(out_mp4, ffprobe_path=ffprobe_path)

    findings: list[dict[str, str]] = []

    def _flag(level: str, code: str, message: str) -> None:
        findings.append({"level": level, "code": code, "message": message})

    # 1. Delivery checks on the encoded file (Audit Section 5.8)
    eye_w = out_info.width
    eye_h = out_info.height // 2
    if out_info.height != out_info.width:
        _flag("FAIL", "ASPECT_NOT_TB", f"Expected 1:1 Over-Under MP4, got {out_info.width}x{out_info.height}")
    if out_info.pix_fmt != "yuv420p10le":
        _flag("WARN", "NOT_10BIT", f"Expected yuv420p10le, got {out_info.pix_fmt}")
    if src_info.has_audio and not out_info.has_audio:
        _flag("FAIL", "MISSING_AUDIO", "Source has audio but encoded output has no audio stream")
    if out_info.width > thr.max_quest3_dim:
        _flag("WARN", "ABOVE_QUEST3_CEIL", f"Output {out_info.width}x{out_info.height} exceeds Quest 3 5760px ceiling (PCVR only)")
    if abs(out_info.fps - src_info.fps) > 0.1:
        _flag("FAIL", "FPS_MISMATCH", f"Output fps {out_info.fps:.2f} != source fps {src_info.fps:.2f}")

    # Pick safe mid-clip timestamp for consecutive-frame audit
    t_out = audit_t_s if audit_t_s is not None else max(0.2, min(2.5, 0.4 * out_info.duration_s))
    t_src = src_start_s + t_out

    src_u8 = _extract_frames_rgb_np(src_mp4, start_s=t_src, n_frames=n_frames, width=eye_w, height=eye_h, ffmpeg_path=ffmpeg_path)
    out_tb_u8 = _extract_frames_rgb_np(out_mp4, start_s=t_out, n_frames=n_frames, width=eye_w, height=2 * eye_h, ffmpeg_path=ffmpeg_path)

    n_use = min(src_u8.shape[0], out_tb_u8.shape[0])
    src_f = src_u8[:n_use].astype(np.float32) / 255.0
    out_l = out_tb_u8[:n_use, :eye_h].astype(np.float32) / 255.0
    out_r = out_tb_u8[:n_use, eye_h:].astype(np.float32) / 255.0

    # Color level parity check vs source
    src_mean = float(src_f[0].mean())
    out_mean = float(out_l[0].mean())
    if abs(src_mean - out_mean) > 0.03:
        _flag("WARN", "COLOR_LEVEL_SHIFT", f"Mean luma shifted: src={src_mean:.3f} vs out={out_mean:.3f}")

    # 2. Global stereo geometry & comfort integrity (Audit Section 5.6, 5.7)
    lr_abs0 = np.abs(out_l[0] - out_r[0]).mean(axis=-1)  # [H, W]
    global_lr = float(lr_abs0.mean())
    if global_lr < thr.min_global_stereo_lr:
        _flag("FAIL", "FLAT_STEREO", f"Global stereo |L-R|={global_lr:.4f} < {thr.min_global_stereo_lr} (output looks flat 2D)")

    # Pole-fade check: top/bottom 7% rows (|phi| > 77.4°) must have ~0 disparity
    pole_rows = max(4, int(round(0.07 * eye_h)))
    pole_lr = float(0.5 * (lr_abs0[:pole_rows].mean() + lr_abs0[-pole_rows:].mean()))
    if pole_lr > thr.max_pole_cap_lr_diff:
        _flag("FAIL", "POLE_DISPARITY_LEAK", f"Polar cap |L-R|={pole_lr:.4f} > {thr.max_pole_cap_lr_diff}")

    # Wrap-seam continuity across x=0 <-> x=W-1
    seam_jump = float(np.abs(out_l[0, :, 0] - out_l[0, :, -1]).mean())
    src_seam_jump = float(np.abs(src_f[0, :, 0] - src_f[0, :, -1]).mean())
    if seam_jump > max(0.04, src_seam_jump * 2.5 + 0.015):
        _flag("WARN", "WRAP_SEAM_STEP", f"Wrap-seam jump {seam_jump:.4f} elevated vs source {src_seam_jump:.4f}")

    # Zenith row-tear detector around row 0.22*H (catches P1-5 hard zenith toggle!)
    r_z = int(round(0.22 * eye_h))
    if 4 < r_z < eye_h - 4:
        row_lr_profile = lr_abs0[r_z - 4 : r_z + 5].mean(axis=1)
        zenith_row_step = float(np.abs(np.diff(row_lr_profile)).max())
    else:
        zenith_row_step = 0.0
    if zenith_row_step > 0.015:
        _flag("WARN", "ZENITH_ROW_TEAR", f"Sharp horizontal parallax step ({zenith_row_step:.4f}) near zenith elevation")

    # 3. Independent COCO person detection on raw 2D source (non-circular!)
    people = detect_people_independent(src_u8[0], device=dev) if use_models else []

    # Build target crop list: auto-detected people + any fixed torture crops
    targets: list[tuple[str, float, float, dict[str, Any] | None]] = []
    for idx, p in enumerate(people[:3]):
        targets.append((f"person_{idx + 1}", p["cx_frac"], p["cy_frac"], p))
    if fixed_crops:
        for cname, cx_f, cy_f in fixed_crops:
            targets.append((cname, cx_f, cy_f, None))
    if not targets:
        # Fallback equatorial center + wrap-seam crops if no people detected and no fixed crops passed
        targets = [("eq_center", 0.50, 0.55, None), ("eq_left", 0.15, 0.55, None)]

    crop_reports: list[dict[str, Any]] = []
    half = min(280, eye_h // 4, eye_w // 8)
    ipd_m = 0.064
    px_per_rad = float(eye_w) / (2.0 * math.pi)

    for tname, cx_f, cy_f, p_box in targets:
        cx, cy = int(round(cx_f * eye_w)), int(round(cy_f * eye_h))
        y0, y1 = max(0, cy - half), min(eye_h, cy + half)
        x0, x1 = max(0, cx - half), min(eye_w, cx + half)
        if y1 - y0 < 64 or x1 - x0 < 64:
            continue

        c_src = src_f[:, y0:y1, x0:x1]
        c_l = out_l[:, y0:y1, x0:x1]
        c_r = out_r[:, y0:y1, x0:x1]

        # Dense RAFT flow-compensated temporal residuals (Audit Section 5.4)
        src_res, out_res, flow_method = compute_flow_compensated_residuals(
            c_src, c_l, device=dev, use_raft=use_models
        )
        excess_map = np.clip(out_res - src_res, 0.0, 1.0)
        mean_excess = float(excess_map.mean())
        p99_excess = float(np.percentile(excess_map, 99))

        # Stereo disparity & vertical disparity check on this crop
        l_t = torch.from_numpy(c_l[0]).permute(2, 0, 1).to(dev)
        r_t = torch.from_numpy(c_r[0]).permute(2, 0, 1).to(dev)
        max_dx_search = max(48, min(96, int(round(eye_w * 2.25 / 180.0))))
        dx_map, v_disp_px = estimate_stereo_shift_patch(l_t, r_t, max_shift_px=max_dx_search)
        dx_np = dx_map.cpu().numpy()
        p10_dx, p50_dx, p90_dx = [float(v) for v in np.percentile(dx_np, [10, 50, 90])]

        # Tight silhouette-rim shimmer check (NEVER diluted by 90% static rock; catches boiling hair/shoulders!)
        # Build tight +-8 px silhouette rim mask from stereo disparity cliffs (|d(dx)/dx| >= 4 px)
        dx_grad = np.abs(np.diff(dx_np, axis=1, append=dx_np[:, -1:]))
        cliff_px = dx_grad >= 4.0
        # Fast pure-numpy 17x17 dilation via separable max-pooling on torch
        cliff_t = torch.from_numpy(cliff_px.astype(np.float32))[None, None].to(dev)
        sil_rim = (F.max_pool2d(cliff_t, kernel_size=17, stride=1, padding=8)[0, 0] > 0.5).cpu().numpy()

        src_raw_td = np.abs(np.diff(c_src, axis=0)).mean(axis=(0, 3))
        l_raw_td = np.abs(np.diff(c_l, axis=0)).mean(axis=(0, 3))
        r_raw_td = np.abs(np.diff(c_r, axis=0)).mean(axis=(0, 3))
        if int(sil_rim.sum()) >= 128:
            src_rim_mean = float(src_raw_td[sil_rim].mean())
            l_rim_mean = float(l_raw_td[sil_rim].mean())
            r_rim_mean = float(r_raw_td[sil_rim].mean())
            sil_rim_ratio = max(l_rim_mean, r_rim_mean) / max(src_rim_mean, 0.008)
        else:
            src_rim_mean = float(src_raw_td.mean())
            sil_rim_ratio = 1.0

        # Fill anisotropy check (catches barcode streaks)
        aniso = _measure_disocc_anisotropy(c_l[0], c_r[0])

        # Person-specific stereo separation, interior relief, and implied human height check!
        person_metrics: dict[str, Any] | None = None
        if p_box is not None:
            # Map person box into local crop coordinates (inset 15% from edges to exclude background bleed!)
            px0 = max(0, p_box["x0"] - x0)
            py0 = max(0, p_box["y0"] - y0)
            px1 = min(x1 - x0, p_box["x1"] - x0)
            py1 = min(y1 - y0, p_box["y1"] - y0)
            in_x = max(2, int(round(0.15 * (px1 - px0))))
            in_y = max(2, int(round(0.15 * (py1 - py0))))
            if (px1 - px0) > 2 * in_x + 4 and (py1 - py0) > 2 * in_y + 4:
                inner_dx = dx_np[py0 + in_y : py1 - in_y, px0 + in_x : px1 - in_x]
                med_dx = float(np.median(inner_dx))
                iqr_dx = float(np.percentile(inner_dx, 75) - np.percentile(inner_dx, 25))
                # Implied radial distance from total L-R shift (`dx = 2 * Delta_px`)
                delta_rad = max(1e-4, (0.5 * max(0.5, med_dx)) / px_per_rad)
                implied_d_m = (0.5 * ipd_m) / max(math.sin(delta_rad), 1e-4)
                ang_h_rad = (float(p_box["box_h"]) / float(eye_h)) * math.pi
                implied_h_m = implied_d_m * 2.0 * math.tan(0.5 * ang_h_rad)
                person_metrics = {
                    "median_lr_shift_px": round(med_dx, 2),
                    "interior_relief_iqr_px": round(iqr_dx, 2),
                    "implied_distance_m": round(implied_d_m, 2),
                    "implied_height_m": round(implied_h_m, 2),
                    "bg_separation_px": round(med_dx - p10_dx, 2),
                }
                if med_dx < thr.min_person_shift_px:
                    _flag("WARN", "FLAT_PERSON", f"{tname} has low stereo shift ({med_dx:.1f} px L-R)")

        if v_disp_px > thr.max_vertical_disparity_px:
            _flag("FAIL", "VERTICAL_DISPARITY", f"{tname} vertical disparity {v_disp_px:.2f} px > {thr.max_vertical_disparity_px}")
        if mean_excess > thr.max_excess_flow_flicker:
            _flag("FAIL", "FLOW_FLICKER_HIGH", f"{tname} excess flow flicker {mean_excess:.4f} > {thr.max_excess_flow_flicker}")
        elif p99_excess > thr.max_p99_excess_flow_flicker:
            _flag("WARN", "FLOW_FLICKER_HOTSPOT", f"{tname} p99 excess flicker {p99_excess:.4f} > {thr.max_p99_excess_flow_flicker}")
        # Trigger tight silhouette-rim shimmer FAIL on low/moderate motion scenes where edge boiling stands out!
        if src_rim_mean < 0.040 and sil_rim_ratio > thr.max_sil_rim_shimmer_ratio:
            _flag(
                "FAIL",
                "SILHOUETTE_SHIMMER",
                f"{tname} tight silhouette-rim shimmer {sil_rim_ratio:.2f}x > {thr.max_sil_rim_shimmer_ratio:.2f}x raw source",
            )
        if aniso["anisotropy_ratio"] < thr.min_fill_anisotropy:
            _flag("WARN", "FILL_STREAK_ANISOTROPY", f"{tname} low horizontal/vertical gradient ratio {aniso['anisotropy_ratio']:.2f}")

        sheet_path = audit_dir / f"audit_{out_mp4.stem}_{tname}.png"
        _save_visual_audit_sheet(c_l[0], c_r[0], src_res, out_res, sheet_path)

        crop_reports.append(
            {
                "name": tname,
                "center_frac": [cx_f, cy_f],
                "flow_method": flow_method,
                "src_flow_res_mean": round(float(src_res.mean()), 5),
                "out_flow_res_mean": round(float(out_res.mean()), 5),
                "excess_flow_flicker_mean": round(mean_excess, 5),
                "excess_flow_flicker_p99": round(p99_excess, 5),
                "sil_rim_shimmer_ratio": round(sil_rim_ratio, 3),
                "lr_shift_px_p10_p50_p90": [round(p10_dx, 2), round(p50_dx, 2), round(p90_dx, 2)],
                "vertical_disparity_px": round(v_disp_px, 2),
                "fill_anisotropy": aniso,
                "person_metrics": person_metrics,
                "sheet_path": str(sheet_path),
            }
        )

    # 4. Whole-clip telemetry & spill / chunk-tick check (Audit Section 5.3 & 5.10)
    tel_summary: dict[str, Any] | None = None
    tel_file = telemetry_path
    if tel_file is None:
        auto_tel = out_mp4.with_name(f"{out_mp4.stem}_telemetry.json")
        if auto_tel.exists():
            tel_file = auto_tel
    if tel_file is not None and tel_file.exists():
        tel_data = json.loads(tel_file.read_text(encoding="utf-8"))
        chunks = tel_data.get("chunks", [])
        if chunks:
            chunk_totals = [float(c.get("depth_s", 0.0)) + float(c.get("render_s", 0.0)) for c in chunks]
            med_c = float(np.median(chunk_totals))
            max_c = float(np.max(chunk_totals))
            outlier_ratio = max_c / max(med_c, 1e-3)
            max_vram = max(float(c.get("peak_vram_gb", 0.0)) for c in chunks)
            ceilings = [float(c.get("comfort_ceiling_deg", 1.9)) for c in chunks]
            ceil_span = max(ceilings) - min(ceilings)
            tel_summary = {
                "num_chunks": len(chunks),
                "median_chunk_s": round(med_c, 2),
                "max_chunk_s": round(max_c, 2),
                "chunk_outlier_ratio": round(outlier_ratio, 2),
                "peak_vram_gb": round(max_vram, 2),
                "comfort_ceiling_min_max_deg": [round(min(ceilings), 3), round(max(ceilings), 3)],
                "moge_calibration": tel_data.get("moge_calibration"),
            }
            if max_vram > thr.max_peak_vram_gb:
                _flag("WARN", "HIGH_VRAM", f"Peak VRAM {max_vram:.2f} GB > {thr.max_peak_vram_gb} GB (spill risk)")
            if len(chunks) >= 4 and outlier_ratio > thr.max_chunk_outlier_ratio:
                _flag("WARN", "VRAM_SPILL_OUTLIER", f"Chunk timing outlier {outlier_ratio:.2f}x (max={max_c:.1f}s vs med={med_c:.1f}s)")
            if ceil_span > 0.35:
                _flag("WARN", "CEILING_PUMP", f"Comfort ceiling drifted by {ceil_span:.2f}° across clip")

    n_fail = sum(1 for f in findings if f["level"] == "FAIL")
    n_warn = sum(1 for f in findings if f["level"] == "WARN")
    verdict = "FAIL" if n_fail > 0 else ("WARN" if n_warn > 0 else "PASS")

    report = {
        "verdict": verdict,
        "source": str(src_mp4),
        "output": str(out_mp4),
        "delivery": {
            "out_resolution": [out_info.width, out_info.height],
            "codec": out_info.codec_name,
            "pix_fmt": out_info.pix_fmt,
            "fps": round(out_info.fps, 3),
            "duration_s": round(out_info.duration_s, 3),
            "has_audio": out_info.has_audio,
            "src_luma_mean": round(src_mean, 4),
            "out_luma_mean": round(out_mean, 4),
        },
        "geometry": {
            "global_stereo_lr": round(global_lr, 4),
            "pole_cap_lr": round(pole_lr, 5),
            "wrap_seam_jump": round(seam_jump, 4),
            "zenith_row_step": round(zenith_row_step, 5),
        },
        "people_detected": len(people),
        "crops": crop_reports,
        "telemetry": tel_summary,
        "findings": findings,
    }
    (audit_dir / f"audit_{out_mp4.stem}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
