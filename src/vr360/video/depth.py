"""Temporally consistent 6-face cubemap 360° metric video depth (Metric Video Depth Anything).

Adapts CVPR 2025 `Metric-Video-Depth-Anything` cleanly to full 360° equirectangular video:
- Projects each frame into 6 overlapping distortion-free tangent streams:
    4 equatorial faces (yaw = 0°, 90°, 180°, -90°, pitch = 0°, FOV = 115°, 518x518)
    2 pole faces       (yaw = 0°, pitch = +90°/-90°, FOV = 100°, 280x280)
  so the ±180° wrap seam sits dead-center in Face 2 with zero seam discontinuity.
- Streams arbitrarily long videos (30 s to 8+ min) in constant GPU VRAM using Video Depth
  Anything's 32-frame overlapping temporal attention windows (`step = 22`, `overlap = 10`,
  `interp = 8`) with raised-cosine cross-fading across window boundaries.
- Converts planar pinhole depth `z` to exact spherical radial distance `r = z / cos(alpha)`,
  applies temporally-smoothed equatorial-anchored cross-face log-scale alignment, and merges
  all 6 faces via smooth raised-cosine spherical weights.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from vr360.depth.moge2 import _project_erp_to_view, _weighted_median_1d
from vr360.geometry.spherical import erp_rays
from vr360.video.config import VideoConfig

_VDA_KEYFRAMES = (0, 12, 24, 25, 26, 27, 28, 29, 30, 31)

_VDA_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "vits": {
        "repo_id": "depth-anything/Metric-Video-Depth-Anything-Small",
        "filename": "metric_video_depth_anything_vits.pth",
        "kwargs": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    },
    "vitl": {
        "repo_id": "depth-anything/Metric-Video-Depth-Anything-Large",
        "filename": "metric_video_depth_anything_vitl.pth",
        "kwargs": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    },
}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _ensure_vda_importable() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    vda_dir = repo_root / "third_party" / "Video-Depth-Anything"
    if not vda_dir.exists():
        raise FileNotFoundError(
            f"Video-Depth-Anything repo not found at {vda_dir}. "
            "Clone https://github.com/DepthAnything/Video-Depth-Anything into third_party/Video-Depth-Anything."
        )
    s = str(vda_dir)
    if s not in sys.path:
        sys.path.insert(0, s)


def _precompute_erp_to_face_grid(
    erp_w: int,
    yaw_rad: float,
    pitch_rad: float,
    fov_rad: float,
    face_res: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute circular-padded ERP->face sampling grid [1, R, R, 2] and sec(alpha) [R, R]."""
    tan_half = math.tan(0.5 * fov_rad)
    xs = ((torch.arange(face_res, device=device, dtype=torch.float32) + 0.5) / float(face_res) * 2.0 - 1.0) * tan_half
    ys = (1.0 - (torch.arange(face_res, device=device, dtype=torch.float32) + 0.5) / float(face_res) * 2.0) * tan_half

    gx = xs[None, :].expand(face_res, face_res)
    gy = ys[:, None].expand(face_res, face_res)
    gz = torch.ones_like(gx)
    sec_alpha = torch.sqrt(1.0 + gx * gx + gy * gy)

    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    rx = gx
    ry = gy * cp + gz * sp
    rz = -gy * sp + gz * cp

    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    wx = rx * cy + rz * sy
    wy = ry
    wz = -rx * sy + rz * cy

    norm = torch.sqrt(wx * wx + wy * wy + wz * wz).clamp_min(1e-12)
    theta = torch.atan2(wx, wz)
    phi = torch.asin((wy / norm).clamp(-1.0, 1.0))

    # Match `sample_erp_circular` padding of 1 column on left & right (width = erp_w + 2)
    u_frac = torch.remainder(theta / (2.0 * math.pi) + 0.5, 1.0)
    grid_x = 2.0 * (u_frac * float(erp_w) + 1.0) / float(erp_w + 2) - 1.0
    grid_y = (-2.0 / math.pi) * phi.clamp(-0.5 * math.pi, 0.5 * math.pi)
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)  # [1, R, R, 2]
    return grid, sec_alpha


def cubemap_camera_specs(cfg: VideoConfig) -> list[tuple[float, float, float, int]]:
    """Return N_eq equatorial (92° FOV) + 2 pole (yaw, pitch, fov, face_res) spherical camera specs."""
    eq_res = max(140, (cfg.eq_face_size // 14) * 14)
    pl_res = max(140, (cfg.pole_face_size // 14) * 14)
    n_eq = max(4, int(cfg.eq_views))
    specs: list[tuple[float, float, float, int]] = []
    for k in range(n_eq):
        yaw = -180.0 + k * (360.0 / float(n_eq))
        specs.append((yaw, 0.0, cfg.eq_fov_deg, eq_res))
    specs.append((0.0, 90.0, cfg.pole_fov_deg, pl_res))
    specs.append((0.0, -90.0, cfg.pole_fov_deg, pl_res))
    return specs


class SphericalVideoDepthEstimator:
    """Streaming 6-face overlapping cubemap Metric Video Depth Anything estimator."""

    def __init__(
        self,
        config: VideoConfig | None = None,
        *,
        device: torch.device | str = "cuda",
        model: Any | None = None,
    ) -> None:
        self.cfg = config or VideoConfig()
        self.device = torch.device(device)
        self._model = model
        self._cams = cubemap_camera_specs(self.cfg)
        self._geom_erp_w: int | None = None
        self._fwd_grids: list[torch.Tensor] = []
        self._sec_alphas: list[torch.Tensor] = []
        self._inv_grids: list[torch.Tensor] = []
        self._inv_weights: list[torch.Tensor] = []
        self._inv_in_fov: list[torch.Tensor] = []

        # Streaming temporal state per cubemap face (reset via `reset_stream()`)
        self._prev_face_inputs: list[torch.Tensor] | None = None
        self._tail_face_depths: list[torch.Tensor] | None = None  # each [INTERP_LEN, R, R]
        self._ema_face_log_offsets: torch.Tensor | None = None  # [6] smooth cross-face log offsets
        # Clip-locked disparity calibration (`disp_true = a * disp_vda + b`) fitted from MoGe-2 keyframes
        self._disp_scale_a: float = 1.0
        self._disp_shift_b: float = 0.0

    def load(self) -> Any:
        """Load Metric Video Depth Anything weights onto `self.device`."""
        if self._model is not None:
            return self._model
        enc = self.cfg.encoder.lower()
        if enc not in _VDA_MODEL_SPECS:
            raise ValueError(f"Unsupported encoder {enc!r}; expected one of {list(_VDA_MODEL_SPECS)}")
        spec = _VDA_MODEL_SPECS[enc]
        _ensure_vda_importable()
        from video_depth_anything.video_depth import VideoDepthAnything

        ckpt_path = hf_hub_download(repo_id=spec["repo_id"], filename=spec["filename"])
        model = VideoDepthAnything(**spec["kwargs"], num_frames=self.cfg.infer_len, metric=True)
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.eval().to(self.device)
        self._model = model
        return model

    def reset_stream(self) -> None:
        """Reset streaming sliding-window state before starting a new video clip."""
        self._prev_face_inputs = None
        self._tail_face_depths = None
        self._ema_face_log_offsets = None

    def set_disparity_calibration(self, scale_a: float, shift_b: float) -> None:
        """Set clip-locked affine disparity calibration (`disp_true = scale_a * disp_vda + shift_b`)."""
        self._disp_scale_a = float(max(0.25, min(12.0, scale_a)))
        self._disp_shift_b = float(max(-0.5, min(0.5, shift_b)))

    def apply_calibration(self, radial_m: torch.Tensor) -> torch.Tensor:
        """Apply clip-locked MoGe-2 metric disparity calibration to raw VDA spherical radial depth."""
        if abs(self._disp_scale_a - 1.0) < 1e-4 and abs(self._disp_shift_b) < 1e-5:
            return radial_m
        disp_raw = torch.where(torch.isinf(radial_m), torch.zeros_like(radial_m), 1.0 / radial_m.clamp_min(0.20))
        disp_cal = (self._disp_scale_a * disp_raw + self._disp_shift_b).clamp_min(0.0)
        return torch.where(
            disp_cal <= (1.0 / self.cfg.sky_far_m),
            torch.full_like(disp_cal, float("inf")),
            1.0 / disp_cal.clamp_min(1e-5),
        )

    def _ensure_geometry(self, erp_w: int) -> None:
        if self._geom_erp_w == erp_w:
            return
        self._geom_erp_w = erp_w
        self._fwd_grids = []
        self._sec_alphas = []
        self._inv_grids = []
        self._inv_weights = []
        self._inv_in_fov = []

        erp_dirs = erp_rays(self.cfg.depth_height, self.cfg.depth_width, device=self.device, dtype=torch.float32)
        for yaw_deg, pitch_deg, fov_deg, face_res in self._cams:
            yaw_r = math.radians(yaw_deg)
            pitch_r = math.radians(pitch_deg)
            fov_r = math.radians(fov_deg)

            fg, sec_a = _precompute_erp_to_face_grid(erp_w, yaw_r, pitch_r, fov_r, face_res, self.device)
            ig, in_fov, w_erp = _project_erp_to_view(erp_dirs, yaw_r, pitch_r, fov_r)

            self._fwd_grids.append(fg)
            self._sec_alphas.append(sec_a)
            self._inv_grids.append(ig)
            self._inv_in_fov.append(in_fov)
            self._inv_weights.append(w_erp)

    @torch.inference_mode()
    def _project_chunk_to_faces(self, erp_batch: torch.Tensor) -> list[torch.Tensor]:
        """Project [T, 3, H, W] ERP frames into 6 ImageNet-normalized [1, T, 3, R, R] face tensors."""
        t_len, _, _, w = erp_batch.shape
        self._ensure_geometry(w)

        erp_pad = torch.cat((erp_batch[..., -1:], erp_batch, erp_batch[..., :1]), dim=-1)
        mean = torch.tensor(_IMAGENET_MEAN, device=self.device, dtype=torch.float32)[None, :, None, None]
        std = torch.tensor(_IMAGENET_STD, device=self.device, dtype=torch.float32)[None, :, None, None]

        faces: list[torch.Tensor] = []
        for fg in self._fwd_grids:
            grid_b = fg.expand(t_len, -1, -1, -1)
            sampled = F.grid_sample(erp_pad, grid_b, mode="bilinear", padding_mode="border", align_corners=False)
            normed = (sampled - mean) / std
            faces.append(normed.unsqueeze(0))  # [1, T, 3, R, R]
        return faces

    @torch.inference_mode()
    def _merge_faces_to_erp(self, face_radials: list[torch.Tensor]) -> torch.Tensor:
        """Align 6 cubemap radial depth streams [T, R, R] and merge seamlessly to [T, Hd, Wd] meters."""
        t_len = face_radials[0].shape[0]
        hd, wd = self.cfg.depth_height, self.cfg.depth_width
        device = self.device

        # Project every face's log-radial depth onto the ERP grid for all T frames
        erp_logs: list[torch.Tensor] = []
        for f_idx, r_face in enumerate(face_radials):
            r_clamped = torch.nan_to_num(r_face, nan=self.cfg.sky_far_m, posinf=self.cfg.sky_far_m).clamp(
                0.25, self.cfg.sky_far_m * 2.0
            )
            log_r = torch.log(r_clamped).unsqueeze(1)  # [T, 1, R, R]
            grid_b = self._inv_grids[f_idx].expand(t_len, -1, -1, -1)
            proj = F.grid_sample(log_r, grid_b, mode="bilinear", padding_mode="border", align_corners=False).squeeze(1)
            erp_logs.append(proj)  # [T, Hd, Wd]

        # Estimate chunk-level cross-face log-scale offsets anchored to equatorial mean (zero global drift!)
        # Sample every 4th frame in chunk for fast robust median estimation
        sample_idx = torch.arange(0, t_len, max(1, t_len // 6), device=device)
        if self._ema_face_log_offsets is None:
            offsets = torch.zeros(len(face_radials), device=device, dtype=torch.float32)
        else:
            offsets = self._ema_face_log_offsets.clone()

        cur_offsets = torch.zeros(len(face_radials), device=device, dtype=torch.float32)
        # 2 Gauss-Seidel passes aligning each face to its overlapping neighbors (0..3 equatorial, 4..5 poles)
        for _ in range(2):
            for f_idx in range(len(face_radials)):
                w_f = self._inv_weights[f_idx]
                in_f = self._inv_in_fov[f_idx]
                num_other = torch.zeros((len(sample_idx), hd, wd), device=device, dtype=torch.float32)
                den_other = torch.zeros((hd, wd), device=device, dtype=torch.float32)
                for j_idx in range(len(face_radials)):
                    if j_idx == f_idx:
                        continue
                    w_j = self._inv_weights[j_idx]
                    num_other = num_other + (erp_logs[j_idx][sample_idx] + cur_offsets[j_idx]) * w_j[None]
                    den_other = den_other + w_j
                ov = in_f & (w_f > 0.05) & (den_other > 0.05)
                if int(ov.sum().item()) > 128:
                    other_mean = num_other[:, ov] / den_other[ov][None]
                    diff = (other_mean - erp_logs[f_idx][sample_idx][:, ov]).reshape(-1)
                    w_ov = (w_f[ov] * den_other[ov]).unsqueeze(0).expand(len(sample_idx), -1).reshape(-1)
                    delta = _weighted_median_1d(diff, w_ov)
                    cur_offsets[f_idx] = float(max(-0.35, min(0.35, delta)))
            # Keep equatorial mean strictly zero so metric meters never drift!
            n_eq = len(face_radials) - 2
            eq_mean = cur_offsets[:n_eq].mean()
            cur_offsets = cur_offsets - eq_mean

        # Smooth cross-face offsets temporally across chunks (EMA alpha=0.25) so zero face-scale jitter
        n_eq = len(face_radials) - 2
        if self._ema_face_log_offsets is None:
            offsets = cur_offsets
        else:
            offsets = 0.75 * self._ema_face_log_offsets + 0.25 * cur_offsets
            offsets = offsets - offsets[:n_eq].mean()
        self._ema_face_log_offsets = offsets

        # Weighted raised-cosine spherical merge across all faces
        acc_log = torch.zeros((t_len, hd, wd), device=device, dtype=torch.float32)
        acc_w = torch.zeros((hd, wd), device=device, dtype=torch.float32)
        for f_idx, log_proj in enumerate(erp_logs):
            w_f = self._inv_weights[f_idx]
            acc_log = acc_log + (log_proj + offsets[f_idx]) * w_f[None]
            acc_w = acc_w + w_f

        merged_log = acc_log / acc_w.clamp_min(1e-6)[None]
        merged_r = torch.exp(merged_log)
        # If the upper horizon ring (30°..50°) is predominantly far sky, clamp zenith (>50°) to +inf too
        # (prevents pure-cloud Zenith pole face from creating a false 8m ceiling!)
        upper_band = merged_r[:, int(hd * 0.22) : int(hd * 0.34), :]
        if float((upper_band >= self.cfg.sky_far_m * 0.65).float().mean().item()) > 0.60:
            zenith_rows = int(hd * 0.22)
            merged_r[:, :zenith_rows, :] = torch.maximum(
                merged_r[:, :zenith_rows, :],
                torch.full_like(merged_r[:, :zenith_rows, :], self.cfg.sky_far_m),
            )
        # Clamp sky/very-far distances smoothly to +inf so stereo disparity is strictly 0 on sky
        merged_r = torch.where(merged_r >= self.cfg.sky_far_m, torch.full_like(merged_r, float("inf")), merged_r)
        return self.apply_calibration(merged_r)

    @torch.inference_mode()
    def process_window_step(
        self,
        new_erp_frames: torch.Tensor,  # [N, 3, H, W] float32 in [0, 1] on GPU (N=32 for first call, N<=22 after)
        *,
        is_final: bool = False,
    ) -> torch.Tensor:
        """Process one streaming temporal window and emit aligned 360° metric depths [M, Hd, Wd].

        Maintains exact Video Depth Anything overlap (`OVERLAP=10`, `INTERP_LEN=8`) across
        arbitrarily long videos with constant VRAM and seamless window cross-fading.
        """
        model = self.load()
        infer_len = self.cfg.infer_len
        overlap = self.cfg.overlap
        interp_len = self.cfg.interp_len
        align_len = overlap - interp_len
        frame_step = infer_len - overlap

        n_real = int(new_erp_frames.shape[0])
        if n_real == 0:
            if is_final and self._tail_face_depths is not None:
                out = self._merge_faces_to_erp(self._tail_face_depths)
                self._tail_face_depths = None
                return out
            return torch.empty((0, self.cfg.depth_height, self.cfg.depth_width), device=self.device)

        is_first = self._prev_face_inputs is None
        needed = infer_len if is_first else frame_step
        if n_real < needed:
            pad_n = needed - n_real
            pad_frames = new_erp_frames[-1:].expand(pad_n, -1, -1, -1)
            erp_padded = torch.cat((new_erp_frames, pad_frames), dim=0)
        else:
            erp_padded = new_erp_frames[:needed]

        new_faces = self._project_chunk_to_faces(erp_padded)

        cur_face_inputs: list[torch.Tensor] = []
        raw_face_radials: list[torch.Tensor] = []
        use_bf16 = self.device.type == "cuda"

        for f_idx, f_in in enumerate(new_faces):
            if is_first:
                win_in = f_in  # [1, 32, 3, R, R]
            else:
                assert self._prev_face_inputs is not None
                win_in = torch.cat((self._prev_face_inputs[f_idx], f_in), dim=1)  # [1, 10+22, 3, R, R]
            cur_face_inputs.append(win_in)

            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_pred = model(win_in)  # [1, 32, R, R] planar depth z in meters
            z_pred = z_pred[0].to(torch.float32).clamp_min(0.20)
            # Exact perspective pinhole z -> spherical radial r = z / cos(alpha)
            r_pred = z_pred * self._sec_alphas[f_idx][None]
            raw_face_radials.append(r_pred)

        # Save conditioned keyframes [0, 12, 24..31] for next streaming window
        kf_idx = torch.tensor(_VDA_KEYFRAMES, device=self.device, dtype=torch.long)
        self._prev_face_inputs = [w_in[:, kf_idx] for w_in in cur_face_inputs]

        if is_first:
            if is_final:
                emitted_faces = [r[:n_real] for r in raw_face_radials]
                self._tail_face_depths = None
                return self._merge_faces_to_erp(emitted_faces)
            # Emit first (32 - 8 = 24) frames, hold last 8 frames for cosine blend with next window!
            emit_n = infer_len - interp_len
            emitted_faces = [r[:emit_n] for r in raw_face_radials]
            self._tail_face_depths = [r[emit_n:] for r in raw_face_radials]
            return self._merge_faces_to_erp(emitted_faces)

        # Subsequent window: align & cosine cross-fade the 8 overlapping frames cleanly!
        assert self._tail_face_depths is not None
        t_ramp = (torch.arange(interp_len, device=self.device, dtype=torch.float32) + 0.5) / float(interp_len)
        w_new = 0.5 * (1.0 - torch.cos(math.pi * t_ramp))[:, None, None]  # [8, 1, 1]

        blended_emit: list[torch.Tensor] = []
        next_tails: list[torch.Tensor] = []
        for f_idx, r_pred in enumerate(raw_face_radials):
            prev_tail = self._tail_face_depths[f_idx]  # [8, R, R]
            new_ov = r_pred[align_len:overlap]  # [8, R, R] (exact same frames as prev_tail!)

            # Tiny multiplicative scale alignment across window seam (clamped to +-15% so metric stays solid)
            valid = (prev_tail < self.cfg.sky_far_m) & (new_ov < self.cfg.sky_far_m) & (prev_tail > 0.25) & (new_ov > 0.25)
            if int(valid.sum().item()) > 256:
                ratio = float(torch.median(torch.log(prev_tail[valid]) - torch.log(new_ov[valid])).item())
                scale = math.exp(max(-0.15, min(0.15, ratio)))
            else:
                scale = 1.0

            r_aligned = r_pred * scale
            ov_blended = torch.exp(
                (1.0 - w_new) * torch.log(prev_tail.clamp_min(0.20))
                + w_new * torch.log(r_aligned[align_len:overlap].clamp_min(0.20))
            )

            if is_final:
                # Emit blended 8 tail frames + all `n_real` new frames!
                blended_emit.append(torch.cat((ov_blended, r_aligned[overlap : overlap + n_real]), dim=0))
            else:
                # Emit blended 8 tail frames + first (frame_step - interp_len = 14) new frames = 22 frames!
                keep_new = frame_step - interp_len
                blended_emit.append(torch.cat((ov_blended, r_aligned[overlap : overlap + keep_new]), dim=0))
                next_tails.append(r_aligned[overlap + keep_new :])

        self._tail_face_depths = None if is_final else next_tails
        return self._merge_faces_to_erp(blended_emit)
