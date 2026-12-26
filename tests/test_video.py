"""Tests for the 10-bit 2D -> 3D 360° Over-Under video pipeline (I/O, cubemap depth, NVENC)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from vr360.config import ComfortConfig
from vr360.geometry.spherical import erp_angles, radial_r_to_planar_z
from vr360.stereo.comfort import compute_auto_delta_max_rad
from vr360.video.audit import audit_encoded_video
from vr360.video.config import VideoConfig
from vr360.video.depth import SphericalVideoDepthEstimator, cubemap_camera_specs
from vr360.video.io import (
    VideoFrameWriter,
    discover_erp_videos,
    find_ffmpeg,
    probe_video,
    resolve_video_dimensions,
    rgb_f32_to_p010le_gpu,
    yuv420p10le_to_rgb_f32_gpu,
)
from vr360.video.pipeline import CalibrationCurve, convert_single_video
from vr360.video.render import VideoStereoRenderer, _fill_bg_mirror_1d_hr


def test_bt709_10bit_yuv_p010_roundtrip_accuracy() -> None:
    """Verify exact ITU-R BT.709 10-bit RGB -> P010LE -> YUV420P10LE -> RGB roundtrip precision."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = 64, 128
    # Smooth color ramps (avoids 4:2:0 sharp-edge chroma subsampling error)
    yy = torch.linspace(0.05, 0.95, h, device=device)[:, None].expand(h, w)
    xx = torch.linspace(0.05, 0.95, w, device=device)[None, :].expand(h, w)
    top_rgb = torch.stack((xx, yy, 1.0 - 0.5 * (xx + yy)), dim=0)
    bot_rgb = torch.stack((1.0 - xx, 0.5 * yy + 0.25, xx), dim=0)

    p010_bytes = rgb_f32_to_p010le_gpu(top_rgb, bot_rgb)
    tb_h = 2 * h
    arr = np.frombuffer(p010_bytes, dtype="<u2")
    y_p010 = arr[: tb_h * w].reshape(tb_h, w)
    uv_p010 = arr[tb_h * w :].reshape(tb_h // 2, w)

    # Convert P010LE (MSB-aligned, interleaved UV) -> YUV420P10LE (LSB-aligned, planar U, V) for top eye
    y_top = (y_p010[:h] >> 6).astype("<u2")
    u_top = (uv_p010[: h // 2, 0::2] >> 6).astype("<u2")
    v_top = (uv_p010[: h // 2, 1::2] >> 6).astype("<u2")
    rec_top = yuv420p10le_to_rgb_f32_gpu(y_top.tobytes() + u_top.tobytes() + v_top.tobytes(), h, w, device=device)

    interior_err = float((rec_top[:, 2:-2, 2:-2] - top_rgb[:, 2:-2, 2:-2]).abs().max().item())
    max_err = float((rec_top - top_rgb).abs().max().item())
    assert interior_err < 0.003, f"BT.709 10-bit interior roundtrip error too large: {interior_err:.5f}"
    assert max_err < 0.015, f"BT.709 10-bit border roundtrip error too large: {max_err:.5f}"


def test_resolve_video_dimensions_quest3_and_pcvr() -> None:
    """Verify Quest 3 (5760x5760 cap) and PCVR (7680x7680 cap, native 6K preserved) resolution sizing."""
    # Quest 3 preset: 8K and 6K both cap cleanly to 5760x2880 (5760x5760 TB)
    assert resolve_video_dimensions(7680, 3840, max_width=5760, max_height=2880) == (5760, 2880)
    assert resolve_video_dimensions(6016, 3008, max_width=5760, max_height=2880) == (5760, 2880)

    # PCVR preset: 8K stays full 7680x3840 (7680x7680 TB), while 6K stays exact native 6016x3008!
    assert resolve_video_dimensions(7680, 3840, max_width=7680, max_height=3840) == (7680, 3840)
    assert resolve_video_dimensions(6016, 3008, max_width=7680, max_height=3840) == (6016, 3008)

    # Opt-in allow_upscale upscales 6K to 8K PCVR cap
    assert resolve_video_dimensions(6016, 3008, max_width=7680, max_height=3840, allow_upscale=True) == (7680, 3840)


def test_spherical_video_depth_sliding_window_exact_count_and_radial_recovery() -> None:
    """Verify 6-face cubemap z->r conversion, exact 60-frame sliding-window count, and ±180° wrap continuity."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = VideoConfig(
        eq_face_size=140,
        pole_face_size=140,
        depth_width=256,
        depth_height=128,
        infer_len=32,
        overlap=10,
        interp_len=8,
    )

    # Stub Metric-Video-Depth-Anything returning exact planar z for a constant 4.0 m sphere!
    class _SphereStubModel:
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            b, t, _, h, w = x.shape
            fov_deg = cfg.eq_fov_deg if h == 140 else cfg.pole_fov_deg
            r_const = torch.full((h, w), 4.0, device=x.device, dtype=torch.float32)
            # Note: eq_face_size == pole_face_size == 140 here, use eq_fov for equatorial faces
            z = radial_r_to_planar_z(r_const, fov_x_rad=float(np.deg2rad(fov_deg)))
            return z[None, None].expand(b, t, -1, -1)

    est = SphericalVideoDepthEstimator(config=cfg, device=device, model=_SphereStubModel())
    est.reset_stream()

    # Stream 60 frames in 3 chunks: 32 + 22 + 6 (exact VDA window schedule!)
    f_all = torch.rand((60, 3, 128, 256), device=device, dtype=torch.float32)
    d0 = est.process_window_step(f_all[:32], is_final=False)
    d1 = est.process_window_step(f_all[32:54], is_final=False)
    d2 = est.process_window_step(f_all[54:60], is_final=True)

    assert d0.shape == (24, 128, 256)
    assert d1.shape == (22, 128, 256)
    assert d2.shape == (14, 128, 256)
    d_full = torch.cat((d0, d1, d2), dim=0)
    assert d_full.shape == (60, 128, 256)

    # Equatorial band (rows 32..96) must recover ~4.0 m seamlessly including across x=0 <-> x=W-1!
    eq_band = d_full[:, 32:96, :]
    assert float((eq_band - 4.0).abs().max().item()) < 0.15
    seam_diff = float((eq_band[:, :, 0] - eq_band[:, :, -1]).abs().max().item())
    assert seam_diff < 0.05


    # Also verify clip-locked MoGe-2 disparity calibration (`disp_true = a * disp_vda + b`)
    est.set_disparity_calibration(scale_a=4.0, shift_b=0.0)
    d_scaled = est.apply_calibration(d_full)
    assert float((d_scaled[:, 32:96, :] - 1.0).abs().max().item()) < 0.05


def test_discover_and_nvenc_convert_10bit_av1_and_hevc(tmp_path: Path) -> None:
    """End-to-end streaming 10-bit NVENC AV1 & HEVC conversion + discovery filtering test."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA NVENC required")
    ffmpeg = find_ffmpeg()

    in_dir = tmp_path / "in_vids"
    in_dir.mkdir()
    src_erp = in_dir / "clip_360.mp4"
    src_flat = in_dir / "flat_16x9.mp4"
    src_done = in_dir / "already_TB_360.mp4"
    raw_insv = in_dir / "raw_cam.insv"
    raw_insv.write_bytes(b"insv-stub")

    # Generate tiny 12-frame synthetic 10-bit 2:1 HEVC clip with stereo AAC audio + flat 16:9 clip
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1024x512:rate=50:duration=0.24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.24",
            "-c:v",
            "hevc_nvenc",
            "-profile:v",
            "main10",
            "-pix_fmt",
            "p010le",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-c:a",
            "aac",
            str(src_erp),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30:duration=0.2",
            "-c:v",
            "hevc_nvenc",
            str(src_flat),
        ],
        check=True,
    )
    src_done.write_bytes(src_erp.read_bytes())

    valid, skipped = discover_erp_videos(in_dir, recursive=True)
    assert [v.path for v in valid] == [src_erp]
    skipped_map = {p: reason for p, reason in skipped}
    assert src_flat in skipped_map and "not 2:1" in skipped_map[src_flat]
    assert src_done in skipped_map and "already a stereo" in skipped_map[src_done]
    assert raw_insv in skipped_map and ".insv" in skipped_map[raw_insv]

    class _FastStubDepth:
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            b, t, _, h, w = x.shape
            return torch.full((b, t, h, w), 3.0, device=x.device, dtype=torch.float32)

    info = valid[0]
    for codec, expected_codec in (("av1", "av1"), ("hevc", "hevc")):
        vcfg = VideoConfig(
            work_width=1024,
            work_height=512,
            codec=codec,
            moge_calibrate=False,
            eq_face_size=140,
            pole_face_size=140,
            depth_width=256,
            depth_height=128,
            depth_stride=2,
        )
        est = SphericalVideoDepthEstimator(config=vcfg, device="cuda", model=_FastStubDepth())
        out_mp4 = tmp_path / f"out_{codec}_TB_360.mp4"
        stats = convert_single_video(info, out_mp4, config=vcfg, depth_estimator=est, device="cuda", echo=lambda _: None)

        assert stats["frames_written"] == 12
        out_info = probe_video(out_mp4)
        assert (out_info.width, out_info.height) == (1024, 1024)
        assert out_info.codec_name == expected_codec
        assert out_info.pix_fmt == "yuv420p10le"
        assert out_info.has_audio is True
        assert abs(out_info.fps - 50.0) < 0.05


def test_video_mirror_fill_zero_fg_bleed_and_8_view_cubemap() -> None:
    """Verify 8-view 92° cubemap geometry and zero FG/neighbor color bleed in mirror background fill."""
    specs = cubemap_camera_specs(VideoConfig())
    assert len(specs) == 8
    eq_specs = [s for s in specs if s[1] == 0.0]
    assert len(eq_specs) == 6
    assert all(abs(s[2] - 92.0) < 1e-6 for s in eq_specs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = 256, 512

    # Textured green background (6.0 m) + bright-red FG person (1.2 m) + bright-blue neighbor (2.0 m)
    # separated by only a 24-px rock gap so naive mirroring would jump straight into the blue neighbor!
    xx = torch.linspace(0.0, 1.0, w, device=device)[None, :].expand(h, w)
    rgb = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    rgb[1] = 0.65 + 0.25 * torch.sin(xx * 60.0)  # textured green rock
    radial = torch.full((h, w), 6.0, device=device, dtype=torch.float32)

    # Red foreground subject [200..260], Blue neighboring person [284..340] (24-px gap [260..284])
    rgb[0, 80:180, 200:260] = 1.0
    rgb[1, 80:180, 200:260] = 0.0
    radial[80:180, 200:260] = 1.2

    rgb[2, 80:180, 284:340] = 1.0
    rgb[1, 80:180, 284:340] = 0.0
    radial[80:180, 284:340] = 2.0

    # Unit-test `_fill_bg_mirror_1d_hr` directly behind the red subject
    disp = 1.0 / radial
    bg_disp = torch.full((h, w), 1.0 / 6.0, device=device, dtype=torch.float32)
    hole = torch.zeros((h, w), device=device, dtype=torch.bool)
    hole[90:170, 200:260] = True
    dist_l = torch.full((h, w), 10000, device=device, dtype=torch.int32)
    dist_r = torch.full((h, w), 10000, device=device, dtype=torch.int32)
    cols = torch.arange(w, device=device, dtype=torch.int32)[None, :]
    dist_l[90:170, 200:260] = cols[:, 200:260] - 199
    dist_r[90:170, 200:260] = 260 - cols[:, 200:260]

    filled, verified = _fill_bg_mirror_1d_hr(rgb, hole, disp, bg_disp, dist_l, dist_r, jump_thr=0.05)
    assert bool(verified[90:170, 200:260].all()), "Expected verified background fill behind red subject"
    hole_rgb = filled[:, 90:170, 200:260]
    assert float(hole_rgb[0].max().item()) < 0.02, "Red foreground leaked into Layer-1 mirror fill!"
    assert float(hole_rgb[2].max().item()) < 0.02, "Blue neighbor leaked across narrow 24-px gap!"
    assert float(hole_rgb[1].mean().item()) > 0.55, "Background green texture was not preserved!"

    # P1-1 Leak A regression: put bright magenta 300 px away outside hole; verify ZERO magenta bleeds into boundary!
    rgb_mag = rgb.clone()
    rgb_mag[0, :, :80] = 1.0
    rgb_mag[1, :, :80] = 0.0
    rgb_mag[2, :, :80] = 1.0
    filled_m, _ = _fill_bg_mirror_1d_hr(rgb_mag, hole, disp, bg_disp, dist_l, dist_r, jump_thr=0.05)
    assert float(filled_m[0, 90:170, 200:260].max().item()) < 0.02, "Remote non-hole magenta leaked via 3x3 smoothing!"
    assert float(filled_m[2, 90:170, 200:260].max().item()) < 0.02, "Remote non-hole blue leaked via 3x3 smoothing!"

    # Also smoke-test full `VideoStereoRenderer` in both `ldi` and default `smooth` modes
    for mode in ("ldi", "smooth"):
        vcfg = VideoConfig(work_width=w, work_height=h, ldi_scale=0.5, render_mode=mode)
        renderer = VideoStereoRenderer(w, h, fps=50.0, video_cfg=vcfg, device=device)
        radial_lr = torch.nn.functional.interpolate(radial[None, None], size=(128, 256), mode="nearest")[0, 0]
        left, right = renderer.render_frame(rgb, radial_lr)
        assert left.shape == (3, h, w) and right.shape == (3, h, w)
        assert torch.isfinite(left).all() and torch.isfinite(right).all()
        assert float((left - right).abs().mean().item()) > 0.005


def test_p0_1_calibrate_before_far_clamp_and_p1_4_horizon_comfort_ceiling() -> None:
    """Verify P0-1 (far depth 15-45m preserved after calibration) and P1-4 (floor excluded from video ceiling)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # P0-1: Raw 60 m with scale a=3.53 -> calibrated 17.0 m MUST stay finite (never clamped to +inf!)
    cfg = VideoConfig(eq_face_size=140, pole_face_size=140, depth_width=128, depth_height=64, sky_far_m=50.0)

    class _FarStub:
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            b, t, _, h, w = x.shape
            return torch.full((b, t, h, w), 60.0, device=x.device, dtype=torch.float32)

    est = SphericalVideoDepthEstimator(config=cfg, device=device, model=_FarStub())
    est.reset_stream()
    frames = torch.rand((4, 3, 64, 128), device=device)
    cal = CalibrationCurve(times_s=(0.0, 1.0), log_scales=(float(np.log(3.53)), float(np.log(3.53))), pearson_r=0.95, max_anchor_jump_log=0.0)
    scales = cal.scale_at_times([0.0, 0.25, 0.5, 0.75], device=device)
    d_out = est.process_window_step(frames, frame_scales=scales, is_final=True)
    eq = d_out[:, 20:44, :]
    assert torch.isfinite(eq).all(), "P0-1 regression: raw 60 m with a=3.53 was prematurely clamped to +inf!"
    med_m = float(eq.median().item())
    assert 14.0 < med_m < 24.0, f"Expected calibrated ~17-20 m, got {med_m:.2f} m"

    # P1-4: Close ground floor (-55° elevation, 1.1 m) must NOT pull down video ceiling when auto_phi_limit_deg=40°!
    h_d, w_d = 128, 256
    _, phi = erp_angles(h_d, w_d, device=device, dtype=torch.float32)
    # Scene: distant 8.0 m horizon, close 1.1 m floor at phi < -45°
    radial = torch.full((h_d, w_d), 8.0, device=device, dtype=torch.float32)
    radial[phi < float(np.deg2rad(-45.0)), :] = 1.1
    _, info_full = compute_auto_delta_max_rad(radial, phi, ComfortConfig(auto_phi_limit_deg=None))
    _, info_horiz = compute_auto_delta_max_rad(radial, phi, ComfortConfig(auto_phi_limit_deg=40.0))
    assert info_full["raw_near_deg"] > 1.0, "Expected full-sphere 75° band to be driven by floor"
    assert info_horiz["raw_near_deg"] < 0.4, "Horizon 40° band must ignore floor right below camera!"


def test_audit_video_flags_flat_2d_and_passes_stereo(tmp_path: Path) -> None:
    """Verify automated `audit_encoded_video` rejects flat 2D outputs and passes valid stereo clips."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA NVENC required")
    ffmpeg = find_ffmpeg()
    src_mp4 = tmp_path / "src_360.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=512x256:rate=30:duration=0.3",
            "-c:v", "hevc_nvenc", "-profile:v", "main10", "-pix_fmt", "p010le",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            str(src_mp4),
        ],
        check=True,
    )

    dev = torch.device("cuda")
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 256, device=dev), torch.linspace(0, 1, 512, device=dev), indexing="ij")
    base = torch.stack((0.5 + 0.4 * torch.sin(xx * 40.0), 0.5 + 0.4 * torch.cos(yy * 25.0), 0.5 + 0.4 * torch.sin((xx + yy) * 30.0)), dim=0)

    # 1. Flat 2D fake Over-Under (L == R) MUST FAIL with FLAT_STEREO
    flat_mp4 = tmp_path / "flat_TB_360.mp4"
    with VideoFrameWriter(flat_mp4, eye_width=512, eye_height=256, fps_str="30/1", codec="av1") as wr:
        for _ in range(9):
            wr.write_eye_pair(base, base)
    rep_flat = audit_encoded_video(src_mp4, flat_mp4, audit_dir=tmp_path / "audit_flat", n_frames=4, use_models=False)
    assert rep_flat["verdict"] == "FAIL"
    assert any(f["code"] == "FLAT_STEREO" for f in rep_flat["findings"])

    # 2. Valid shifted stereo clip (pole caps mono, equator shifted cleanly by 10 px) MUST NOT fail!
    stereo_mp4 = tmp_path / "good_TB_360.mp4"
    left = base.clone()
    right = base.clone()
    # Shift equatorial band [40..216] cleanly with positive ODS eye sign (x_L = x_R + 10)
    left[:, 40:216, :] = torch.roll(base[:, 40:216, :], shifts=5, dims=2)
    right[:, 40:216, :] = torch.roll(base[:, 40:216, :], shifts=-5, dims=2)
    with VideoFrameWriter(stereo_mp4, eye_width=512, eye_height=256, fps_str="30/1", codec="av1") as wr:
        for _ in range(9):
            wr.write_eye_pair(left, right)
    rep_good = audit_encoded_video(src_mp4, stereo_mp4, audit_dir=tmp_path / "audit_good", n_frames=4, use_models=False)
    assert rep_good["verdict"] != "FAIL", f"Unexpected QA failure: {rep_good['findings']}"
