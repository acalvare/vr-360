"""Tests for multi-camera Insta360 (X2/X3/X4/X5/X6) resolution capping, batch discovery, and CLI convert."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from vr360.cli import _discover_erp_jpgs, _resolve_work_dimensions, main
from vr360.config import ComfortConfig, LDIConfig, MoGe2Config, ScaleConfig, SnappingConfig
from vr360.depth.base import DepthPrediction
from vr360.depth.cache import compute_depth_cache_key, save_depth_cache
from vr360.depth.scale import calibrate_metric_depth
from vr360.depth.snapping import snap_depth_edges
from vr360.geometry.spherical import erp_angles
from vr360.io.images import encode_tb_jpeg, get_turbojpeg
from vr360.io.metadata import read_metadata
from vr360.ldi.builder import build_source_ldi
from vr360.stereo.comfort import comfort_angular_shift
from vr360.stereo.renderer import render_ods_ldi


def _write_dummy_jpg(path: Path, width: int, height: int, rgb_val: tuple[int, int, int] = (120, 140, 160)) -> None:
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[..., 0] = rgb_val[0]
    arr[..., 1] = rgb_val[1]
    arr[..., 2] = rgb_val[2]
    encode_tb_jpeg(arr, path, quality=90)


def test_resolve_work_dimensions_all_insta360_cameras() -> None:
    """Verify native-res preservation for X2/X3/X4/X5 18MP and 10K cap for 72MP/120MP exports."""
    # Insta360 X2 (6080x3040) -> stays native 6080x3040 (never upscaled to 10K)
    assert _resolve_work_dimensions(6080, 3040, max_width=10240, max_height=5120) == (6080, 3040)

    # Insta360 X3 / X4 / X5 18 MP (5952x2976) -> stays native 5952x2976
    assert _resolve_work_dimensions(5952, 2976, max_width=10240, max_height=5120) == (5952, 2976)

    # Older/mobile export not divisible by 16 (5380x2690) -> rounded down cleanly to 5376x2688
    assert _resolve_work_dimensions(5380, 2690, max_width=10240, max_height=5120) == (5376, 2688)

    # Insta360 X3 / X4 / X5 72 MP (11968x5984) -> downsampled to 10K cap
    assert _resolve_work_dimensions(11968, 5984, max_width=10240, max_height=5120) == (10240, 5120)

    # Insta360 X6 120 MP (15520x7760) -> downsampled to 10K cap
    assert _resolve_work_dimensions(15520, 7760, max_width=10240, max_height=5120) == (10240, 5120)

    # Opt-in --allow-upscale upscales lower-res X2/X3/X5 to target cap
    assert _resolve_work_dimensions(
        6080, 3040, max_width=10240, max_height=5120, allow_upscale=True
    ) == (10240, 5120)

    # Non-2:1 target must fail fast
    with pytest.raises(ValueError, match="2:1"):
        _resolve_work_dimensions(6080, 3040, max_width=10240, max_height=4096)


def test_discover_erp_jpgs_mixed_folder_and_recursion(tmp_path: Path) -> None:
    """Mixed camera trip folder: keeps 2:1 JPGs, cleanly skips flat photos, stereo outputs, .insp, and Zone.Identifier."""
    day1 = tmp_path / "day1"
    day2 = tmp_path / "day2"
    day1.mkdir()
    day2.mkdir()

    # Valid 2:1 panoramas (top-level + nested, including uppercase .JPG)
    top_x2 = tmp_path / "IMG_X2_001.jpg"
    sub_x3 = day1 / "IMG_X3_002.JPG"
    sub_x5 = day2 / "IMG_X5_003.jpeg"
    _write_dummy_jpg(top_x2, 1520, 760)
    _write_dummy_jpg(sub_x3, 1488, 744)
    _write_dummy_jpg(sub_x5, 1024, 512)

    # Files that must be gracefully skipped (not crash)
    flat_photo = day1 / "flat_4x3.jpg"
    already_tb = day1 / "IMG_X3_002_TB_360.jpg"
    already_3dv = day2 / "old_export_3dv.jpg"
    raw_insp = day2 / "VID_raw.insp"
    corrupt_jpg = day2 / "broken.jpg"
    zone_sidecar = tmp_path / "IMG_X2_001.jpg:Zone.Identifier"

    _write_dummy_jpg(flat_photo, 800, 600)
    _write_dummy_jpg(already_tb, 1024, 512)
    _write_dummy_jpg(already_3dv, 1024, 512)
    raw_insp.write_bytes(b"not-a-jpg-insp-placeholder")
    corrupt_jpg.write_bytes(b"corrupt-bytes")
    zone_sidecar.write_text("[ZoneTransfer]\nZoneId=3\n")

    # Recursive discovery
    valid_rec, skipped_rec = _discover_erp_jpgs(tmp_path, recursive=True)
    valid_paths = [p for p, _, _ in valid_rec]
    assert valid_paths == sorted([top_x2, sub_x3, sub_x5])
    assert dict((p, (w, h)) for p, w, h in valid_rec)[sub_x3] == (1488, 744)

    skipped_map = {p: reason for p, reason in skipped_rec}
    assert flat_photo in skipped_map and "not 2:1" in skipped_map[flat_photo]
    assert already_tb in skipped_map and "already a stereo output" in skipped_map[already_tb]
    assert already_3dv in skipped_map and "already a stereo output" in skipped_map[already_3dv]
    assert raw_insp in skipped_map and ".insp" in skipped_map[raw_insp]
    assert corrupt_jpg in skipped_map and "unreadable" in skipped_map[corrupt_jpg]
    assert zone_sidecar not in skipped_map

    # Non-recursive discovery only sees top-level file
    valid_flat, _ = _discover_erp_jpgs(tmp_path, recursive=False)
    assert [p for p, _, _ in valid_flat] == [top_x2]


def test_non_power_of_two_x3_18mp_aspect_pipeline() -> None:
    """Verify non-power-of-2 2:1 dimensions (1488x744 = 16*93 x 8*93, X3/X5 18MP ratio) run cleanly end-to-end."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w, h = 1488, 744  # Exact 1/4 of Insta360 X3/X5 5952x2976 (w % 16 == 0, h % 8 == 0, h % 16 == 8)

    rgb = torch.full((3, h, w), 0.75, device=device, dtype=torch.float32)
    rgb[:, 180:520, 400:760] = 0.20

    raw_d = torch.full((372, 744), 10.0, device=device, dtype=torch.float32)
    raw_d[:120, :] = float("inf")
    raw_d[90:260, 200:380] = 1.6

    cal = calibrate_metric_depth(raw_d, is_already_metric=True, config=ScaleConfig())
    snapped = snap_depth_edges(cal.radial_m, rgb, config=SnappingConfig())
    assert snapped.radial_m.shape == (h, w)

    _, phi = erp_angles(h, w, device=device, dtype=torch.float32)
    fg_delta = comfort_angular_shift(snapped.radial_m, phi, config=ComfortConfig())
    ldi = build_source_ldi(
        snapped.fg_rgb_clean,
        snapped.radial_m,
        fg_delta,
        boundary_alpha=snapped.boundary_alpha,
        config=LDIConfig(),
    )
    assert ldi.hole_mask.shape == (h, w)
    assert ldi.fg_occluder_mask.shape == (h, w)

    # Populate Layer 1 background with simple constant fill to exercise full renderer shape path
    ldi.bg_rgb = torch.full_like(rgb, 0.75)
    bg_delta = comfort_angular_shift(ldi.bg_radial_m, phi, config=ComfortConfig())
    rendered = render_ods_ldi(ldi, fg_delta, bg_delta)
    assert rendered.left_rgb.shape == (3, h, w)
    assert rendered.right_rgb.shape == (3, h, w)
    assert torch.isfinite(rendered.left_rgb).all()
    assert torch.isfinite(rendered.right_rgb).all()


def test_convert_cli_resume_mirroring_and_clean_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise `vr360 convert` end-to-end: subfolder mirroring, native-res cap, clean output, and --resume."""
    in_dir = tmp_path / "trip_in"
    out_dir = tmp_path / "trip_out"
    cache_dir = tmp_path / "cache"
    sub = in_dir / "iceland" / "day1"
    sub.mkdir(parents=True)

    # Small synthetic X2-style 2:1 photo (1024x512 -> stays native 1024x1024 TB, never upscaled to 10K!)
    src_jpg = sub / "IMG_X2_TEST.jpg"
    _write_dummy_jpg(src_jpg, 1024, 512, rgb_val=(100, 150, 200))
    # Also drop a flat photo that should be skipped gracefully
    _write_dummy_jpg(sub / "flat_snapshot.jpg", 640, 480)

    # Pre-populate exact depth cache key so test doesn't load MoGe-2 weights
    moge_cfg = MoGe2Config()
    key = compute_depth_cache_key(moge_cfg, src_jpg, extra={"roll": 0.0, "pitch": 0.0})
    pred = DepthPrediction(
        radial_distance_m=torch.full((256, 512), 5.0, dtype=torch.float32),
        raw_relative=torch.full((256, 512), 5.0, dtype=torch.float32),
        model_name="moge2",
        scale_factor=1.0,
        is_metric=True,
        sky_mask=torch.zeros((256, 512), dtype=torch.bool),
    )
    save_depth_cache(cache_dir, src_jpg.stem, pred, cache_key=key)

    # Stub BigLaMa so test finishes in ~1s without loading BigLaMa checkpoint
    lama_loads = 0

    class _DummyLaMa:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            nonlocal lama_loads
            lama_loads += 1

        def inpaint_batch(self, img_b: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
            return img_b

    monkeypatch.setattr("vr360.cli.BigLaMaInpainter", _DummyLaMa)

    runner = CliRunner()
    res1 = runner.invoke(
        main,
        [
            "convert",
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
            "--no-matte",
        ],
    )
    assert res1.exit_code == 0, res1.output
    assert "flat_snapshot.jpg" in res1.output and "not 2:1" in res1.output
    assert lama_loads == 1

    # Mirrored output exists at native 1024x1024 TB resolution, with ZERO diagnostics/ clutter!
    out_jpg = out_dir / "iceland" / "day1" / "IMG_X2_TEST_TB_360.jpg"
    assert out_jpg.exists()
    assert not (out_dir / "diagnostics").exists()

    tj = get_turbojpeg()
    ow, oh, _, _ = tj.decode_header(out_jpg.read_bytes())
    assert (ow, oh) == (1024, 1024)

    meta = read_metadata(out_jpg)
    assert meta.get("ExifIFD:ColorSpace") == "sRGB"
    assert "Baseline DCT" in str(meta.get("File:EncodingProcess", ""))
    assert not any(k.startswith("XMP-GPano:") for k in meta)

    # Second run with default --resume skips immediately WITHOUT loading BigLaMa!
    res2 = runner.invoke(
        main,
        [
            "convert",
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
            "--no-matte",
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert "already converted" in res2.output
    assert lama_loads == 1
