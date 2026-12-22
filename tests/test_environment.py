"""Tests for GPU/CUDA, PyTurboJPEG, ExifTool metadata stripping, and I/O guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vr360.io.images import decode_erp_jpeg, encode_tb_jpeg, get_turbojpeg
from vr360.io.metadata import ExifToolSession, copy_allowlisted_metadata, read_metadata


def test_cuda_rtx_gpu_available() -> None:
    assert torch.cuda.is_available(), "CUDA must be available on the RTX 4090 machine"
    x = torch.randn((256, 256), device="cuda", dtype=torch.float16)
    y = x @ x.T
    torch.cuda.synchronize()
    assert torch.isfinite(y).all()


def test_turbojpeg_baseline_encode_and_non_2to1_rejected(tmp_path: Path) -> None:
    tj = get_turbojpeg()
    # Encode a non-2:1 image (square 256x256) and confirm decode_erp_jpeg rejects it
    sq = np.full((256, 256, 3), 120, dtype=np.uint8)
    sq_path = tmp_path / "square.jpg"
    sq_path.write_bytes(tj.encode(sq, quality=95))

    with pytest.raises(ValueError, match="not 2:1 equirectangular"):
        decode_erp_jpeg(sq_path, target_width=512, target_height=256, device="cpu")

    # Encode a TB image and confirm baseline (non-progressive) DCT via exiftool
    tb = np.zeros((512, 512, 3), dtype=np.uint8)
    tb[:256, :, 0] = 200
    tb[256:, :, 2] = 200
    tb_path = tmp_path / "out_360_TB.jpg"
    encode_tb_jpeg(tb, tb_path, quality=95)
    meta = read_metadata(tb_path)
    assert meta["File:ImageWidth"] == 512
    assert meta["File:ImageHeight"] == 512
    assert "Baseline" in meta["File:EncodingProcess"]
    assert "Progressive" not in meta["File:EncodingProcess"]


def test_exiftool_strips_gpano_and_respects_strip_gps(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sample_inputs = sorted((repo_root / "input").glob("*.jpg"))
    if not sample_inputs:
        pytest.skip("No sample X6 input JPGs available")
    src = sample_inputs[0]

    tb = np.full((256, 256, 3), 80, dtype=np.uint8)
    dst_keep = tmp_path / "keep_gps_360_TB.jpg"
    dst_strip = tmp_path / "strip_gps_360_TB.jpg"
    encode_tb_jpeg(tb, dst_keep, quality=90)
    encode_tb_jpeg(tb, dst_strip, quality=90)

    with ExifToolSession() as et:
        # First verify source actually has XMP-GPano tags we need to strip
        src_meta = read_metadata(src, session=et)
        assert any(k.startswith("XMP-GPano:") for k in src_meta), "Expected GPano XMP on X6 input"

        copy_allowlisted_metadata(src, dst_keep, strip_gps=False, output_width=8192, output_height=8192, session=et)
        copy_allowlisted_metadata(src, dst_strip, strip_gps=True, output_width=8192, output_height=8192, session=et)

        meta_keep = read_metadata(dst_keep, session=et)
        meta_strip = read_metadata(dst_strip, session=et)

    # Stale GPano MUST be stripped
    assert not any(k.startswith("XMP-GPano:") for k in meta_keep)
    assert not any(k.startswith("XMP-GPano:") for k in meta_strip)
    # Allow-listed camera tags MUST be preserved
    assert meta_keep.get("IFD0:Make") == src_meta.get("IFD0:Make")
    assert meta_keep.get("IFD0:Model") == src_meta.get("IFD0:Model")
    assert meta_keep.get("ExifIFD:DateTimeOriginal") == src_meta.get("ExifIFD:DateTimeOriginal")
    assert meta_keep.get("ExifIFD:ExifImageWidth") == 8192
    assert meta_keep.get("ExifIFD:ExifImageHeight") == 8192
    # No GPS tags when strip_gps=True
    assert not any(k.startswith("GPS:") for k in meta_strip)
