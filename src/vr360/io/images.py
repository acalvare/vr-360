"""Fast 120 MP equirectangular JPEG decode, sRGB ICC normalization, and baseline 8K TB encode.

Follows PLAN.md §4:
- Uses PyTurboJPEG DCT-domain scaling to avoid 120 MP float32 OOMs and PIL decompression bombs
- Rejects non-2:1 equirectangular inputs explicitly
- Never runs exif_transpose on 360° equirectangular images
- Normalizes non-sRGB ICC profiles to sRGB
- Encodes baseline (non-progressive) Q95 JPEG for fastest Quest 3 hardware decode
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageCms
from turbojpeg import TJPF_RGB, TJSAMP_420, TJSAMP_444, TurboJPEG

_TURBOJPEG_SINGLETON: dict[str | None, TurboJPEG] = {}

_DEFAULT_LIB_CANDIDATES = (
    Path.home() / ".local" / "lib" / "libturbojpeg.so.0",
    Path.home() / ".local" / "lib" / "libturbojpeg.so",
    Path("/usr/lib/x86_64-linux-gnu/libturbojpeg.so.0"),
    Path("/usr/lib/libturbojpeg.so.0"),
)


def find_turbojpeg_lib(explicit_path: str | None = None) -> str | None:
    """Locate libturbojpeg shared library (system or user-space)."""
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Configured libturbojpeg not found: {explicit_path}")
        return str(p)
    for candidate in _DEFAULT_LIB_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    return None


def get_turbojpeg(lib_path: str | None = None) -> TurboJPEG:
    """Return a cached TurboJPEG instance."""
    resolved = find_turbojpeg_lib(lib_path)
    if resolved not in _TURBOJPEG_SINGLETON:
        _TURBOJPEG_SINGLETON[resolved] = TurboJPEG(resolved)
    return _TURBOJPEG_SINGLETON[resolved]


def _extract_icc_profile(jpeg_bytes: bytes) -> bytes | None:
    """Extract raw ICC profile bytes from a JPEG APP2 marker without decoding pixels."""
    # Lightweight scan of JPEG markers before SOS (0xFFDA)
    n = len(jpeg_bytes)
    if n < 4 or jpeg_bytes[0:2] != b"\xff\xd8":
        return None
    pos = 2
    chunks: dict[int, bytes] = {}
    total_chunks: int | None = None
    while pos + 4 <= n:
        if jpeg_bytes[pos] != 0xFF:
            break
        while pos < n and jpeg_bytes[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = jpeg_bytes[pos]
        pos += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xDA:  # Start of Scan
            break
        if pos + 2 > n:
            break
        seg_len = int.from_bytes(jpeg_bytes[pos : pos + 2], "big")
        seg_start = pos + 2
        seg_end = pos + seg_len
        if seg_end > n:
            break
        if marker == 0xE2 and seg_end - seg_start > 14:
            if jpeg_bytes[seg_start : seg_start + 12] == b"ICC_PROFILE\x00":
                seq_no = jpeg_bytes[seg_start + 12]
                num_markers = jpeg_bytes[seg_start + 13]
                total_chunks = num_markers
                chunks[seq_no] = jpeg_bytes[seg_start + 14 : seg_end]
        pos = seg_end

    if not chunks or total_chunks is None or len(chunks) != total_chunks:
        return None
    return b"".join(chunks[i] for i in range(1, total_chunks + 1))


def _normalize_icc_to_srgb(rgb_u8: np.ndarray, icc_bytes: bytes | None) -> tuple[np.ndarray, bool]:
    """Convert RGB uint8 image from embedded ICC profile to sRGB if non-sRGB.

    Returns:
        (rgb_u8, is_srgb): is_srgb is True when the output pixels are guaranteed to be in sRGB
        (either no profile, already sRGB, or successfully transformed to sRGB); False only when
        an exotic/corrupt profile failed to parse and the original pixels were preserved as-is.
    """
    if not icc_bytes:
        return rgb_u8, True
    try:
        src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        desc = ImageCms.getProfileDescription(src_profile) or ""
        if "srgb" in desc.lower():
            return rgb_u8, True
        dst_profile = ImageCms.createProfile("sRGB")
        transform = ImageCms.buildTransformFromOpenProfiles(
            src_profile,
            dst_profile,
            "RGB",
            "RGB",
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
        )
        pil_img = Image.fromarray(rgb_u8, mode="RGB")
        converted = ImageCms.applyTransform(pil_img, transform)
        return np.asarray(converted, dtype=np.uint8), True
    except Exception as exc:
        warnings.warn(
            f"Failed to parse/convert embedded ICC profile to sRGB ({exc}); preserving original pixel colors.",
            RuntimeWarning,
            stacklevel=2,
        )
        return rgb_u8, False


def _choose_dct_scaling_factor(
    jpeg: TurboJPEG,
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
) -> tuple[int, int] | None:
    """Pick the smallest TurboJPEG DCT scaling factor yielding >= target dimensions."""
    best: tuple[int, int] | None = None
    best_area = src_w * src_h
    for num, denom in jpeg.scaling_factors:
        if num > denom:
            continue
        scaled_w = (src_w * num + denom - 1) // denom
        scaled_h = (src_h * num + denom - 1) // denom
        if scaled_w >= target_w and scaled_h >= target_h:
            area = scaled_w * scaled_h
            if area < best_area:
                best_area = area
                best = (num, denom)
    return best


def decode_erp_jpeg(
    path: str | Path,
    *,
    target_width: int = 8192,
    target_height: int = 4096,
    device: torch.device | str = "cuda",
    lib_path: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Decode a 2:1 equirectangular JPEG directly to [3, target_height, target_width] float32.

    Uses PyTurboJPEG DCT-domain downscaling when the source exceeds target dimensions,
    followed by high-quality antialias bilinear resize on `device`.
    """
    path = Path(path)
    if target_width != 2 * target_height:
        raise ValueError(
            f"Target ERP dimensions must be 2:1, got {target_width}x{target_height}"
        )

    jpeg_bytes = path.read_bytes()
    jpeg = get_turbojpeg(lib_path)
    src_w, src_h, _, _ = jpeg.decode_header(jpeg_bytes)

    aspect = src_w / float(src_h)
    if abs(aspect - 2.0) > 0.02:
        raise ValueError(
            f"Input {path.name} is not 2:1 equirectangular: {src_w}x{src_h} (aspect={aspect:.4f})"
        )

    scaling_factor = _choose_dct_scaling_factor(jpeg, src_w, src_h, target_width, target_height)
    rgb_u8 = jpeg.decode(
        jpeg_bytes,
        pixel_format=TJPF_RGB,
        scaling_factor=scaling_factor,
    )

    icc_bytes = _extract_icc_profile(jpeg_bytes)
    rgb_u8, is_srgb = _normalize_icc_to_srgb(rgb_u8, icc_bytes)

    # Convert to [3, H, W] float32 in [0, 1] without redundant copy when buffer is already writable
    rgb_buf = np.ascontiguousarray(rgb_u8) if rgb_u8.flags.writeable else np.array(rgb_u8, dtype=np.uint8, copy=True)
    tensor = (
        torch.from_numpy(rgb_buf)
        .to(device=device, dtype=torch.float32)
        .permute(2, 0, 1)
        .div_(255.0)
    )
    if tensor.shape[1] != target_height or tensor.shape[2] != target_width:
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        tensor = tensor.clamp_(0.0, 1.0)

    info = {
        "source_width": src_w,
        "source_height": src_h,
        "dct_scaling_factor": scaling_factor,
        "decoded_shape": (int(rgb_u8.shape[1]), int(rgb_u8.shape[0])),
        "work_shape": (target_width, target_height),
        "had_icc_profile": icc_bytes is not None,
        "is_srgb": is_srgb,
    }
    return tensor, info


def stack_top_bottom(
    left_rgb: torch.Tensor,
    right_rgb: torch.Tensor,
) -> np.ndarray:
    """Stack LEFT (top) and RIGHT (bottom) [3, H, W] float32 tensors into uint8 [2H, W, 3]."""
    if left_rgb.shape != right_rgb.shape:
        raise ValueError(
            f"Left/Right shape mismatch: {tuple(left_rgb.shape)} vs {tuple(right_rgb.shape)}"
        )

    def _to_u8_hwc(t: torch.Tensor) -> np.ndarray:
        return (
            t.clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )

    return np.concatenate((_to_u8_hwc(left_rgb), _to_u8_hwc(right_rgb)), axis=0)


def encode_tb_jpeg(
    tb_rgb_u8: np.ndarray,
    out_path: str | Path,
    *,
    quality: int = 95,
    subsample: int = TJSAMP_420,
    lib_path: str | None = None,
) -> Path:
    """Encode an Over-Under RGB uint8 array [2H, W, 3] as a baseline (non-progressive) JPEG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jpeg = get_turbojpeg(lib_path)
    # flags=0 guarantees baseline DCT (non-progressive) encoding for fastest Quest 3 decode
    buf = jpeg.encode(
        np.ascontiguousarray(tb_rgb_u8),
        quality=quality,
        pixel_format=TJPF_RGB,
        jpeg_subsample=subsample,
        flags=0,
    )
    out_path.write_bytes(buf)
    return out_path


__all__ = [
    "TJSAMP_420",
    "TJSAMP_444",
    "decode_erp_jpeg",
    "encode_tb_jpeg",
    "find_turbojpeg_lib",
    "get_turbojpeg",
    "stack_top_bottom",
]
