"""Compact binary + texture packaging for Quest 3 WebXR 6DoF scenes and gallery manifest."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vr360.io.images import encode_tb_jpeg
from vr360.sixdof.builder import SixDoFSceneData
from vr360.sixdof.config import SixDoFConfig


def encode_u16_log_depth(
    radial_m: torch.Tensor,
    *,
    min_depth_m: float = 0.45,
    sky_depth_m: float = 60.0,
) -> tuple[np.ndarray, float, float]:
    """Encode metric radial distance [H, W] as little-endian uint16 normalized log-depth."""
    log_min = math.log(min_depth_m)
    log_max = math.log(sky_depth_m)
    d = radial_m.detach().to(device="cpu", dtype=torch.float32).clamp(min_depth_m, sky_depth_m)
    norm = ((torch.log(d) - log_min) / max(log_max - log_min, 1e-6)).clamp(0.0, 1.0)
    q = torch.round(norm * 65535.0).to(torch.int32).numpy().astype("<u2")
    return q, log_min, log_max


def decode_u16_log_depth(
    q_u16: np.ndarray,
    *,
    log_min: float,
    log_max: float,
) -> np.ndarray:
    """Decode little-endian uint16 normalized log-depth back to metric radial distance (float32)."""
    norm = q_u16.astype(np.float32) / 65535.0
    return np.exp(log_min + norm * (log_max - log_min)).astype(np.float32)


def _tensor_rgb_to_u8_hwc(t: torch.Tensor) -> np.ndarray:
    return (
        t.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .contiguous()
        .cpu()
        .numpy()
    )


def export_sixdof_scene(
    scene: SixDoFSceneData,
    scene_dir: Path,
    *,
    title: str,
    config: SixDoFConfig | None = None,
    camera_meta: dict[str, Any] | None = None,
    inpaint_mode: str = "lama",
) -> dict[str, Any]:
    """Write a self-contained WebXR 6DoF scene bundle to `scene_dir` and return its manifest entry."""
    cfg = config or SixDoFConfig()
    scene_dir.mkdir(parents=True, exist_ok=True)

    # 1. Color textures (Baseline DCT JPEG via TurboJPEG — fast load on Quest 3)
    fg_u8 = _tensor_rgb_to_u8_hwc(scene.fg_rgb)
    bg_u8 = _tensor_rgb_to_u8_hwc(scene.bg_rgb)
    encode_tb_jpeg(fg_u8, scene_dir / "fg_color.jpg", quality=cfg.jpeg_quality)
    encode_tb_jpeg(bg_u8, scene_dir / "bg_color.jpg", quality=cfg.jpeg_quality)

    # 2. Grayscale 8-bit Layer-0 alpha mask (PNG compresses ~98%-uniform solid masks tiny!)
    alpha_u8 = (
        scene.fg_alpha.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .contiguous()
        .cpu()
        .numpy()
    )
    Image.fromarray(alpha_u8, mode="L").save(scene_dir / "fg_alpha.png", format="PNG", compress_level=3)

    # 3. Thumbnail for gallery strip
    thumb_t = F.interpolate(
        scene.fg_rgb.detach().unsqueeze(0),
        size=(cfg.thumb_height, cfg.thumb_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    encode_tb_jpeg(_tensor_rgb_to_u8_hwc(thumb_t), scene_dir / "thumb.jpg", quality=85)

    # 4. Compact uint16 log-depth grids + uint8 foreground vertex mask
    fg_u16, log_min, log_max = encode_u16_log_depth(
        scene.fg_mesh_radial_m, min_depth_m=cfg.min_depth_m, sky_depth_m=cfg.sky_depth_m
    )
    bg_u16, _, _ = encode_u16_log_depth(
        scene.bg_mesh_radial_m, min_depth_m=cfg.min_depth_m, sky_depth_m=cfg.sky_depth_m
    )
    fg_mask_u8 = scene.fg_mesh_mask.detach().to(device="cpu", dtype=torch.uint8).contiguous().numpy()

    (scene_dir / "fg_depth.u16").write_bytes(fg_u16.tobytes())
    (scene_dir / "bg_depth.u16").write_bytes(bg_u16.tobytes())
    (scene_dir / "fg_mask.u8").write_bytes(fg_mask_u8.tobytes())

    tex_h, tex_w = int(scene.fg_rgb.shape[1]), int(scene.fg_rgb.shape[2])
    fg_mh, fg_mw = int(fg_u16.shape[0]), int(fg_u16.shape[1])
    bg_mh, bg_mw = int(bg_u16.shape[0]), int(bg_u16.shape[1])

    total_bytes = sum(
        (scene_dir / fname).stat().st_size
        for fname in (
            "fg_color.jpg",
            "bg_color.jpg",
            "fg_alpha.png",
            "fg_depth.u16",
            "bg_depth.u16",
            "fg_mask.u8",
            "thumb.jpg",
        )
    )

    meta: dict[str, Any] = {
        "format": "vr360-sixdof-v1",
        "title": title,
        "tex_width": tex_w,
        "tex_height": tex_h,
        "fg_mesh_width": fg_mw,
        "fg_mesh_height": fg_mh,
        "bg_mesh_width": bg_mw,
        "bg_mesh_height": bg_mh,
        "min_depth_m": cfg.min_depth_m,
        "sky_depth_m": cfg.sky_depth_m,
        "log_min": round(log_min, 6),
        "log_max": round(log_max, 6),
        "cliff_log_thresh": cfg.cliff_log_thresh,
        "head_box_m": cfg.head_box_m,
        "vignette_start_m": cfg.vignette_start_m,
        "vignette_end_m": cfg.vignette_end_m,
        "inpaint_mode": inpaint_mode,
        "bundle_mb": round(total_bytes / (1024 * 1024), 2),
        "files": {
            "fg_color": "fg_color.jpg",
            "bg_color": "bg_color.jpg",
            "fg_alpha": "fg_alpha.png",
            "fg_depth": "fg_depth.u16",
            "bg_depth": "bg_depth.u16",
            "fg_mask": "fg_mask.u8",
            "thumb": "thumb.jpg",
        },
        "camera": camera_meta or {},
        "stats": scene.stats,
    }
    (scene_dir / "scene.json").write_text(json.dumps(meta, indent=2))
    return meta


def write_gallery_manifest(scenes_root: Path) -> Path:
    """Scan `scenes_root` recursively for exported `scene.json` bundles and write `gallery.json`."""
    scenes_root.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for sj in sorted(scenes_root.rglob("scene.json")):
        try:
            meta = json.loads(sj.read_text())
        except Exception:
            continue
        if meta.get("format") != "vr360-sixdof-v1":
            continue
        rel_dir = sj.parent.relative_to(scenes_root).as_posix()
        entries.append(
            {
                "id": rel_dir,
                "title": meta.get("title", sj.parent.name),
                "path": rel_dir,
                "thumb": f"{rel_dir}/{meta.get('files', {}).get('thumb', 'thumb.jpg')}",
                "tex_width": meta.get("tex_width"),
                "tex_height": meta.get("tex_height"),
                "inpaint_mode": meta.get("inpaint_mode", "lama"),
                "bundle_mb": meta.get("bundle_mb"),
                "camera": meta.get("camera", {}),
            }
        )
    manifest_path = scenes_root / "gallery.json"
    manifest_path.write_text(json.dumps({"format": "vr360-gallery-v1", "count": len(entries), "scenes": entries}, indent=2))
    return manifest_path
