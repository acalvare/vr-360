"""Compact float16 log-distance + sky mask + JSON metadata cache (PLAN.md §4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vr360.depth.base import DepthPrediction


def depth_cache_paths(cache_dir: Path, photo_stem: str, model_name: str) -> tuple[Path, Path]:
    """Return (npz_path, json_path) for a cached depth prediction."""
    sub = cache_dir / "depth" / model_name
    return sub / f"{photo_stem}.npz", sub / f"{photo_stem}.json"


def save_depth_cache(
    cache_dir: Path,
    photo_stem: str,
    pred: DepthPrediction,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save compact float16 log-distance + uint8 sky mask + JSON metadata to disk."""
    npz_path, json_path = depth_cache_paths(cache_dir, photo_stem, pred.model_name)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    d = pred.radial_distance_m.detach().to(torch.float32).cpu()
    sky = torch.isinf(d)
    if pred.sky_mask is not None:
        sky = sky | pred.sky_mask.detach().cpu().to(torch.bool)

    d_fin = torch.where(sky, torch.full_like(d, 100.0), d.clamp(1e-3, 1e4))
    log_d_f16 = torch.log(d_fin).to(torch.float16).numpy()
    sky_u8 = sky.to(torch.uint8).numpy()

    np.savez_compressed(npz_path, log_distance_f16=log_d_f16, sky_mask_u8=sky_u8)

    meta = {
        "photo_stem": photo_stem,
        "model_name": pred.model_name,
        "is_metric": pred.is_metric,
        "scale_factor": pred.scale_factor,
        "shape": list(d.shape),
        "model_meta": pred.meta,
    }
    if extra_meta:
        meta.update(extra_meta)
    json_path.write_text(json.dumps(meta, indent=2))
    return npz_path


def load_depth_cache(
    cache_dir: Path,
    photo_stem: str,
    model_name: str,
    *,
    device: torch.device | str = "cuda",
) -> DepthPrediction | None:
    """Load a cached float16 log-distance DepthPrediction if present on disk."""
    npz_path, json_path = depth_cache_paths(cache_dir, photo_stem, model_name)
    if not (npz_path.exists() and json_path.exists()):
        return None

    meta = json.loads(json_path.read_text())
    with np.load(npz_path) as data:
        log_d = torch.from_numpy(data["log_distance_f16"]).to(device=device, dtype=torch.float32)
        sky = torch.from_numpy(data["sky_mask_u8"]).to(device=device) > 0

    radial = torch.exp(log_d)
    radial = torch.where(sky, torch.full_like(radial, float("inf")), radial)

    return DepthPrediction(
        radial_distance_m=radial,
        raw_relative=radial,
        model_name=meta["model_name"],
        scale_factor=float(meta.get("scale_factor", 1.0)),
        is_metric=bool(meta.get("is_metric", False)),
        sky_mask=sky,
        meta=meta.get("model_meta", {}),
    )
