"""Compact float16 log-distance + sky mask + JSON metadata cache (PLAN.md §4)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vr360.depth.base import DepthPrediction


def compute_depth_cache_key(
    depth_cfg: Any | None = None,
    src_path: str | Path | None = None,
    *,
    extra: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic 8-char SHA256 digest of depth config + source file stats."""
    payload: dict[str, Any] = {}
    if depth_cfg is not None:
        payload["cfg"] = dataclasses.asdict(depth_cfg) if dataclasses.is_dataclass(depth_cfg) else str(depth_cfg)
    if src_path is not None:
        p = Path(src_path)
        if p.exists():
            st = p.stat()
            payload["src_size"] = st.st_size
            payload["src_mtime_ns"] = st.st_mtime_ns
    if extra:
        payload["extra"] = extra
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:8]


def depth_cache_paths(
    cache_dir: Path,
    photo_stem: str,
    model_name: str,
    *,
    cache_key: str | None = None,
) -> tuple[Path, Path]:
    """Return (npz_path, json_path) for a cached depth prediction."""
    sub = cache_dir / "depth" / model_name
    suffix = f"_{cache_key}" if cache_key else ""
    return sub / f"{photo_stem}{suffix}.npz", sub / f"{photo_stem}{suffix}.json"


def save_depth_cache(
    cache_dir: Path,
    photo_stem: str,
    pred: DepthPrediction,
    *,
    cache_key: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save compact float16 log-distance + uint8 sky mask + JSON metadata to disk."""
    npz_path, json_path = depth_cache_paths(cache_dir, photo_stem, pred.model_name, cache_key=cache_key)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    d = pred.radial_distance_m.detach().to(torch.float32).cpu()
    is_nan = torch.isnan(d)
    sky = torch.isinf(d) | is_nan
    if pred.sky_mask is not None:
        sky = sky | pred.sky_mask.detach().cpu().to(torch.bool)

    d_clean = torch.nan_to_num(d, nan=100.0, posinf=100.0, neginf=1e-3).clamp(1e-3, 1e4)
    d_fin = torch.where(sky, torch.full_like(d_clean, 100.0), d_clean)
    log_d_f16 = torch.log(d_fin).to(torch.float16).numpy()
    sky_u8 = sky.to(torch.uint8).numpy()

    np.savez_compressed(npz_path, log_distance_f16=log_d_f16, sky_mask_u8=sky_u8)

    meta = {
        "photo_stem": photo_stem,
        "model_name": pred.model_name,
        "cache_key": cache_key,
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
    cache_key: str | None = None,
    device: torch.device | str = "cuda",
) -> DepthPrediction | None:
    """Load a cached float16 log-distance DepthPrediction if present on disk."""
    npz_path, json_path = depth_cache_paths(cache_dir, photo_stem, model_name, cache_key=cache_key)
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
