"""Compact disk cache for source-space 2-layer LDI assets (enables < 0.5 s slider re-renders)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vr360.io.images import encode_tb_jpeg, get_turbojpeg
from vr360.ldi.builder import TwoLayerLDI


def ldi_cache_dir(cache_root: Path, model_name: str, photo_stem: str) -> Path:
    return cache_root / "ldi" / model_name / photo_stem


def save_ldi_cache(
    cache_root: Path,
    model_name: str,
    photo_stem: str,
    ldi: TwoLayerLDI,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save 2-layer LDI compactly (float16 log-depths, uint8 masks/alpha, Q95 JPEG Layer-1 BG)."""
    out_dir = ldi_cache_dir(cache_root, model_name, photo_stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save Layer 1 inpainted background RGB as fast baseline Q96 JPEG (~5 MB vs 96 MB uncompressed)
    bg_u8 = (
        ldi.bg_rgb.detach().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    )
    encode_tb_jpeg(bg_u8, out_dir / "bg_rgb.jpg", quality=96)

    # Save Layer 0 foreground decontaminated RGB as Q96 JPEG
    fg_u8 = (
        ldi.fg_rgb.detach().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    )
    encode_tb_jpeg(fg_u8, out_dir / "fg_rgb.jpg", quality=96)

    # Save depths as float16 log-distance + masks + alpha in compressed npz
    def _to_log_f16(d: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        d_cpu = d.detach().to(torch.float32).cpu()
        is_inf = torch.isinf(d_cpu)
        fin = torch.where(is_inf, torch.full_like(d_cpu, 100.0), d_cpu.clamp(1e-3, 1e4))
        return torch.log(fin).to(torch.float16).numpy(), is_inf.to(torch.uint8).numpy()

    fg_log, fg_inf = _to_log_f16(ldi.fg_radial_m)
    bg_log, bg_inf = _to_log_f16(ldi.bg_radial_m)
    alpha_u8 = ldi.fg_alpha.detach().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()

    np.savez_compressed(
        out_dir / "layers.npz",
        fg_log_f16=fg_log,
        fg_inf_u8=fg_inf,
        bg_log_f16=bg_log,
        bg_inf_u8=bg_inf,
        fg_alpha_u8=alpha_u8,
        hole_mask_u8=ldi.hole_mask.detach().to(torch.uint8).cpu().numpy(),
        fg_occluder_u8=ldi.fg_occluder_mask.detach().to(torch.uint8).cpu().numpy(),
    )

    meta = {
        "photo_stem": photo_stem,
        "model_name": model_name,
        "shape": list(ldi.fg_radial_m.shape),
        "max_band_px": ldi.max_band_px,
    }
    if extra_meta:
        meta.update(extra_meta)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def load_ldi_cache(
    cache_root: Path,
    model_name: str,
    photo_stem: str,
    *,
    device: torch.device | str = "cuda",
) -> TwoLayerLDI | None:
    """Load a cached TwoLayerLDI directly onto `device` for instant re-rendering."""
    out_dir = ldi_cache_dir(cache_root, model_name, photo_stem)
    if not (out_dir / "layers.npz").exists() or not (out_dir / "bg_rgb.jpg").exists():
        return None

    from turbojpeg import TJPF_RGB

    tj = get_turbojpeg()
    meta = json.loads((out_dir / "meta.json").read_text())

    fg_u8 = tj.decode((out_dir / "fg_rgb.jpg").read_bytes(), pixel_format=TJPF_RGB)
    bg_u8 = tj.decode((out_dir / "bg_rgb.jpg").read_bytes(), pixel_format=TJPF_RGB)
    fg_rgb = torch.from_numpy(np.array(fg_u8, copy=True)).to(device=device, dtype=torch.float32).permute(2, 0, 1).div_(255.0)
    bg_rgb = torch.from_numpy(np.array(bg_u8, copy=True)).to(device=device, dtype=torch.float32).permute(2, 0, 1).div_(255.0)

    with np.load(out_dir / "layers.npz") as z:
        fg_d = torch.exp(torch.from_numpy(z["fg_log_f16"]).to(device=device, dtype=torch.float32))
        fg_d = torch.where(torch.from_numpy(z["fg_inf_u8"]).to(device=device) > 0, torch.full_like(fg_d, float("inf")), fg_d)
        bg_d = torch.exp(torch.from_numpy(z["bg_log_f16"]).to(device=device, dtype=torch.float32))
        bg_d = torch.where(torch.from_numpy(z["bg_inf_u8"]).to(device=device) > 0, torch.full_like(bg_d, float("inf")), bg_d)
        fg_alpha = torch.from_numpy(z["fg_alpha_u8"]).to(device=device, dtype=torch.float32).div_(255.0)
        hole_mask = torch.from_numpy(z["hole_mask_u8"]).to(device=device) > 0
        fg_occ = torch.from_numpy(z["fg_occluder_u8"]).to(device=device) > 0

    return TwoLayerLDI(
        fg_rgb=fg_rgb,
        fg_radial_m=fg_d,
        fg_alpha=fg_alpha,
        bg_rgb=bg_rgb,
        bg_radial_m=bg_d,
        hole_mask=hole_mask,
        fg_occluder_mask=fg_occ,
        max_band_px=int(meta.get("max_band_px", 50)),
    )
