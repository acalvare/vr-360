"""End-to-end Option 1 6DoF batch export pipeline (reuses cached MoGe-2 depth cleanly)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from vr360.config import LDIConfig, MattingConfig, MoGe2Config, ScaleConfig, SnappingConfig
from vr360.depth.cache import compute_depth_cache_key, load_depth_cache, save_depth_cache
from vr360.depth.matting import ViTMatteRefiner
from vr360.depth.scale import calibrate_metric_depth
from vr360.depth.snapping import snap_depth_edges
from vr360.geometry.spherical import rotate_erp_horizon
from vr360.io.images import decode_erp_jpeg
from vr360.io.metadata import ExifToolSession, read_metadata
from vr360.ldi.lama import BigLaMaInpainter
from vr360.sixdof.builder import build_sixdof_ldi, inpaint_sixdof_background
from vr360.sixdof.config import SixDoFConfig
from vr360.sixdof.export import export_sixdof_scene, write_gallery_manifest


def _safe_float(val: Any) -> float:
    try:
        return float(val) if val not in (None, "") else 0.0
    except (TypeError, ValueError):
        return 0.0


def _maybe_level(rgb: torch.Tensor, roll_deg: float, pitch_deg: float) -> torch.Tensor:
    if abs(roll_deg) < 0.1 and abs(pitch_deg) < 0.1:
        return rgb
    return rotate_erp_horizon(rgb, roll_rad=math.radians(roll_deg), pitch_rad=math.radians(pitch_deg))


def export_sixdof_batch(
    discovered: list[tuple[Path, int, int]],
    *,
    input_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    config: SixDoFConfig,
    device_str: str = "auto",
    inpaint_mode: str = "auto",
    matte: bool | None = None,
    resume: bool = True,
    force_depth: bool = False,
    roll_deg: float | None = None,
    pitch_deg: float | None = None,
    resolve_dims_fn: Callable[[int, int], tuple[int, int]] | None = None,
    echo: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Convert discovered 2:1 ERP photos into Quest 3 WebXR 6DoF scene bundles + `gallery.json`."""
    if device_str == "cpu":
        device = torch.device("cpu")
    elif device_str == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eff_inpaint = ("lama" if device.type == "cuda" else "fast") if inpaint_mode == "auto" else inpaint_mode
    eff_matte = (device.type == "cuda") if matte is None else bool(matte)

    output_dir.mkdir(parents=True, exist_ok=True)

    todo: list[tuple[Path, Path, int, int, int, int]] = []
    skipped_existing = 0
    for p, src_w, src_h in discovered:
        rel_parent = p.relative_to(input_dir).parent
        scene_dir = output_dir / rel_parent / p.stem
        if resume and (scene_dir / "scene.json").exists():
            skipped_existing += 1
            continue
        if resolve_dims_fn is not None:
            tw, th = resolve_dims_fn(src_w, src_h)
        else:
            if config.allow_upscale or src_w >= config.tex_width:
                tw, th = config.tex_width, config.tex_height
            else:
                tw = max(512, (src_w // 16) * 16)
                th = tw // 2
        todo.append((p, scene_dir, src_w, src_h, tw, th))

    if skipped_existing > 0:
        echo(f"Skipping {skipped_existing} already-exported 6DoF scene(s) (--resume). Use --overwrite to rebuild.")
    if not todo:
        manifest = write_gallery_manifest(output_dir)
        echo(f"All matching 6DoF scenes are already exported ({manifest}).")
        return []

    moge_cfg = MoGe2Config()
    scale_cfg = ScaleConfig()
    snap_cfg = SnappingConfig()
    matte_cfg = MattingConfig(enabled=eff_matte)
    ldi_cfg = LDIConfig()

    poses: dict[Path, tuple[float, float]] = {}
    cam_metas: dict[Path, dict[str, Any]] = {}
    depth_keys: dict[Path, str] = {}

    with ExifToolSession() as et:
        for p, _, _, _, _, _ in todo:
            meta = read_metadata(p, session=et)
            r_deg = roll_deg if roll_deg is not None else _safe_float(meta.get("XMP-GPano:PoseRollDegrees", 0.0))
            p_deg = pitch_deg if pitch_deg is not None else _safe_float(meta.get("XMP-GPano:PosePitchDegrees", 0.0))
            poses[p] = (float(r_deg), float(p_deg))
            cam_metas[p] = {
                "make": meta.get("IFD0:Make") or meta.get("EXIF:Make") or "",
                "model": meta.get("IFD0:Model") or meta.get("EXIF:Model") or "",
                "date": meta.get("ExifIFD:DateTimeOriginal") or meta.get("EXIF:DateTimeOriginal") or "",
            }
            depth_keys[p] = compute_depth_cache_key(
                moge_cfg, p, extra={"roll": round(r_deg, 2), "pitch": round(p_deg, 2)}
            )

    # Stage 1: ensure MoGe-2 depth is cached (reuses exact cache populated by `vr360 convert`!)
    need_depth = [
        item
        for item in todo
        if force_depth or load_depth_cache(cache_dir, item[0].stem, "moge2", cache_key=depth_keys[item[0]], device="cpu") is None
    ]
    if need_depth:
        from vr360.depth.moge2 import MoGe2DepthEstimator

        echo(f"[6DoF Stage 1] Loading MoGe-2 on {device} for {len(need_depth)} uncached photo(s)...")
        est = MoGe2DepthEstimator(config=moge_cfg, device=device)
        est.load()
        for idx, (p, _, _, _, tw, _) in enumerate(need_depth, start=1):
            r_deg, p_deg = poses[p]
            dw = min(3840, tw)
            dh = dw // 2
            src_lr, _ = decode_erp_jpeg(p, target_width=dw, target_height=dh, device=device)
            src_lr = _maybe_level(src_lr, r_deg, p_deg)
            t0 = time.perf_counter()
            pred = est.predict(src_lr, upsample_to_input=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            save_depth_cache(cache_dir, p.stem, pred, cache_key=depth_keys[p], extra_meta={"depth_time_s": round(dt, 3)})
            echo(f"  [{idx}/{len(need_depth)}] MoGe-2 depth {p.name}: {dt:.2f}s")
            del src_lr, pred
        del est
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Stage 2: load optional ViTMatte and BigLaMa once
    lama: BigLaMaInpainter | None = None
    if eff_inpaint == "lama":
        echo(f"[6DoF Stage 2] Loading BigLaMa on {device}...")
        lama = BigLaMaInpainter(repo_id=ldi_cfg.lama_repo_id, filename=ldi_cfg.lama_filename, device=device)
        lama.load()

    matting_refiner: ViTMatteRefiner | None = None
    if eff_matte:
        echo(f"[6DoF Stage 2] Loading ViTMatte on {device}...")
        matting_refiner = ViTMatteRefiner(config=matte_cfg, device=device)
        matting_refiner.load()

    exported: list[dict[str, Any]] = []
    for idx, (p, scene_dir, _, _, tw, th) in enumerate(todo, start=1):
        t_start = time.perf_counter()
        r_deg, p_deg = poses[p]
        src_rgb, _ = decode_erp_jpeg(p, target_width=tw, target_height=th, device=device)
        src_rgb = _maybe_level(src_rgb, r_deg, p_deg)

        raw_pred = load_depth_cache(cache_dir, p.stem, "moge2", cache_key=depth_keys[p], device=device)
        assert raw_pred is not None

        cal = calibrate_metric_depth(
            raw_pred.radial_distance_m,
            is_already_metric=raw_pred.is_metric,
            model_sky_mask=raw_pred.sky_mask,
            config=scale_cfg,
        )

        # Snap depth edges (on CPU, downscale snapping to <=2048w if needed? No, 4K snapping is fast,
        # and keeping full target size keeps crisp silhouette alignment!)
        snapped = snap_depth_edges(cal.radial_m, src_rgb, config=snap_cfg)
        if matting_refiner is not None:
            matted = matting_refiner.refine(snapped, src_rgb)
            eff_radial = matted.radial_m
            eff_alpha = matted.boundary_alpha
            eff_fg_rgb = matted.fg_rgb_clean
            del snapped, matted
        else:
            eff_radial = snapped.radial_m
            eff_alpha = snapped.boundary_alpha
            eff_fg_rgb = snapped.fg_rgb_clean
            del snapped

        # If target texture resolution differs from radial_m (should match), guard cleanly
        if eff_radial.shape != (th, tw):
            eff_radial = F.interpolate(eff_radial[None, None], size=(th, tw), mode="nearest")[0, 0]

        scene = build_sixdof_ldi(eff_fg_rgb, eff_radial, boundary_alpha=eff_alpha, config=config)
        scene, inp_stats = inpaint_sixdof_background(scene, inpainter=lama, mode=eff_inpaint, ldi_config=ldi_cfg)
        meta = export_sixdof_scene(
            scene,
            scene_dir,
            title=p.stem,
            config=config,
            camera_meta=cam_metas[p],
            inpaint_mode=eff_inpaint,
        )
        exported.append(meta)
        elapsed = time.perf_counter() - t_start
        echo(
            f"  [{idx}/{len(todo)}] {p.relative_to(input_dir)} -> {scene_dir.relative_to(output_dir)}/ "
            f"[{tw}x{th}, {eff_inpaint}{'+matte' if eff_matte else ''}, {meta['bundle_mb']:.1f} MB] "
            f"in {elapsed:.1f}s (fg={scene.stats['fg_active_pct']}%, hole={inp_stats['hole_pct']}%)"
        )
        del src_rgb, raw_pred, cal, eff_radial, eff_alpha, eff_fg_rgb, scene
        if device.type == "cuda":
            torch.cuda.empty_cache()

    manifest = write_gallery_manifest(output_dir)
    echo(f"Gallery manifest updated: {manifest}")
    return exported
