"""Command-line interface for vr360 (verify, calibrate, baseline, convert, bakeoff)."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import click
import numpy as np
import torch
import torch.nn.functional as F

from vr360.calibration.chart import CALIBRATION_VARIANTS, generate_calibration_panoramas
from vr360.config import (
    BaselineDepthConfig,
    ComfortConfig,
    IOConfig,
    LDIConfig,
    MattingConfig,
    MoGe2Config,
    ScaleConfig,
    SnappingConfig,
)
from vr360.depth.cache import (
    compute_depth_cache_key,
    depth_cache_paths,
    load_depth_cache,
    save_depth_cache,
)
from vr360.depth.matting import ViTMatteRefiner
from vr360.depth.scale import calibrate_metric_depth
from vr360.depth.snapping import snap_depth_edges
from vr360.geometry.spherical import erp_angles, rotate_erp_horizon
from vr360.io.diagnostics import (
    render_bakeoff_comparison,
    render_contact_sheet,
    render_gallery_overview,
)
from vr360.io.images import decode_erp_jpeg, encode_tb_jpeg, get_turbojpeg, stack_top_bottom
from vr360.io.metadata import ExifToolSession, copy_allowlisted_metadata, find_exiftool, read_metadata
from vr360.ldi.builder import build_source_ldi
from vr360.ldi.cache import compute_ldi_cache_tag, save_ldi_cache
from vr360.ldi.inpaint import inpaint_ldi_background
from vr360.ldi.lama import BigLaMaInpainter
from vr360.stereo.comfort import comfort_angular_shift, compute_auto_comfort_shift
from vr360.stereo.renderer import render_ods_1d, render_ods_ldi


def _resolve_horizon_pose(
    jpg_path: Path,
    *,
    et: ExifToolSession,
    roll_override_deg: float | None = None,
    pitch_override_deg: float | None = None,
) -> tuple[float, float]:
    """Read XMP-GPano pose roll/pitch (degrees) before stripping, applying explicit CLI overrides."""

    def _safe_float(val: Any) -> float:
        try:
            return float(val) if val not in (None, "") else 0.0
        except (TypeError, ValueError):
            return 0.0

    roll_deg = roll_override_deg
    pitch_deg = pitch_override_deg
    if roll_deg is None or pitch_deg is None:
        meta = read_metadata(jpg_path, session=et)
        if roll_deg is None:
            roll_deg = _safe_float(meta.get("XMP-GPano:PoseRollDegrees", 0.0))
        if pitch_deg is None:
            pitch_deg = _safe_float(meta.get("XMP-GPano:PosePitchDegrees", 0.0))
    return float(roll_deg or 0.0), float(pitch_deg or 0.0)


def _maybe_level_erp(rgb: torch.Tensor, roll_deg: float, pitch_deg: float) -> torch.Tensor:
    """Apply spherical horizon leveling when pose roll/pitch exceeds 0.1 degrees."""
    if abs(roll_deg) < 0.1 and abs(pitch_deg) < 0.1:
        return rgb
    return rotate_erp_horizon(rgb, roll_rad=math.radians(roll_deg), pitch_rad=math.radians(pitch_deg))


_STEREO_OUTPUT_SUFFIXES = ("_tb_360", "_360_tb", "_3dv")


def _resolve_work_dimensions(
    src_w: int,
    src_h: int,
    *,
    max_width: int,
    max_height: int,
    allow_upscale: bool = False,
) -> tuple[int, int]:
    """Choose working 2:1 per-eye (width, height) for any Insta360 camera (X2/X3/X4/X5/X6).

    - High-res exports (X6 120 MP `15520x7760`, X3/X4/X5 72 MP `11968x5984`) downsample cleanly
      to `(max_width, max_height)` (default 10K `10240x5120` -> `10240x10240` Over-Under).
    - Lower-res exports (X2 `6080x3040`, X3/X5 18 MP `5952x2976`) stay at their native 2:1
      resolution (rounded down to a multiple of 16 so height is a multiple of 8) unless
      `allow_upscale=True`, avoiding blurry upscaling and wasted GPU/headset memory!
    """
    if max_width != 2 * max_height:
        raise ValueError(f"Target per-eye dimensions must be 2:1, got {max_width}x{max_height}")
    if allow_upscale or src_w >= max_width:
        return max_width, max_height
    # Round down to nearest multiple of 16 (ensuring h = w // 2 is a multiple of 8 -> divisible by 4)
    w = max(512, (src_w // 16) * 16)
    return w, w // 2


def _discover_erp_jpgs(
    input_dir: Path,
    *,
    recursive: bool = True,
) -> tuple[list[tuple[Path, int, int]], list[tuple[Path, str]]]:
    """Discover valid 2:1 equirectangular JPGs (supporting X2/X3/X4/X5/X6) and list skipped files.

    Uses fast JPEG header inspection (<0.1 ms/file) to cleanly skip flat non-2:1 photos,
    already-converted stereo outputs (`*_TB_360.jpg`, `*_360_TB.jpg`, `*_3dv.jpg`), and
    Windows Zone.Identifier sidecars without aborting a batch.
    """
    it = input_dir.rglob("*") if recursive else input_dir.iterdir()
    all_files = sorted(p for p in it if p.is_file() and ":Zone.Identifier" not in p.name)
    candidates = [p for p in all_files if p.suffix.lower() in (".jpg", ".jpeg")]
    insp_files = [p for p in all_files if p.suffix.lower() == ".insp"]

    tj = get_turbojpeg()
    valid: list[tuple[Path, int, int]] = []
    skipped: list[tuple[Path, str]] = [
        (p, "raw Insta360 .insp file (export as 2:1 stitched JPG in Insta360 Studio first)")
        for p in insp_files
    ]
    for p in candidates:
        stem_low = p.stem.lower()
        if any(stem_low.endswith(suf) for suf in _STEREO_OUTPUT_SUFFIXES):
            skipped.append((p, "already a stereo output"))
            continue
        try:
            # Read only the first 64 KB (more than enough for JPEG SOF header!)
            with p.open("rb") as f:
                head = f.read(65536)
            src_w, src_h, _, _ = tj.decode_header(head)
        except Exception:
            try:
                src_w, src_h, _, _ = tj.decode_header(p.read_bytes())
            except Exception as exc:
                skipped.append((p, f"unreadable JPEG header ({exc})"))
                continue
        aspect = src_w / float(max(src_h, 1))
        if abs(aspect - 2.0) > 0.02:
            skipped.append((p, f"not 2:1 360° equirectangular ({src_w}x{src_h})"))
            continue
        valid.append((p, int(src_w), int(src_h)))
    return valid, skipped


def _list_input_jpgs(input_dir: Path) -> list[Path]:
    """Return sorted valid .jpg/.jpeg files in input_dir (ignoring Windows Zone.Identifier)."""
    return sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in (".jpg", ".jpeg")
        and ":Zone.Identifier" not in p.name
    )


def _focus_crops_for_photo(stem: str, w: int, h: int) -> list[tuple[str, int, int]]:
    """Return tailored 1:1 8K close-up crop coordinates for bake-off comparison sheets."""
    # Photo-specific regions flagged during M0 Quest 3 review:
    if "133453_00_230" in stem:
        # User's face straddling +-180° wrap seam + flag/cliff edge
        return [
            ("Wrap Seam Face & Head Edges (theta=±180°)", 0, int(h * 0.48)),
            ("Left Cliff / Flagpole Silhouette", int(w * 0.21), int(h * 0.36)),
        ]
    if "103858_00_221" in stem:
        # Conical hats / people on raft + standing rower against water & trees
        return [
            ("Raft Passengers & Conical Hats", int(w * 0.24), int(h * 0.65)),
            ("Standing Rower & Shoreline Trees", int(w * 0.32), int(h * 0.48)),
        ]
    if "154141_00_207" in stem:
        return [
            ("Wrap Seam Face & Head Edges (theta=±180°)", 0, int(h * 0.50)),
            ("Foreground Swimmers & Umbrella", int(w * 0.045), int(h * 0.56)),
        ]
    if "180510_00_024" in stem:
        return [
            ("Center Diner Hair & Shoulders", int(w * 0.53), int(h * 0.46)),
            ("Wrap Seam Diner Face (theta=±180°)", 0, int(h * 0.50)),
        ]
    if "091412_00_046" in stem:
        return [
            ("Wrap Seam Head Silhouette (theta=±180°)", 0, int(h * 0.50)),
            ("Boat Canopy & Railing vs Bay", int(w * 0.08), int(h * 0.48)),
        ]
    if "095210_00_216" in stem:
        return [
            ("Wrap Seam Face & Hair (theta=±180°)", 0, int(h * 0.50)),
            ("Overlook People vs Distant Valley", int(w * 0.09), int(h * 0.52)),
        ]
    return [
        ("Wrap Seam ±180°", 0, int(h * 0.50)),
        ("Foreground Horizon Subject", int(w * 0.16), int(h * 0.54)),
    ]


@click.group()
def main() -> None:
    """vr360: Insta360 (X2/X3/X4/X5/X6) to Meta Quest 3 Stereoscopic 3D 360° Pipeline."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


@main.command()
def verify() -> None:
    """Verify RTX 4090 GPU, PyTorch CUDA, PyTurboJPEG, and exiftool."""
    click.echo("=== vr360 Environment Verification ===")
    click.echo(f"Python:      {os.sys.version.split()[0]}")
    click.echo(f"PyTorch:     {torch.__version__}")
    click.echo(f"CUDA avail:  {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise click.ClickException("CUDA is not available!")

    dev_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024**3)
    click.echo(f"GPU:         {dev_name} ({vram_gib:.2f} GiB VRAM)")

    a = torch.randn((512, 512), device="cuda", dtype=torch.float16)
    b = a @ a.T
    torch.cuda.synchronize()
    click.echo(f"CUDA matmul: OK (mean={b.float().mean().item():.4f})")

    tj = get_turbojpeg()
    dummy = np.zeros((64, 128, 3), dtype=np.uint8)
    dummy[..., 0] = 200
    enc = tj.encode(dummy, quality=95)
    dec = tj.decode(enc)
    assert dec.shape == dummy.shape
    click.echo(f"TurboJPEG:   OK (scaling factors={len(tj.scaling_factors)})")

    exe = find_exiftool()
    with ExifToolSession(exe) as et:
        ver = et.execute("-ver").strip()
    click.echo(f"ExifTool:    OK (v{ver} at {exe})")


@main.command()
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path("output/calibration"),
    show_default=True,
)
@click.option("--width", type=int, default=8192, show_default=True)
@click.option("--height", type=int, default=4096, show_default=True)
@click.option("--quality", type=int, default=95, show_default=True)
def calibrate(output_dir: Path, width: int, height: int, quality: int) -> None:
    """Generate the Quest 3 calibration panorama in _360_TB, _TB_360, and _3dv variants."""
    t0 = time.perf_counter()
    written = generate_calibration_panoramas(
        output_dir,
        width=width,
        height=height,
        quality=quality,
        variants=CALIBRATION_VARIANTS,
    )
    elapsed = time.perf_counter() - t0
    click.echo(f"Generated {len(written)} calibration panoramas in {elapsed:.2f}s:")
    for suffix, path in written.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        click.echo(f"  [{suffix}] {path} ({size_mb:.2f} MiB)")


@main.command()
@click.option(
    "--input-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("input"),
    show_default=True,
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path("output/m0_baseline"),
    show_default=True,
)
@click.option("--width", type=int, default=8192, show_default=True)
@click.option("--height", type=int, default=4096, show_default=True)
@click.option("--quality", type=int, default=95, show_default=True)
@click.option("--median-distance-m", type=float, default=3.0, show_default=True)
@click.option("--strip-gps", is_flag=True, default=False, help="Strip GPS tags from outputs.")
@click.option("--limit", type=int, default=0, help="Optional limit on number of images (0 = all).")
def baseline(
    input_dir: Path,
    output_dir: Path,
    width: int,
    height: int,
    quality: int,
    median_distance_m: float,
    strip_gps: bool,
    limit: int,
) -> None:
    """Run Milestone 0 rough baseline (DA² -> 1D ODS warp, no inpainting) on input JPGs."""
    jpgs = _list_input_jpgs(input_dir)
    if limit > 0:
        jpgs = jpgs[:limit]
    if not jpgs:
        raise click.ClickException(f"No input JPGs found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comfort_cfg = ComfortConfig()
    io_cfg = IOConfig(work_width=width, work_height=height, jpeg_quality=quality, strip_gps=strip_gps)
    depth_cfg = BaselineDepthConfig(m0_median_distance_m=median_distance_m, circular_two_pass=False)

    click.echo(f"Loading DA² ({depth_cfg.model_id}) on {device}...")
    from vr360.depth.models import DA2DepthEstimator

    t_load0 = time.perf_counter()
    estimator = DA2DepthEstimator(config=depth_cfg, device=device)
    estimator.load()
    load_s = time.perf_counter() - t_load0
    click.echo(f"DA² loaded in {load_s:.2f}s. Processing {len(jpgs)} photos...")

    _, phi = erp_angles(height, width, device=device, dtype=torch.float32)

    report: list[dict[str, Any]] = []
    sheet_paths: list[Path] = []

    with ExifToolSession() as et:
        for idx, jpg_path in enumerate(jpgs, start=1):
            t_img0 = time.perf_counter()
            stem = jpg_path.stem
            click.echo(f"[{idx}/{len(jpgs)}] {jpg_path.name}")

            t0 = time.perf_counter()
            src_rgb, dec_info = decode_erp_jpeg(
                jpg_path,
                target_width=io_cfg.work_width,
                target_height=io_cfg.work_height,
                device=device,
            )
            t_decode = time.perf_counter() - t0

            t0 = time.perf_counter()
            depth_pred = estimator.predict(src_rgb, upsample_to_input=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_depth = time.perf_counter() - t0

            t0 = time.perf_counter()
            delta_rad = comfort_angular_shift(
                depth_pred.radial_distance_m,
                phi,
                config=comfort_cfg,
                apply_soft_knee=True,
            )
            rendered = render_ods_1d(
                src_rgb,
                depth_pred.radial_distance_m,
                delta_rad,
                fill_mode="background",
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_render = time.perf_counter() - t0

            t0 = time.perf_counter()
            tb_u8 = stack_top_bottom(rendered.left_rgb, rendered.right_rgb)
            out_jpg = output_dir / f"{stem}{io_cfg.output_suffix}"
            encode_tb_jpeg(tb_u8, out_jpg, quality=io_cfg.jpeg_quality)
            copy_allowlisted_metadata(
                jpg_path,
                out_jpg,
                strip_gps=io_cfg.strip_gps,
                output_width=io_cfg.work_width,
                output_height=io_cfg.work_height * 2,
                session=et,
            )
            t_encode = time.perf_counter() - t0

            total_photo_s = time.perf_counter() - t_img0

            sheet_path = diag_dir / f"{stem}_contact_sheet.png"
            render_contact_sheet(
                title=stem,
                src_rgb=src_rgb,
                depth_m=depth_pred.radial_distance_m,
                left_rgb=rendered.left_rgb,
                right_rgb=rendered.right_rgb,
                left_disocc=rendered.left_disocclusion,
                right_disocc=rendered.right_disocclusion,
                shift_px=rendered.shift_px,
                out_path=sheet_path,
                stats={"runtime_s": total_photo_s},
            )
            sheet_paths.append(sheet_path)
            report.append(
                {
                    "input": str(jpg_path),
                    "output_jpg": str(out_jpg),
                    "runtime_s": round(total_photo_s, 3),
                    "decode_s": round(t_decode, 3),
                    "depth_s": round(t_depth, 3),
                    "render_s": round(t_render, 3),
                    "encode_s": round(t_encode, 3),
                    "dct_scaling_factor": dec_info["dct_scaling_factor"],
                }
            )
            del src_rgb, depth_pred, delta_rad, rendered, tb_u8
            if device.type == "cuda":
                torch.cuda.empty_cache()

    render_gallery_overview(sheet_paths, diag_dir / "m0_baseline_gallery_overview.png")
    (diag_dir / "m0_baseline_report.json").write_text(json.dumps(report, indent=2))


def _run_m1_m3_for_photo(
    *,
    jpg_path: Path,
    src_rgb: torch.Tensor,
    model_name: str,
    raw_pred: Any,
    metric_ref_pred: Any | None,
    phi_hr: torch.Tensor,
    lama: BigLaMaInpainter,
    et: ExifToolSession,
    output_dir: Path,
    cache_dir: Path,
    comfort_cfg: ComfortConfig,
    scale_cfg: ScaleConfig,
    snap_cfg: SnappingConfig,
    ldi_cfg: LDIConfig,
    io_cfg: IOConfig,
    depth_time_s: float,
    decode_time_s: float,
    matting_refiner: ViTMatteRefiner | None = None,
    save_cache: bool = False,
    preserve_original_icc: bool = False,
    out_jpg_path: Path | None = None,
    write_diagnostics: bool = True,
    diag_dir: Path | None = None,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute M1 (calibration + snapping + ViTMatte) + M3 (LDI + LaMa + grain + render + encode)."""
    device = src_rgb.device
    stem = jpg_path.stem
    eff_diag_dir = diag_dir if diag_dir is not None else (output_dir / "diagnostics")
    if write_diagnostics:
        eff_diag_dir.mkdir(parents=True, exist_ok=True)

    # 1. M1 Metric scale calibration + sky->inf + nadir->ground + seam continuity
    t0 = time.perf_counter()
    cal = calibrate_metric_depth(
        raw_pred.radial_distance_m,
        is_already_metric=raw_pred.is_metric,
        model_sky_mask=raw_pred.sky_mask,
        metric_ref_m=metric_ref_pred.radial_distance_m if metric_ref_pred is not None else None,
        metric_ref_valid=(~metric_ref_pred.sky_mask) if (metric_ref_pred is not None and metric_ref_pred.sky_mask is not None) else None,
        config=scale_cfg,
    )
    t_scale = time.perf_counter() - t0

    # 2. M1 Multiscale bimodal edge snapping
    t0 = time.perf_counter()
    snapped = snap_depth_edges(cal.radial_m, src_rgb, config=snap_cfg)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_snap = time.perf_counter() - t0

    # 2b. Depth-trimap-guided ViTMatte hair-level alpha matting + regularized FG color recovery
    if matting_refiner is not None and matting_refiner.cfg.enabled:
        t0 = time.perf_counter()
        matted = matting_refiner.refine(snapped, src_rgb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_matte = time.perf_counter() - t0
        eff_radial = matted.radial_m
        eff_alpha = matted.boundary_alpha
        eff_fg_rgb = matted.fg_rgb_clean
        matte_stats = matted.stats
        del snapped, matted
    else:
        t_matte = 0.0
        eff_radial = snapped.radial_m
        eff_alpha = snapped.boundary_alpha
        eff_fg_rgb = snapped.fg_rgb_clean
        matte_stats = {"enabled": False, "tiles_matted": 0}
        del snapped

    # 3. M1 Auto per-photo C1 angular-shift comfort knee + 50°->75° smoothstep pole fade
    t0 = time.perf_counter()
    fg_delta_rad, comfort_info = compute_auto_comfort_shift(
        eff_radial,
        phi_hr,
        config=comfort_cfg,
    )
    # 4. M3 Source-space 2-layer LDI band construction + background depth extrapolation
    ldi = build_source_ldi(
        eff_fg_rgb,
        eff_radial,
        fg_delta_rad,
        boundary_alpha=eff_alpha,
        config=ldi_cfg,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_ldi_build = time.perf_counter() - t0

    # 5. M3 Single-pass foreground-sanitized context + batched 1K LaMa + local grain matching
    t0 = time.perf_counter()
    ldi, inpaint_stats = inpaint_ldi_background(ldi, lama, config=ldi_cfg)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inpaint = time.perf_counter() - t0

    # Compute Layer 1 background shift using the EXACT same auto comfort parameters
    auto_cfg = ComfortConfig(
        ipd_m=comfort_cfg.ipd_m,
        pole_fade_start_deg=comfort_cfg.pole_fade_start_deg,
        pole_fade_end_deg=comfort_cfg.pole_fade_end_deg,
        knee_start_deg=comfort_cfg.knee_start_deg,
        max_shift_deg=float(comfort_info["auto_delta_max_deg"]),
        auto_near_percentile=comfort_cfg.auto_near_percentile,
        rho_guard_ratio=comfort_cfg.rho_guard_ratio,
        far_taper_start_m=comfort_cfg.far_taper_start_m,
        far_infinity_m=comfort_cfg.far_infinity_m,
    )
    bg_delta_rad = comfort_angular_shift(
        ldi.bg_radial_m,
        phi_hr,
        config=auto_cfg,
        apply_soft_knee=True,
        auto_delta_max=False,
        apply_far_taper=True,
    )

    # 6. M3 Crack-free per-layer GPU ODS renderer
    t0 = time.perf_counter()
    rendered = render_ods_ldi(ldi, fg_delta_rad, bg_delta_rad)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_render = time.perf_counter() - t0

    # 7. Stack Over-Under Baseline JPEG (`*_TB_360.jpg`) + allow-listed EXIF (GPano stripped)
    t0 = time.perf_counter()
    tb_u8 = stack_top_bottom(rendered.left_rgb, rendered.right_rgb)
    out_jpg = out_jpg_path if out_jpg_path is not None else (output_dir / f"{stem}{io_cfg.output_suffix}")
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    encode_tb_jpeg(tb_u8, out_jpg, quality=io_cfg.jpeg_quality)
    copy_allowlisted_metadata(
        jpg_path,
        out_jpg,
        strip_gps=io_cfg.strip_gps,
        output_width=io_cfg.work_width,
        output_height=io_cfg.work_height * 2,
        preserve_original_icc=preserve_original_icc,
        session=et,
    )
    t_encode = time.perf_counter() - t0

    total_photo_s = (
        decode_time_s
        + depth_time_s
        + t_scale
        + t_snap
        + t_matte
        + t_ldi_build
        + t_inpaint
        + t_render
        + t_encode
    )

    if save_cache:
        ldi_tag = compute_ldi_cache_tag(
            io_cfg.work_width,
            io_cfg.work_height,
            matte=bool(matte_stats.get("enabled", False)),
            configs={"scale": scale_cfg, "snap": snap_cfg, "ldi": ldi_cfg},
        )
        save_ldi_cache(
            cache_dir,
            model_name,
            stem,
            ldi,
            cache_tag=ldi_tag,
            extra_meta={
                "scale_telemetry": cal.telemetry,
                "comfort": comfort_info,
                "matting": matte_stats,
                "inpaint": inpaint_stats,
            },
        )

    sheet_path: Path | None = None
    if write_diagnostics:
        sheet_path = eff_diag_dir / f"{stem}_contact_sheet.png"
        render_contact_sheet(
            title=f"{stem} [{model_name.upper()}]",
            src_rgb=src_rgb,
            depth_m=eff_radial,
            left_rgb=rendered.left_rgb,
            right_rgb=rendered.right_rgb,
            left_disocc=rendered.left_disocclusion,
            right_disocc=rendered.right_disocclusion,
            shift_px=rendered.shift_px,
            out_path=sheet_path,
            stats={"runtime_s": total_photo_s},
            stage_label=f"M1+M3 ({model_name.upper()}{'+ViTMatte' if matte_stats.get('enabled') else ''})",
            ldi_bg_rgb=ldi.bg_rgb,
            ldi_hole_mask=ldi.hole_mask,
        )

    telemetry = {
        "photo_stem": stem,
        "model": model_name,
        "work_resolution": [io_cfg.work_width, io_cfg.work_height],
        "output_resolution": [io_cfg.work_width, io_cfg.work_height * 2],
        "output_jpg": str(out_jpg),
        "output_size_mb": round(out_jpg.stat().st_size / (1024 * 1024), 2),
        "contact_sheet": str(sheet_path) if sheet_path is not None else None,
        "scale_telemetry": cal.telemetry,
        "comfort": comfort_info,
        "matting": matte_stats,
        "inpaint": inpaint_stats,
        "max_shift_px": round(float(rendered.shift_px.max().item()), 2),
        "disocc_pct_left": round(100.0 * float(rendered.left_disocclusion.float().mean().item()), 3),
        "disocc_pct_right": round(100.0 * float(rendered.right_disocclusion.float().mean().item()), 3),
        "timings_s": {
            "decode": round(decode_time_s, 3),
            "depth": round(depth_time_s, 3),
            "scale": round(t_scale, 3),
            "snap": round(t_snap, 3),
            "matte": round(t_matte, 3),
            "ldi_build": round(t_ldi_build, 3),
            "inpaint_lama": round(t_inpaint, 3),
            "render_ldi": round(t_render, 3),
            "encode_exif": round(t_encode, 3),
            "total_photo": round(total_photo_s, 3),
        },
    }
    return telemetry, eff_radial, rendered.left_rgb, rendered.right_rgb


@main.command()
@click.option("--model", type=click.Choice(["da2", "moge2"]), default="moge2", show_default=True)
@click.option(
    "--input-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("input"),
    show_default=True,
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path("output/final_10k"),
    show_default=True,
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=Path("cache"),
    show_default=True,
)
@click.option("--width", type=int, default=10240, show_default=True, help="Max per-eye ERP width (10240 -> 10K TB).")
@click.option(
    "--height",
    type=int,
    default=None,
    help="Max per-eye ERP height (defaults to width // 2).",
)
@click.option(
    "--allow-upscale",
    is_flag=True,
    default=False,
    help="Upscale lower-res X2/X3/X5 18MP photos to --width/--height (default: keep native 2:1 resolution).",
)
@click.option("--quality", type=int, default=95, show_default=True)
@click.option("--strip-gps", is_flag=True, default=False, help="Strip GPS coordinates from exported JPEGs.")
@click.option("--recursive/--no-recursive", default=True, show_default=True, help="Mirror nested input subfolders.")
@click.option("--resume/--overwrite", default=True, show_default=True, help="Skip photos that already exist in output.")
@click.option(
    "--diagnostics/--no-diagnostics",
    default=False,
    show_default=True,
    help="Write PNG contact sheets & JSON report into output/diagnostics/.",
)
@click.option("--force-depth", is_flag=True, default=False, help="Ignore cached depth and re-run depth model.")
@click.option("--matte/--no-matte", default=True, show_default=True, help="Run ViTMatte hair/edge alpha matting.")
@click.option("--save-ldi-cache/--no-ldi-cache", default=False, show_default=True, help="Save compact 2-layer LDI cache.")
@click.option("--roll-deg", type=float, default=None, help="Optional horizon roll override in degrees (default: auto from GPano).")
@click.option("--pitch-deg", type=float, default=None, help="Optional horizon pitch override in degrees (default: auto from GPano).")
@click.option("--photo", type=str, default="", help="Optional substring filter to process specific photo(s).")
@click.option("--limit", type=int, default=0)
def convert(
    model: str,
    input_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    width: int,
    height: int | None,
    allow_upscale: bool,
    quality: int,
    strip_gps: bool,
    recursive: bool,
    resume: bool,
    diagnostics: bool,
    force_depth: bool,
    matte: bool,
    save_ldi_cache: bool,
    roll_deg: float | None,
    pitch_deg: float | None,
    photo: str,
    limit: int,
) -> None:
    """Convert Insta360 X2/X3/X4/X5/X6 2:1 360° JPG libraries into Quest 3 Over-Under 3D JPGs."""
    eff_height = width // 2 if height is None else height
    if width < 512 or width != 2 * eff_height:
        raise click.ClickException(
            f"Target per-eye dimensions must be 2:1 with width >= 512, got {width}x{eff_height}"
        )

    discovered, skipped_files = _discover_erp_jpgs(input_dir, recursive=recursive)
    for sp, reason in skipped_files:
        click.echo(f"  [skip] {sp.relative_to(input_dir)}: {reason}")

    if photo:
        discovered = [(p, sw, sh) for p, sw, sh in discovered if photo in str(p.relative_to(input_dir))]
    if limit > 0:
        discovered = discovered[:limit]
    if not discovered:
        raise click.ClickException(f"No matching 2:1 equirectangular JPGs found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    base_io_cfg = IOConfig(
        work_width=width,
        work_height=eff_height,
        allow_upscale=allow_upscale,
        jpeg_quality=quality,
        strip_gps=strip_gps,
    )

    # Resolve mirrored output paths and skip already-converted photos when --resume is active
    todo: list[tuple[Path, Path, int, int, int, int]] = []
    skipped_existing = 0
    for p, src_w, src_h in discovered:
        rel_parent = p.relative_to(input_dir).parent
        out_jpg = output_dir / rel_parent / f"{p.stem}{base_io_cfg.output_suffix}"
        if resume and out_jpg.exists() and out_jpg.stat().st_size > 0:
            skipped_existing += 1
            continue
        work_w, work_h = _resolve_work_dimensions(
            src_w, src_h, max_width=width, max_height=eff_height, allow_upscale=allow_upscale
        )
        todo.append((p, out_jpg, src_w, src_h, work_w, work_h))

    if skipped_existing > 0:
        click.echo(f"Skipping {skipped_existing} already-converted photo(s) (--resume). Use --overwrite to re-render.")
    if not todo:
        click.echo("All matching 360° photos are already converted!")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comfort_cfg = ComfortConfig()
    scale_cfg = ScaleConfig()
    snap_cfg = SnappingConfig()
    matte_cfg = MattingConfig(enabled=matte)
    ldi_cfg = LDIConfig()
    depth_cfg: Any = BaselineDepthConfig() if model == "da2" else MoGe2Config()

    # Resolve per-photo horizon pose & config-hashed depth cache keys
    poses: dict[Path, tuple[float, float]] = {}
    depth_keys: dict[Path, str] = {}
    moge_keys: dict[Path, str] = {}
    moge_cfg_ref = MoGe2Config()
    with ExifToolSession() as et_pose:
        for p, _, _, _, _, _ in todo:
            r_deg, p_deg = _resolve_horizon_pose(
                p, et=et_pose, roll_override_deg=roll_deg, pitch_override_deg=pitch_deg
            )
            poses[p] = (r_deg, p_deg)
            pose_extra = {"roll": round(r_deg, 2), "pitch": round(p_deg, 2)}
            depth_keys[p] = compute_depth_cache_key(depth_cfg, p, extra=pose_extra)
            moge_keys[p] = compute_depth_cache_key(moge_cfg_ref, p, extra=pose_extra)

    # Stage 1 (stage-by-stage batching): compute & cache depth for all photos lacking cache
    depth_times: dict[Path, float] = {}
    need_depth = [
        item
        for item in todo
        if force_depth
        or load_depth_cache(cache_dir, item[0].stem, model, cache_key=depth_keys[item[0]], device="cpu") is None
    ]
    preloaded_single: tuple[Path, torch.Tensor, dict[str, Any], float] | None = None
    if need_depth:
        if model == "da2":
            from vr360.depth.models import DA2DepthEstimator

            est: Any = DA2DepthEstimator(config=depth_cfg, device=device)
            max_depth_in_w = 2048
        else:
            from vr360.depth.moge2 import MoGe2DepthEstimator

            est = MoGe2DepthEstimator(config=depth_cfg, device=device)
            # 3840x1920 hits libjpeg-turbo's fast 1/4 SIMD IDCT on 120 MP X6 JPGs
            # and supplies crisp >1:1 pixels for X2/X3/X4/X5/X6 1024x1024 equatorial views!
            max_depth_in_w = 3840
        click.echo(f"[Stage 1] Loading {model.upper()} on {device} for {len(need_depth)} photos...")
        est.load()
        for idx, (p, _, _, _, work_w, work_h) in enumerate(need_depth, start=1):
            r_deg, p_deg = poses[p]
            depth_in_w = min(max_depth_in_w, work_w)
            depth_in_h = depth_in_w // 2
            if len(todo) == 1:
                t_dec0 = time.perf_counter()
                src_full, dec_info = decode_erp_jpeg(p, target_width=work_w, target_height=work_h, device=device)
                src_full = _maybe_level_erp(src_full, r_deg, p_deg)
                t_dec = time.perf_counter() - t_dec0
                if (work_h, work_w) != (depth_in_h, depth_in_w):
                    src_lr = F.interpolate(
                        src_full.unsqueeze(0),
                        size=(depth_in_h, depth_in_w),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    ).squeeze(0)
                else:
                    src_lr = src_full
                preloaded_single = (p, src_full, dec_info, t_dec)
            else:
                src_lr, _ = decode_erp_jpeg(p, target_width=depth_in_w, target_height=depth_in_h, device=device)
                src_lr = _maybe_level_erp(src_lr, r_deg, p_deg)
            t0 = time.perf_counter()
            pred = est.predict(src_lr, upsample_to_input=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            depth_times[p] = dt
            save_depth_cache(
                cache_dir,
                p.stem,
                pred,
                cache_key=depth_keys[p],
                extra_meta={"depth_time_s": round(dt, 3)},
            )
            click.echo(f"  [{idx}/{len(need_depth)}] {model.upper()} depth {p.name}: {dt:.2f}s")
            del src_lr, pred
        del est
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for p, _, _, _, _, _ in todo:
        if p not in depth_times:
            _, jp = depth_cache_paths(cache_dir, p.stem, model, cache_key=depth_keys[p])
            depth_times[p] = float(json.loads(jp.read_text()).get("depth_time_s", 0.0)) if jp.exists() else 0.0

    # Stage 2+3: load BigLaMa (+ ViTMatte) ONCE and process every photo (supporting mixed X2/X3/X5/X6 sizes!)
    click.echo(f"[Stage 2+3] Loading BigLaMa{' + ViTMatte' if matte else ''} on {device}...")
    lama = BigLaMaInpainter(repo_id=ldi_cfg.lama_repo_id, filename=ldi_cfg.lama_filename, device=device)
    lama.load()
    matting_refiner: ViTMatteRefiner | None = None
    if matte:
        matting_refiner = ViTMatteRefiner(config=matte_cfg, device=device)
        matting_refiner.load()

    phi_cache: dict[tuple[int, int], torch.Tensor] = {}
    sheets: list[Path] = []
    rows: list[dict[str, Any]] = []
    diag_root = output_dir / "diagnostics"
    with ExifToolSession() as et:
        for idx, (p, out_jpg, src_w, src_h, work_w, work_h) in enumerate(todo, start=1):
            if (work_h, work_w) not in phi_cache:
                _, phi_cache[(work_h, work_w)] = erp_angles(work_h, work_w, device=device, dtype=torch.float32)
            phi_hr = phi_cache[(work_h, work_w)]

            if preloaded_single is not None and preloaded_single[0] == p:
                _, src_rgb, dec_info, t_dec = preloaded_single
                preloaded_single = None
            else:
                r_deg, p_deg = poses[p]
                t_dec0 = time.perf_counter()
                src_rgb, dec_info = decode_erp_jpeg(p, target_width=work_w, target_height=work_h, device=device)
                src_rgb = _maybe_level_erp(src_rgb, r_deg, p_deg)
                t_dec = time.perf_counter() - t_dec0

            raw_pred = load_depth_cache(cache_dir, p.stem, model, cache_key=depth_keys[p], device=device)
            assert raw_pred is not None
            moge_ref = (
                load_depth_cache(cache_dir, p.stem, "moge2", cache_key=moge_keys[p], device=device)
                if model == "da2"
                else None
            )
            dt = depth_times.get(p, 0.0)
            photo_io_cfg = IOConfig(
                work_width=work_w,
                work_height=work_h,
                allow_upscale=allow_upscale,
                jpeg_quality=quality,
                strip_gps=strip_gps,
            )

            tel, snap_d, l_rgb, r_rgb = _run_m1_m3_for_photo(
                jpg_path=p,
                src_rgb=src_rgb,
                model_name=model,
                raw_pred=raw_pred,
                metric_ref_pred=moge_ref,
                phi_hr=phi_hr,
                lama=lama,
                et=et,
                output_dir=output_dir,
                cache_dir=cache_dir,
                comfort_cfg=comfort_cfg,
                scale_cfg=scale_cfg,
                snap_cfg=snap_cfg,
                ldi_cfg=ldi_cfg,
                io_cfg=photo_io_cfg,
                depth_time_s=dt,
                decode_time_s=t_dec,
                matting_refiner=matting_refiner,
                save_cache=save_ldi_cache,
                preserve_original_icc=not bool(dec_info.get("is_srgb", True)),
                out_jpg_path=out_jpg,
                write_diagnostics=diagnostics,
                diag_dir=diag_root / p.relative_to(input_dir).parent if diagnostics else None,
            )
            rows.append(tel)
            if tel["contact_sheet"]:
                sheets.append(Path(tel["contact_sheet"]))
            tm = tel["timings_s"]
            res_tag = f"{work_w}x{work_h * 2}" + (" (native)" if src_w < width and not allow_upscale else "")
            click.echo(
                f"  [{idx}/{len(todo)}] {p.relative_to(input_dir)} -> {out_jpg.relative_to(output_dir)} "
                f"[{res_tag}] total={tm['total_photo']:.2f}s (depth={tm['depth']:.2f}s snap={tm['snap']:.2f}s "
                f"matte={tm['matte']:.2f}s ldi={tm['ldi_build']:.2f}s lama={tm['inpaint_lama']:.2f}s "
                f"render={tm['render_ldi']:.2f}s enc={tm['encode_exif']:.2f}s) | "
                f"max_shift={tel['max_shift_px']:.1f}px"
            )
            del src_rgb, raw_pred, moge_ref, snap_d, l_rgb, r_rgb
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if diagnostics:
        diag_root.mkdir(parents=True, exist_ok=True)
        if len(sheets) > 1:
            render_gallery_overview(sheets, diag_root / f"m3_{model}_gallery_overview.png")
        (diag_root / f"m3_{model}_report.json").write_text(json.dumps(rows, indent=2))


@main.command()
@click.option(
    "--input-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("input"),
    show_default=True,
)
@click.option(
    "--output-root",
    type=click.Path(path_type=Path),
    default=Path("output"),
    show_default=True,
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=Path("cache"),
    show_default=True,
)
@click.option("--width", type=int, default=8192, show_default=True)
@click.option("--height", type=int, default=4096, show_default=True)
@click.option("--quality", type=int, default=95, show_default=True)
@click.option("--strip-gps", is_flag=True, default=False)
@click.option("--force-depth", is_flag=True, default=False)
@click.option("--matte/--no-matte", default=True, show_default=True)
@click.option("--limit", type=int, default=0)
def bakeoff(
    input_dir: Path,
    output_root: Path,
    cache_dir: Path,
    width: int,
    height: int,
    quality: int,
    strip_gps: bool,
    force_depth: bool,
    matte: bool,
    limit: int,
) -> None:
    """Run full M1+M2+M3 bake-off for BOTH DA² and MoGe-2 on all input photos + side-by-side sheets."""
    jpgs = _list_input_jpgs(input_dir)
    if limit > 0:
        jpgs = jpgs[:limit]
    if not jpgs:
        raise click.ClickException(f"No input JPGs found in {input_dir}")

    out_da2 = output_root / "m3_da2"
    out_moge2 = output_root / "m3_moge2"
    out_cmp = output_root / "bakeoff_comparisons"
    for d in (out_da2, out_moge2, out_cmp):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comfort_cfg = ComfortConfig()
    scale_cfg = ScaleConfig()
    snap_cfg = SnappingConfig()
    matte_cfg = MattingConfig(enabled=matte)
    ldi_cfg = LDIConfig()
    io_cfg = IOConfig(work_width=width, work_height=height, jpeg_quality=quality, strip_gps=strip_gps)

    moge_cfg = MoGe2Config()
    da2_cfg = BaselineDepthConfig(circular_two_pass=True)
    moge_keys = {p.stem: compute_depth_cache_key(moge_cfg, p) for p in jpgs}
    da2_keys = {p.stem: compute_depth_cache_key(da2_cfg, p) for p in jpgs}

    # --- Stage A: MoGe-2 metric depth for all photos -> float16 cache ---
    moge_times: dict[str, float] = {}
    need_moge = [
        p
        for p in jpgs
        if force_depth or load_depth_cache(cache_dir, p.stem, "moge2", cache_key=moge_keys[p.stem], device="cpu") is None
    ]
    if need_moge:
        from vr360.depth.moge2 import MoGe2DepthEstimator

        click.echo(f"[Stage A] Loading MoGe-2 ({moge_cfg.model_id}) on {device} for {len(need_moge)} photos...")
        moge = MoGe2DepthEstimator(config=moge_cfg, device=device)
        moge.load()
        for idx, p in enumerate(need_moge, start=1):
            src_lr, _ = decode_erp_jpeg(p, target_width=3840, target_height=1920, device=device)
            t0 = time.perf_counter()
            pred = moge.predict(src_lr, upsample_to_input=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            moge_times[p.stem] = dt
            save_depth_cache(
                cache_dir, p.stem, pred, cache_key=moge_keys[p.stem], extra_meta={"depth_time_s": round(dt, 3)}
            )
            click.echo(
                f"  [{idx}/{len(need_moge)}] MoGe-2 {p.name}: {dt:.2f}s "
                f"(sky={pred.meta.get('sky_pct')}%, max_view_adj={pred.meta.get('max_view_scale_adj_pct')}%)"
            )
            del src_lr, pred
        del moge
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- Stage B: DA² circular 2-pass depth for all photos -> float16 cache ---
    da2_times: dict[str, float] = {}
    need_da2 = [
        p
        for p in jpgs
        if force_depth or load_depth_cache(cache_dir, p.stem, "da2", cache_key=da2_keys[p.stem], device="cpu") is None
    ]
    if need_da2:
        from vr360.depth.models import DA2DepthEstimator

        click.echo(f"[Stage B] Loading DA² ({da2_cfg.model_id}) on {device} for {len(need_da2)} photos...")
        da2 = DA2DepthEstimator(config=da2_cfg, device=device)
        da2.load()
        for idx, p in enumerate(need_da2, start=1):
            src_lr, _ = decode_erp_jpeg(p, target_width=2048, target_height=1024, device=device)
            t0 = time.perf_counter()
            pred = da2.predict(src_lr, upsample_to_input=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            da2_times[p.stem] = dt
            save_depth_cache(
                cache_dir, p.stem, pred, cache_key=da2_keys[p.stem], extra_meta={"depth_time_s": round(dt, 3)}
            )
            click.echo(f"  [{idx}/{len(need_da2)}] DA² (2-pass circular) {p.name}: {dt:.2f}s")
            del src_lr, pred
        del da2
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Read cached depth times for any pre-cached photos
    for p in jpgs:
        if p.stem not in moge_times:
            _, jp = depth_cache_paths(cache_dir, p.stem, "moge2", cache_key=moge_keys[p.stem])
            moge_times[p.stem] = float(json.loads(jp.read_text()).get("depth_time_s", 0.0)) if jp.exists() else 0.0
        if p.stem not in da2_times:
            _, jp = depth_cache_paths(cache_dir, p.stem, "da2", cache_key=da2_keys[p.stem])
            da2_times[p.stem] = float(json.loads(jp.read_text()).get("depth_time_s", 0.0)) if jp.exists() else 0.0

    # --- Stage C: Single-pass LDI + LaMa + grain + render + encode for BOTH models + comparisons ---
    click.echo(
        f"[Stage C] Loading BigLaMa{' + ViTMatte' if matte else ''} on {device} "
        f"for M1+M3 rendering across {len(jpgs)} photos x 2 models..."
    )
    lama = BigLaMaInpainter(repo_id=ldi_cfg.lama_repo_id, filename=ldi_cfg.lama_filename, device=device)
    lama.load()
    matting_refiner: ViTMatteRefiner | None = None
    if matte:
        matting_refiner = ViTMatteRefiner(config=matte_cfg, device=device)
        matting_refiner.load()
    _, phi_hr = erp_angles(height, width, device=device, dtype=torch.float32)

    da2_rows: list[dict[str, Any]] = []
    moge_rows: list[dict[str, Any]] = []
    da2_sheets: list[Path] = []
    moge_sheets: list[Path] = []
    cmp_sheets: list[Path] = []

    with ExifToolSession() as et:
        for idx, p in enumerate(jpgs, start=1):
            stem = p.stem
            click.echo(f"[{idx}/{len(jpgs)}] Processing M1+M3 for {p.name}...")
            t_dec0 = time.perf_counter()
            src_rgb, dec_info = decode_erp_jpeg(p, target_width=width, target_height=height, device=device)
            t_dec = time.perf_counter() - t_dec0

            moge_pred = load_depth_cache(cache_dir, stem, "moge2", cache_key=moge_keys[stem], device=device)
            da2_pred = load_depth_cache(cache_dir, stem, "da2", cache_key=da2_keys[stem], device=device)
            assert moge_pred is not None and da2_pred is not None

            # Run MoGe-2 M1+M3
            moge_tel, moge_d_hr, moge_l, moge_r = _run_m1_m3_for_photo(
                jpg_path=p,
                src_rgb=src_rgb,
                model_name="moge2",
                raw_pred=moge_pred,
                metric_ref_pred=None,
                phi_hr=phi_hr,
                lama=lama,
                et=et,
                output_dir=out_moge2,
                cache_dir=cache_dir,
                comfort_cfg=comfort_cfg,
                scale_cfg=scale_cfg,
                snap_cfg=snap_cfg,
                ldi_cfg=ldi_cfg,
                io_cfg=io_cfg,
                depth_time_s=moge_times[stem],
                decode_time_s=t_dec,
                matting_refiner=matting_refiner,
                preserve_original_icc=not bool(dec_info.get("is_srgb", True)),
            )
            # Offload full-res MoGe-2 outputs to CPU before running DA² to prevent 12K+ VRAM OOM!
            moge_d_hr = moge_d_hr.cpu()
            moge_l = moge_l.cpu()
            moge_r = moge_r.cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            moge_rows.append(moge_tel)
            moge_sheets.append(Path(moge_tel["contact_sheet"]))
            tm_m = moge_tel["timings_s"]
            click.echo(
                f"    MoGe-2: {tm_m['total_photo']:.2f}s (depth={tm_m['depth']:.2f}s snap={tm_m['snap']:.2f}s "
                f"lama={tm_m['inpaint_lama']:.2f}s render={tm_m['render_ldi']:.2f}s) | "
                f"tiles={moge_tel['inpaint']['tiles_inpainted']} | max_shift={moge_tel['max_shift_px']:.1f}px"
            )

            # Run DA² M1+M3 (using MoGe-2 metric depth vote alongside floor-plane camera-height fit!)
            da2_tel, da2_d_hr, da2_l, da2_r = _run_m1_m3_for_photo(
                jpg_path=p,
                src_rgb=src_rgb,
                model_name="da2",
                raw_pred=da2_pred,
                metric_ref_pred=moge_pred,
                phi_hr=phi_hr,
                lama=lama,
                et=et,
                output_dir=out_da2,
                cache_dir=cache_dir,
                comfort_cfg=comfort_cfg,
                scale_cfg=scale_cfg,
                snap_cfg=snap_cfg,
                ldi_cfg=ldi_cfg,
                io_cfg=io_cfg,
                depth_time_s=da2_times[stem],
                decode_time_s=t_dec,
                matting_refiner=matting_refiner,
                preserve_original_icc=not bool(dec_info.get("is_srgb", True)),
            )
            da2_d_hr = da2_d_hr.cpu()
            da2_l = da2_l.cpu()
            da2_r = da2_r.cpu()
            da2_rows.append(da2_tel)
            da2_sheets.append(Path(da2_tel["contact_sheet"]))
            tm_d = da2_tel["timings_s"]
            click.echo(
                f"    DA²:    {tm_d['total_photo']:.2f}s (depth={tm_d['depth']:.2f}s snap={tm_d['snap']:.2f}s "
                f"lama={tm_d['inpaint_lama']:.2f}s render={tm_d['render_ldi']:.2f}s) | "
                f"tiles={da2_tel['inpaint']['tiles_inpainted']} | max_shift={da2_tel['max_shift_px']:.1f}px"
            )

            # Side-by-side DA² vs. MoGe-2 comparison sheet with 1:1 close-up crops
            cmp_path = out_cmp / f"{stem}_da2_vs_moge2.png"
            render_bakeoff_comparison(
                photo_stem=stem,
                da2_depth_m=da2_d_hr,
                moge2_depth_m=moge_d_hr,
                da2_left_rgb=da2_l,
                da2_right_rgb=da2_r,
                moge2_left_rgb=moge_l,
                moge2_right_rgb=moge_r,
                out_path=cmp_path,
                focus_crops=_focus_crops_for_photo(stem, width, height),
                da2_meta={
                    "runtime_s": tm_d["total_photo"],
                    "scale": da2_tel["scale_telemetry"]["scale_factor"],
                },
                moge2_meta={
                    "runtime_s": tm_m["total_photo"],
                    "scale": moge_tel["scale_telemetry"]["scale_factor"],
                },
            )
            cmp_sheets.append(cmp_path)

            del src_rgb, moge_pred, da2_pred, moge_d_hr, moge_l, moge_r, da2_d_hr, da2_l, da2_r
            if device.type == "cuda":
                torch.cuda.empty_cache()

    render_gallery_overview(da2_sheets, out_da2 / "diagnostics" / "m3_da2_gallery_overview.png")
    render_gallery_overview(moge_sheets, out_moge2 / "diagnostics" / "m3_moge2_gallery_overview.png")
    render_gallery_overview(cmp_sheets, out_cmp / "bakeoff_gallery_overview.png")

    (out_da2 / "diagnostics" / "m3_da2_report.json").write_text(json.dumps(da2_rows, indent=2))
    (out_moge2 / "diagnostics" / "m3_moge2_report.json").write_text(json.dumps(moge_rows, indent=2))
    (out_cmp / "bakeoff_summary.json").write_text(
        json.dumps({"da2": da2_rows, "moge2": moge_rows}, indent=2)
    )
    click.echo(f"Done! Quest 3 outputs ready in:\n  {out_da2}\n  {out_moge2}\n  {out_cmp}")


@main.command("convert-video")
@click.option(
    "--input-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("input/videos"),
    show_default=True,
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path("output/videos_3d"),
    show_default=True,
)
@click.option(
    "--preset",
    type=click.Choice(["quest3", "pcvr"]),
    default="quest3",
    show_default=True,
    help="quest3 = 5760x5760 max (smooth Skybox 50/60fps); pcvr = 7680x7680 max (native 8K/6K).",
)
@click.option("--width", type=int, default=None, help="Optional per-eye ERP width override (overrides --preset).")
@click.option("--height", type=int, default=None, help="Optional per-eye ERP height (defaults to width // 2).")
@click.option("--allow-upscale", is_flag=True, default=False, help="Upscale 6K videos past native resolution.")
@click.option(
    "--codec",
    type=click.Choice(["av1", "hevc"]),
    default="av1",
    show_default=True,
    help="10-bit NVENC output codec (av1 = smaller & Quest 3 native; hevc = Main 10 hvc1).",
)
@click.option(
    "--encoder",
    type=click.Choice(["vitl", "vits"]),
    default="vitl",
    show_default=True,
    help="Metric Video Depth Anything size (vitl = sharpest; vits = ~5x faster for long batches).",
)
@click.option(
    "--depth-stride",
    type=click.IntRange(1, 4),
    default=1,
    show_default=True,
    help="Run video depth every N frames (1 = full rate; 2 = 2x faster on 50/60fps via midpoint blend).",
)
@click.option("--start", "start_s", type=float, default=None, help="Optional trim start time in seconds.")
@click.option("--duration", "duration_s", type=float, default=None, help="Optional trim duration in seconds.")
@click.option(
    "--knee-deg",
    type=float,
    default=1.35,
    show_default=True,
    help="Soft-knee linear threshold in deg/eye (hard Quest 3 cap remains 1.90 deg).",
)
@click.option(
    "--render-mode",
    type=click.Choice(["smooth", "ldi"]),
    default="smooth",
    show_default=True,
    help="smooth = shimmer-free continuous FG-preserving mesh warp (default); ldi = 2-layer LDI + temporal plate.",
)
@click.option(
    "--segment-seconds",
    type=float,
    default=60.0,
    show_default=True,
    help="Checkpoint long clips into resumable N-second segments (0 = single fragmented file).",
)
@click.option(
    "--telemetry/--no-telemetry",
    default=True,
    show_default=True,
    help="Write per-chunk JSON telemetry next to each output MP4 (used by audit-video).",
)
@click.option("--recursive/--no-recursive", default=True, show_default=True, help="Mirror nested input subfolders.")
@click.option("--resume/--overwrite", default=True, show_default=True, help="Skip clips already converted in output.")
@click.option("--clip", type=str, default="", help="Optional substring filter to convert specific clip(s).")
@click.option("--limit", type=int, default=0)
def convert_video(
    input_dir: Path,
    output_dir: Path,
    preset: str,
    width: int | None,
    height: int | None,
    allow_upscale: bool,
    codec: str,
    encoder: str,
    depth_stride: int,
    start_s: float | None,
    duration_s: float | None,
    knee_deg: float,
    render_mode: str,
    segment_seconds: float,
    telemetry: bool,
    recursive: bool,
    resume: bool,
    clip: str,
    limit: int,
) -> None:
    """Convert Insta360 2:1 360° MP4 videos into 10-bit Over-Under 3D MP4s (*_TB_360.mp4)."""
    from vr360.video.config import VIDEO_PRESETS, VideoConfig
    from vr360.video.depth import SphericalVideoDepthEstimator
    from vr360.video.io import discover_erp_videos, resolve_video_dimensions
    from vr360.video.pipeline import convert_single_video

    p_w, p_h = VIDEO_PRESETS[preset]
    eff_w = p_w if width is None else width
    eff_h = (eff_w // 2 if height is None else height) if width is not None else (p_h if height is None else height)
    if eff_w < 512 or eff_w != 2 * eff_h:
        raise click.ClickException(f"Target per-eye video dimensions must be 2:1 with width >= 512, got {eff_w}x{eff_h}")

    discovered, skipped_files = discover_erp_videos(input_dir, recursive=recursive)
    for sp, reason in skipped_files:
        click.echo(f"  [skip] {sp.relative_to(input_dir)}: {reason}")

    if clip:
        discovered = [info for info in discovered if clip in str(info.path.relative_to(input_dir))]
    if limit > 0:
        discovered = discovered[:limit]
    if not discovered:
        raise click.ClickException(f"No matching 2:1 equirectangular videos found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    vcfg = VideoConfig(
        work_width=eff_w,
        work_height=eff_h,
        allow_upscale=allow_upscale,
        codec=codec,
        encoder=encoder,
        depth_stride=depth_stride,
        comfort_knee_deg=knee_deg,
        render_mode=render_mode,
        segment_seconds=segment_seconds,
        write_telemetry=telemetry,
        start_s=start_s,
        duration_s=duration_s,
    )

    todo = []
    skipped_existing = 0
    for info in discovered:
        rel_parent = info.path.relative_to(input_dir).parent
        out_mp4 = output_dir / rel_parent / f"{info.path.stem}{vcfg.output_suffix}"
        if resume and out_mp4.exists() and out_mp4.stat().st_size > 0:
            skipped_existing += 1
            continue
        todo.append((info, out_mp4))

    if skipped_existing > 0:
        click.echo(f"Skipping {skipped_existing} already-converted video(s) (--resume). Use --overwrite to re-render.")
    if not todo:
        click.echo("All matching 360° videos are already converted!")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    click.echo(
        f"Loading Metric-Video-Depth-Anything ({encoder.upper()}) on {device} "
        f"[preset={preset}, max={eff_w}x{eff_h * 2}, codec={codec.upper()} 10-bit, knee={knee_deg:.2f}°]..."
    )
    depth_est = SphericalVideoDepthEstimator(config=vcfg, device=device)
    depth_est.load()

    for idx, (info, out_mp4) in enumerate(todo, start=1):
        tw, th = resolve_video_dimensions(
            info.width, info.height, max_width=eff_w, max_height=eff_h, allow_upscale=allow_upscale
        )
        click.echo(
            f"[{idx}/{len(todo)}] {info.path.relative_to(input_dir)} "
            f"({info.width}x{info.height} @ {info.fps:.2f}fps -> {tw}x{th * 2} {codec.upper()} 10-bit)"
        )
        stats = convert_single_video(
            info,
            out_mp4,
            config=vcfg,
            depth_estimator=depth_est,
            comfort_cfg=None,
            device=device,
            echo=click.echo,
        )
        click.echo(
            f"  done: {out_mp4.relative_to(output_dir)} ({stats['output_mb']:.1f} MB, "
            f"{stats['frames_written']} frames in {stats['total_s']:.1f}s -> {stats['effective_fps']:.2f} fps | "
            f"depth={stats['depth_s']:.1f}s render+enc={stats['render_encode_s']:.1f}s)"
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


@main.command("audit-video")
@click.option("--source", "src_mp4", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--output", "out_mp4", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option(
    "--audit-dir",
    type=click.Path(path_type=Path),
    default=Path("output/video_audit"),
    show_default=True,
)
@click.option("--src-start", "src_start_s", type=float, default=0.0, show_default=True, help="Trim offset used on source.")
@click.option("--audit-time", "audit_t_s", type=float, default=None, help="Timestamp inside output clip to audit.")
@click.option("--frames", "n_frames", type=int, default=8, show_default=True, help="Consecutive frames for flow flicker check.")
@click.option(
    "--crop",
    "extra_crops",
    multiple=True,
    help="Optional fixed torture crop(s) in `name:cx_frac:cy_frac` format (repeatable).",
)
@click.option("--no-models", is_flag=True, default=False, help="Skip FasterRCNN/RAFT (fast offline geometry-only mode).")
def audit_video_cmd(
    src_mp4: Path,
    out_mp4: Path,
    audit_dir: Path,
    src_start_s: float,
    audit_t_s: float | None,
    n_frames: int,
    extra_crops: tuple[str, ...],
    no_models: bool,
) -> None:
    """Run the independent automated QA gate on an encoded 3D 360° Over-Under video."""
    from vr360.video.audit import audit_encoded_video

    parsed_crops: list[tuple[str, float, float]] = []
    for spec in extra_crops:
        parts = spec.split(":")
        if len(parts) != 3:
            raise click.ClickException(f"Invalid --crop {spec!r}; expected name:cx_frac:cy_frac")
        parsed_crops.append((parts[0], float(parts[1]), float(parts[2])))

    report = audit_encoded_video(
        src_mp4,
        out_mp4,
        audit_dir=audit_dir,
        src_start_s=src_start_s,
        audit_t_s=audit_t_s,
        n_frames=n_frames,
        fixed_crops=parsed_crops or None,
        use_models=(not no_models),
    )
    click.echo(f"=== Video QA Verdict: {report['verdict']} ({out_mp4.name}) ===")
    g = report["geometry"]
    click.echo(
        f"  Geometry: stereo|L-R|={g['global_stereo_lr']:.4f} | pole_cap={g['pole_cap_lr']:.5f} | "
        f"seam={g['wrap_seam_jump']:.4f} | zenith_step={g['zenith_row_step']:.5f} | people={report['people_detected']}"
    )
    for c in report["crops"]:
        pm = c["person_metrics"]
        p_str = (
            f" | person_shift={pm['median_lr_shift_px']:.1f}px relief_iqr={pm['interior_relief_iqr_px']:.1f}px "
            f"h={pm['implied_height_m']:.2f}m"
            if pm
            else ""
        )
        click.echo(
            f"  [{c['name']}] flow({c['flow_method']}) excess={c['excess_flow_flicker_mean']:.5f} "
            f"p99={c['excess_flow_flicker_p99']:.5f} | sil_rim={c['sil_rim_shimmer_ratio']:.2f}x | "
            f"shift_p10/50/90={c['lr_shift_px_p10_p50_p90']} | "
            f"v_disp={c['vertical_disparity_px']:.1f}px | aniso={c['fill_anisotropy']['anisotropy_ratio']:.2f}{p_str}"
        )
    if report["telemetry"]:
        t = report["telemetry"]
        click.echo(
            f"  Telemetry: chunks={t['num_chunks']} | med={t['median_chunk_s']:.1f}s max={t['max_chunk_s']:.1f}s "
            f"({t['chunk_outlier_ratio']:.2f}x) | peak_vram={t['peak_vram_gb']:.2f}GB | ceil={t['comfort_ceiling_min_max_deg']}"
        )
    for f in report["findings"]:
        click.echo(f"  [{f['level']}] {f['code']}: {f['message']}")
    if report["verdict"] == "FAIL":
        raise click.ClickException("Video QA gate FAILED. Inspect findings and audit sheets above.")


if __name__ == "__main__":
    main()
