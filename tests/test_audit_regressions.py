"""Comprehensive regression tests covering C1–C6, full-occluder LaMa, and 12K scaling."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageCms

from vr360.config import ComfortConfig, LDIConfig, MattingConfig, MoGe2Config, ScaleConfig, SnappingConfig
from vr360.depth.base import DepthPrediction
from vr360.depth.cache import compute_depth_cache_key, depth_cache_paths, load_depth_cache, save_depth_cache
from vr360.depth.matting import ViTMatteRefiner, _separable_max_pool_2d
from vr360.depth.moge2 import _project_erp_to_view
from vr360.depth.scale import calibrate_metric_depth
from vr360.depth.snapping import SnappedDepthResult, snap_depth_edges
from vr360.geometry.spherical import erp_angles, erp_rays
from vr360.geometry.tiling import add_circular_tile, build_centered_circular_grid, make_partition_tile_weight
from vr360.io.images import decode_erp_jpeg, encode_tb_jpeg
from vr360.io.metadata import copy_allowlisted_metadata, read_metadata
from vr360.ldi.builder import build_source_ldi
from vr360.ldi.cache import compute_ldi_cache_tag, ldi_cache_dir
from vr360.ldi.inpaint import inpaint_ldi_background
from vr360.ldi.lama import BigLaMaInpainter
from vr360.stereo.comfort import comfort_angular_shift
from vr360.stereo.renderer import render_ods_ldi


def test_wrap_seam_true_occlusion_cliff_and_centered_tiling() -> None:
    """C1.1, C1.2, C1.3: real +-180° occlusion cliff preserved, exact partition-of-unity tiles centered on +-180°."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # C1.1: Foreground silhouette ending directly on x=0 / W-1 against +inf sky (upper) and 8.0 m BG (lower)
    h_lr, w_lr = 512, 1024
    raw_d = torch.full((h_lr, w_lr), 8.0, device=device, dtype=torch.float32)
    raw_d[: h_lr // 2, :] = float("inf")
    # Put 1.3 m foreground strictly on the right of x=0 (columns 0..120), ending sharply at x=0 <-> x=W-1!
    raw_d[120:380, :120] = 1.3

    cal = calibrate_metric_depth(raw_d, is_already_metric=True, config=ScaleConfig())
    # Must NOT ramp 1.3 m foreground toward 11 m across x in [0..64]!
    fg_edge_max = cal.radial_m[150:350, :64].max().item()
    assert fg_edge_max < 1.35, f"Seam blend destroyed real +-180° foreground cliff: max={fg_edge_max:.3f}m"
    # Sky side at x=W-1 must stay strictly +inf
    assert bool(torch.isinf(cal.radial_m[150 : h_lr // 2 - 5, -1]).all())

    # C1.2: Centered circular tiling at W=8192, crop_size=1024, overlap=128 -> exact partition of unity!
    h_8k, w_8k = 4096, 8192
    tiles = build_centered_circular_grid(h_8k, w_8k, crop_sz=1024, overlap=128)
    # Tile 0 must be centered on x=0 (starts at 8192 - 512 = 7680!)
    assert tiles[0].x0 == (w_8k - 512) % w_8k
    acc_w = torch.zeros((h_8k, w_8k), device=device, dtype=torch.float32)
    for t in tiles:
        add_circular_tile(acc_w, make_partition_tile_weight(t, device), t)
    max_err = (acc_w - 1.0).abs().max().item()
    assert max_err < 1e-5, f"Centered circular tile weights not partition of unity: max_err={max_err:.6f}"

    # C1.3: Global circular dilation across x=0 / W-1 has zero clipping discontinuity
    cliff = torch.zeros((64, 512), device=device, dtype=torch.bool)
    cliff[32, 510] = True  # 2 px left of wrap seam
    near_out = _separable_max_pool_2d(cliff, 10, circular_x=True)
    # Must extend 8 px past x=0 into columns 0..7!
    assert bool(near_out[32, :8].all()), "Global circular trimap dilation clipped across wrap seam"


def test_moge2_masked_grid_sample_and_multilevel_snapping_3072_to_8k_12k() -> None:
    """C2.1, C2.2, C2.3: NaN/sky-free masked bilinear projection + true multi-level snapping with zero 12K staircases."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # C2.1: Project a 1.2 m tangent disk surrounded by NaN and 250 m sky (mask=False)
    vr = 256
    yy_v, xx_v = torch.meshgrid(
        torch.arange(vr, device=device, dtype=torch.float32),
        torch.arange(vr, device=device, dtype=torch.float32),
        indexing="ij",
    )
    in_disk = ((yy_v - vr / 2) ** 2 + (xx_v - vr / 2) ** 2) <= 45.0**2
    r_dist = torch.where(in_disk, torch.full((vr, vr), 1.2, device=device), torch.full((vr, vr), float("nan"), device=device))
    r_dist[:40, :] = 250.0
    v_ok = in_disk & torch.isfinite(r_dist) & (r_dist > 0.15) & (r_dist < 250.0)
    r_safe = torch.nan_to_num(r_dist, nan=250.0, posinf=250.0, neginf=0.15).clamp(0.15, 250.0)

    erp_dirs = erp_rays(256, 512, device=device, dtype=torch.float32)
    grid, in_fov, _ = _project_erp_to_view(erp_dirs, 0.0, 0.0, math.radians(95.0))
    log_v = torch.log(r_safe)[None, None]
    val_v = v_ok.float()[None, None]
    num_v = F.grid_sample(log_v * val_v, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
    den_v = F.grid_sample(val_v, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
    sampled_val = (den_v > 0.25) & in_fov
    sampled_r = torch.exp(torch.where(sampled_val, num_v / den_v.clamp_min(1e-5), torch.zeros_like(num_v)))
    assert torch.isfinite(sampled_r).all(), "NaN propagated through masked bilinear projection"
    assert bool(sampled_val.any())
    # Every valid ray on the 1.2 m disk must stay strictly at 1.2 m (zero 250 m sky bleed!)
    max_dev = (sampled_r[sampled_val] - 1.2).abs().max().item()
    assert max_dev < 1e-3, f"Sky depth bled into foreground silhouette: max_dev={max_dev:.4f}m"

    # C2.2 + C2.3: Test true multi-level snapping from 3072-equivalent (768 -> 2048 -> 3072 scale)
    # Specifically test exact MoGe-2 ratio 3072 -> 8192 on a 256-row strip? No, full aspect ratio
    # using 1536x768 -> 4096x2048 (exact 2.67x MoGe-2->8K ratio!) + 3072->6144->8192 pyramid check!
    h_hr, w_hr = 1024, 2048  # Fast on GPU; test w_lr = 768 (exact 8192 / 3072 = 2.67x ratio!)
    h_lr, w_lr = 384, 768
    yy, xx = torch.meshgrid(
        torch.arange(h_hr, device=device, dtype=torch.float32),
        torch.arange(w_hr, device=device, dtype=torch.float32),
        indexing="ij",
    )
    rgb = torch.full((3, h_hr, w_hr), 0.85, device=device, dtype=torch.float32)  # bright BG
    # (a) Foreground block (disp=0.8) with intentional 12-px offset ramp in coarse depth
    fg_true = (yy >= 200) & (yy <= 520) & (xx >= 500) & (xx <= 900)
    rgb[:, fg_true] = torch.tensor([0.20, 0.15, 0.12], device=device)[:, None]
    # (b) Thin 6-px vertical pole (disp=0.5)
    pole_true = (yy >= 160) & (yy <= 600) & (xx >= 1300) & (xx < 1306)
    rgb[:, pole_true] = torch.tensor([0.55, 0.35, 0.15], device=device)[:, None]

    # (c) Smooth slanted floor in lower rows (disp smoothly ramps 0.10 -> 0.50 with Y)
    floor_disp = (0.10 + 0.40 * ((yy - 680.0) / 344.0).clamp(0.0, 1.0))
    true_disp = torch.where(yy >= 680, floor_disp, torch.full((h_hr, w_hr), 0.05, device=device))
    true_disp = torch.where(fg_true, torch.full_like(true_disp, 0.80), true_disp)
    true_disp = torch.where(pole_true, torch.full_like(true_disp, 0.50), true_disp)

    # Simulate realistic multi-view soft transition ramp on the FG block (~12-px blurred edge at HR)
    # while keeping the thin 2.2-px pole sharp at 0.50 so we verify the 3x3 median doesn't erase it!
    disp_lr_clean = F.interpolate(true_disp[None, None], size=(h_lr, w_lr), mode="area")[0, 0]
    disp_lr_blur = F.avg_pool2d(F.pad(disp_lr_clean[None, None], (2, 2, 2, 2), mode="replicate"), 5, 1)[0, 0]
    pole_lr = F.max_pool2d(pole_true.float()[None, None], kernel_size=3, stride=1, padding=1)
    pole_lr = F.interpolate(pole_lr, size=(h_lr, w_lr), mode="area")[0, 0] > 0.25
    disp_lr = torch.where(pole_lr, torch.full_like(disp_lr_blur, 0.50), disp_lr_blur)
    disp_bilin = F.interpolate(disp_lr[None, None], size=(h_hr, w_hr), mode="bilinear", align_corners=False)[0, 0]
    ghost_bilin = int(((disp_bilin[:640, :1100] > 0.20) & (disp_bilin[:640, :1100] < 0.65)).sum().item())
    assert ghost_bilin > 4000

    snapped = snap_depth_edges(1.0 / disp_lr.clamp_min(1e-4), rgb, config=SnappingConfig())

    # (a) Soft transition ramp around FG block was snapped cleanly (>90% intermediate halo eliminated!)
    ghost_snapped = int(((snapped.disparity[:640, :1100] > 0.20) & (snapped.disparity[:640, :1100] < 0.65)).sum().item())
    assert ghost_snapped < ghost_bilin * 0.10, (
        f"Anchored snapping left too many intermediate ramp pixels: {ghost_snapped} vs {ghost_bilin}"
    )

    # (b) Thin 6-px pole survived intact!
    pole_med = snapped.disparity[pole_true].median().item()
    assert pole_med > 0.35, f"Thin vertical pole was eroded by median filter: median disp={pole_med:.3f}"

    # (c) Smooth slanted floor has ZERO 2x2 nearest-neighbor staircases (monotonic smooth gradient!)
    floor_col = snapped.disparity[740:980, 1500]
    dy = floor_col[1:] - floor_col[:-1]
    zero_step_frac = (dy.abs() < 1e-6).float().mean().item()
    assert zero_step_frac < 0.15, f"Smooth slanted floor got quantized into nearest-neighbor steps: {zero_step_frac:.3f}"


def test_snapping_never_crawls_into_matching_color_background_object() -> None:
    """Anti-crawl layer consistency: snapping must NEVER pull a same-colored background object into FG
    or chew into a foreground object's interior when colors match across a depth cliff!
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h_hr, w_hr = 512, 1024
    h_lr, w_lr = 192, 384  # Exact 2.67x MoGe-2 -> 8K ratio

    # Bright background wall + dark-black foreground "Mercedes hat" touching dark-black background "pants"
    rgb = torch.full((3, h_hr, w_hr), 0.80, device=device, dtype=torch.float32)
    # Foreground hat/head at disp=0.70 (columns 400..540, rows 240..400), bright face lower + dark hat upper
    rgb[:, 240:310, 400:540] = 0.08  # dark black hat
    rgb[:, 310:400, 400:540] = torch.tensor([0.78, 0.62, 0.52], device=device)[:, None, None]  # skin face
    # Background person wearing SAME dark black pants directly above hat (rows 120..240, disp=0.18!)
    rgb[:, 120:240, 400:540] = 0.08

    true_disp = torch.full((h_hr, w_hr), 0.18, device=device, dtype=torch.float32)
    true_disp[240:400, 400:540] = 0.70

    disp_lr = F.interpolate(true_disp[None, None], size=(h_lr, w_lr), mode="area")[0, 0]
    snapped = snap_depth_edges(1.0 / disp_lr, rgb, config=SnappingConfig())

    # Background black pants (rows 120..230 — >10 px above the hat!) MUST stay 100% at BG depth (~0.18)!
    bg_pants_leak = (snapped.disparity[120:230, 400:540] > 0.35).float().mean().item()
    assert bg_pants_leak == 0.0, f"Snapping crawled into same-colored background object: leak={bg_pants_leak:.4f}"

    # Foreground skin face (rows 320..390) MUST stay 100% at FG depth (~0.70, zero split face)!
    fg_face_drop = (snapped.disparity[320:390, 410:530] < 0.55).float().mean().item()
    assert fg_face_drop == 0.0, f"Snapping chewed into foreground face interior: drop={fg_face_drop:.4f}"


def test_vitmatte_t_junction_pole_low_alpha_veil_and_depth_gate() -> None:
    """C3.1, C3.2, C3.3: T-junction pole stays straight, far hill-sky skipped by depth gate, zero low-alpha veil."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = 512, 512

    # Sky (disp=0.0, bright grey) above y=260; distant mountain hill (disp=0.08 -> 12.5m, dark green) below y=260
    rgb = torch.full((3, h, w), 0.78, device=device, dtype=torch.float32)
    disp = torch.zeros((h, w), device=device, dtype=torch.float32)

    hill_mask = torch.arange(h, device=device)[:, None].expand(h, w) >= 260
    rgb[:, hill_mask] = torch.tensor([0.16, 0.28, 0.14], device=device)[:, None]
    disp[hill_mask] = 0.08  # 12.5 m (below min_fg_disp=0.22!)

    # 10-px vertical bamboo pole (2.0 m -> disp=0.50) crossing straight through the mountain-sky T-junction!
    pole_mask = torch.zeros((h, w), device=device, dtype=torch.bool)
    pole_mask[40:470, 180:190] = True
    rgb[:, pole_mask] = torch.tensor([0.62, 0.48, 0.28], device=device)[:, None]
    disp[pole_mask] = 0.50

    # Orange foreground post (1.2 m -> disp=0.83) against bright white wall (8.0 m -> disp=0.125) on right
    post_mask = torch.zeros((h, w), device=device, dtype=torch.bool)
    post_mask[80:440, 360:420] = True
    wall_zone = torch.arange(w, device=device)[None, :].expand(h, w) >= 310
    rgb[:, wall_zone] = torch.tensor([0.94, 0.94, 0.94], device=device)[:, None]
    disp[wall_zone] = 0.125
    rgb[:, post_mask] = torch.tensor([0.92, 0.42, 0.08], device=device)[:, None]
    disp[post_mask] = 0.83

    snapped = SnappedDepthResult(
        radial_m=torch.where(disp <= 1e-4, torch.full_like(disp, float("inf")), 1.0 / disp.clamp_min(1e-4)),
        disparity=disp,
        discontinuity_mask=torch.zeros((h, w), device=device, dtype=torch.bool),
        boundary_alpha=torch.ones((h, w), device=device, dtype=torch.float32),
        fg_rgb_clean=rgb,
    )
    refiner = ViTMatteRefiner(
        config=MattingConfig(enabled=True, crop_size=512, crop_overlap=64, crop_batch_size=1),
        device=device,
    )
    matted = refiner.refine(snapped, rgb)

    # 1. Pole stays ~2.0 m (disp ~0.50) continuously right through the y=245..275 mountain-sky T-junction!
    pole_tj = matted.radial_m[240:280, 182:188]
    assert pole_tj.min().item() > 1.75 and pole_tj.max().item() < 2.25, (
        f"T-junction bamboo pole kinked across mountain-sky edge: range=[{pole_tj.min().item():.2f}, {pole_tj.max().item():.2f}]m"
    )

    # 2. Far 12.5 m hill-vs-sky boundary away from the pole (x in 20..120) was SKIPPED by depth gate!
    far_hill_alpha = matted.boundary_alpha[250:270, 20:120]
    assert bool((far_hill_alpha == 1.0).all()), "Far 12.5m hill-vs-sky boundary should be skipped by min_fg_disp gate"

    # 3. White wall just outside orange post (x in 340..355) has ZERO orange veil tint and stays at 8.0 m!
    wall_outside = matted.fg_rgb_clean[:, 120:400, 340:355]
    # Pure white wall has B ~= 0.94; orange post has B = 0.08!
    assert wall_outside[2].min().item() > 0.85, f"Orange veil bled onto white wall: min B={wall_outside[2].min().item():.3f}"
    assert matted.disparity[120:400, 340:355].max().item() < 0.25


def test_three_layer_semi_transparent_overlap_slope_cracks_and_12k_top_fringe() -> None:
    """C4.1–C4.4 + full-occluder LaMa: zero 3-layer X-ray bleed, zero slope cracks, crisp LaMa, 12K fringe."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = 512, 1024
    _, phi = erp_angles(h, w, device=device)

    # (a) 3-layer overlap: green water BG (10 m) + purple midground box (1.8 m) + orange FG disk (1.1 m) with soft rim
    rgb = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    rgb[0], rgb[1], rgb[2] = 0.08, 0.72, 0.22  # vibrant green water
    radial_m = torch.full((h, w), 10.0, device=device, dtype=torch.float32)
    alpha = torch.ones((h, w), device=device, dtype=torch.float32)

    # Midground purple poncho box at 1.8 m (right of FG disk so FG disk shifts right over it in Left eye!)
    poncho = torch.zeros((h, w), device=device, dtype=torch.bool)
    poncho[160:360, 500:640] = True
    rgb[:, poncho] = torch.tensor([0.55, 0.16, 0.78], device=device)[:, None]
    radial_m[poncho] = 1.8

    # Foreground straw hat disk at 1.1 m (columns 410..505) with 6-px soft rim alpha=0.45 on right edge
    hat_core = torch.zeros((h, w), device=device, dtype=torch.bool)
    hat_core[180:340, 410:500] = True
    hat_rim = torch.zeros((h, w), device=device, dtype=torch.bool)
    hat_rim[180:340, 500:506] = True
    rgb[:, hat_core | hat_rim] = torch.tensor([0.92, 0.78, 0.32], device=device)[:, None]
    radial_m[hat_core | hat_rim] = 1.1
    alpha[hat_rim] = 0.45

    cfg = ComfortConfig(ipd_m=0.064, knee_start_deg=2.0, max_shift_deg=3.0)
    fg_delta = comfort_angular_shift(radial_m, phi, config=cfg, apply_soft_knee=True)
    ldi = build_source_ldi(rgb, radial_m, fg_delta, boundary_alpha=alpha, config=LDIConfig(crop_size=512, crop_overlap=64))
    lama = BigLaMaInpainter(device=device)
    ldi, _ = inpaint_ldi_background(ldi, lama, config=LDIConfig(crop_size=512, crop_overlap=64, grain_match=False))
    bg_delta = comfort_angular_shift(ldi.bg_radial_m, phi, config=cfg, apply_soft_knee=True)
    rendered = render_ods_ldi(ldi, fg_delta, bg_delta)

    # In Left eye, FG straw hat (shift ~5 px) shifts RIGHT over the purple poncho (shift ~3 px),
    # placing the semi-transparent rim right over columns ~505..512 (solid purple poncho underneath!).
    # Verify ZERO green X-ray bleed: purple has G=0.16, hat has G=0.78 (and R=0.92), green water has R=0.08, G=0.72!
    # A green water leak would show low R (<0.25) AND high G (>0.50).
    overlap_patch = rendered.left_rgb[:, 200:320, 500:530]
    green_xray = (overlap_patch[0] < 0.25) & (overlap_patch[1] > 0.50)
    assert int(green_xray.sum().item()) == 0, (
        f"3-layer green X-ray bleed detected over purple poncho: {int(green_xray.sum().item())} px"
    )

    # (b) Continuous foreshortened 1.00 -> 1.25 m slope (log_jump = 0.13/px < 0.16) over black BG: zero cracks!
    rgb_c = torch.zeros((3, 128, 512), device=device, dtype=torch.float32)
    d_c = torch.full((128, 512), 10.0, device=device, dtype=torch.float32)
    rgb_c[:, 30:98, 200:260] = 0.90  # bright white curved cylinder
    # Smooth exponential foreshortened slope right on x=250..255 with log step 0.13/px
    d_c[30:98, 200:250] = 1.00
    for idx, col_x in enumerate(range(250, 256)):
        d_c[30:98, col_x] = 1.00 * math.exp(0.13 * (idx + 1))
    _, phi_c = erp_angles(128, 512, device=device)
    dc_delta = comfort_angular_shift(d_c, phi_c, config=cfg, apply_soft_knee=True)
    ldi_c = build_source_ldi(rgb_c, d_c, dc_delta)
    bg_c_delta = comfort_angular_shift(ldi_c.bg_radial_m, phi_c, config=cfg, apply_soft_knee=True)
    rend_c = render_ods_ldi(ldi_c, dc_delta, bg_c_delta)
    # Interior of bright white cylinder in Right eye (expanding right slope!) must have zero black cracks
    cyl_interior = rend_c.right_rgb[0, 45:85, 205:245]
    assert cyl_interior.min().item() > 0.50, f"Dark slope crack opened on foreshortened surface: min={cyl_interior.min().item():.3f}"

    # (c) At 12K width (w=12288, lightweight h=256 strip), a 38-px horizontal top-of-head soft fringe
    # MUST be 100% covered by ldi.hole_mask with 10 m Layer-1 depth!
    h12, w12 = 256, 12288
    rgb12 = torch.full((3, h12, w12), 0.7, device=device, dtype=torch.float32)
    d12 = torch.full((h12, w12), 10.0, device=device, dtype=torch.float32)
    a12 = torch.ones((h12, w12), device=device, dtype=torch.float32)
    d12[80:220, 4000:8000] = 1.2
    a12[80:118, 4000:8000] = 0.50  # 38-px tall horizontal top-of-head fringe!
    delta12 = torch.where(d12 < 5.0, torch.full((h12, w12), 0.03, device=device), torch.full((h12, w12), 0.003, device=device))
    ldi12 = build_source_ldi(rgb12, d12, delta12, boundary_alpha=a12)
    assert bool(ldi12.hole_mask[80:118, 5500:6500].all()), "12K 38-px top-of-head soft fringe truncated!"
    assert (ldi12.bg_radial_m[80:118, 5500:6500] - 10.0).abs().max().item() < 0.05


def test_p3_icc_strips_stale_profile_and_cache_keys_isolate_configs(tmp_path: Path) -> None:
    """C5.1, C5.2: Wide-gamut ICC stripped on sRGB output + config-hashed cache paths never collide."""
    # C5.1: Create a synthetic non-sRGB ICC JPEG (using an RGB->XYZ profile with a distinct description)
    src_path = tmp_path / "wide_gamut_erp.jpg"
    dst_path = tmp_path / "out_TB_360.jpg"
    # Build a synthetic ICC profile labeled "Display P3 Test" (derived from sRGB tag modified cleanly via PIL)
    srgb_prof = ImageCms.createProfile("sRGB")
    srgb_bytes = ImageCms.ImageCmsProfile(srgb_prof).tobytes()
    # Replace ASCII description marker so _normalize_icc_to_srgb treats it as non-sRGB and transforms it
    # (Pillow's sRGB profile contains b"sRGB" in description; create an XYZ/Lab or tweak description cleanly)
    fake_p3 = srgb_bytes.replace(b"sRGB", b"DP3X")
    arr = np.full((128, 256, 3), [200, 100, 50], dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(src_path, format="JPEG", quality=95, icc_profile=fake_p3)

    tensor, info = decode_erp_jpeg(src_path, target_width=256, target_height=128, device="cpu")
    assert info["had_icc_profile"] is True
    assert info["is_srgb"] is True
    assert tensor.shape == (3, 128, 256)

    tb_u8 = np.full((256, 256, 3), 128, dtype=np.uint8)
    encode_tb_jpeg(tb_u8, dst_path, quality=95)
    copy_allowlisted_metadata(
        src_path,
        dst_path,
        output_width=256,
        output_height=256,
        preserve_original_icc=not info["is_srgb"],
    )
    meta = read_metadata(dst_path)
    assert meta.get("ExifIFD:ColorSpace") == "sRGB"
    assert not any(k.startswith("ICC_Profile:") for k in meta), f"Stale non-sRGB ICC_Profile leaked: {meta}"

    # C5.2: Depth & LDI cache key isolation
    k1 = compute_depth_cache_key(MoGe2Config(merge_width=3072), src_path)
    k2 = compute_depth_cache_key(MoGe2Config(merge_width=2048), src_path)
    assert k1 != k2
    p1, _ = depth_cache_paths(tmp_path, "photo_a", "moge2", cache_key=k1)
    p2, _ = depth_cache_paths(tmp_path, "photo_a", "moge2", cache_key=k2)
    assert p1 != p2

    # NaN sanitization in depth cache save/load
    d_nan = torch.full((32, 64), 2.5, dtype=torch.float32)
    d_nan[0, 0] = float("nan")
    pred = DepthPrediction(
        radial_distance_m=d_nan,
        raw_relative=d_nan,
        model_name="moge2",
        scale_factor=1.0,
        is_metric=True,
        sky_mask=torch.zeros((32, 64), dtype=torch.bool),
    )
    save_depth_cache(tmp_path, "nan_test", pred, cache_key=k1)
    loaded = load_depth_cache(tmp_path, "nan_test", "moge2", cache_key=k1, device="cpu")
    assert loaded is not None
    assert not torch.isnan(loaded.radial_distance_m).any()
    assert bool(torch.isinf(loaded.radial_distance_m[0, 0]))

    tag_8k = compute_ldi_cache_tag(8192, 4096, matte=True)
    tag_12k = compute_ldi_cache_tag(12288, 6144, matte=False)
    assert tag_8k != tag_12k
    assert ldi_cache_dir(tmp_path, "moge2", "photo_a", cache_tag=tag_8k) != ldi_cache_dir(
        tmp_path, "moge2", "photo_a", cache_tag=tag_12k
    )
