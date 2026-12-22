"""Tests for Milestone 3: source-space 2-layer LDI, foreground-sanitized LaMa, grain match, and binocular consistency."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from vr360.config import ComfortConfig, LDIConfig
from vr360.geometry.spherical import erp_angles
from vr360.ldi.builder import build_source_ldi
from vr360.ldi.cache import load_ldi_cache, save_ldi_cache
from vr360.ldi.inpaint import inpaint_ldi_background
from vr360.ldi.lama import BigLaMaInpainter
from vr360.stereo.comfort import comfort_angular_shift
from vr360.stereo.renderer import render_ods_ldi


def test_thin_occluder_ldi_binocular_consistency_and_no_fg_bleed() -> None:
    """Verify 2-layer LDI + foreground-sanitized LaMa gives zero cracks, zero FG bleed, and zero binocular rivalry.

    Places two thin bright-red foreground poles (at theta=0° and straddling the +-180° wrap seam)
    in front of a textured teal/green background. Because Layer 1 is built and inpainted ONCE in
    source equirectangular space, both Left and Right eyes must see the EXACT SAME consistent
    inpainted background behind each thin pole — with no bright-red foreground bleeding!
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = 512, 1024
    _, phi = erp_angles(h, w, device=device)

    # Textured teal/green background at d = 10.0 m (horizontal sine + vertical gradient)
    yy = torch.linspace(0.0, 1.0, h, device=device)[:, None].expand(h, w)
    xx = torch.linspace(0.0, 2.0 * math.pi, w, device=device)[None, :].expand(h, w)
    bg_gt = torch.stack(
        (
            0.12 + 0.04 * torch.sin(xx * 16.0),
            0.48 + 0.14 * yy + 0.06 * torch.cos(xx * 24.0),
            0.42 + 0.10 * (1.0 - yy),
        ),
        dim=0,
    ).clamp(0.0, 1.0)

    rgb = bg_gt.clone()
    radial_m = torch.full((h, w), 10.0, device=device, dtype=torch.float32)

    # Place two thin bright-red vertical poles at d = 1.0 m (per-eye shift ~5.2 px at W=1024)
    # Pole width = 8 px (< 2 * 5.2 = 10.4 px -> left & right bands meet completely behind pole!)
    pole_color = torch.tensor([0.96, 0.08, 0.08], device=device)[:, None, None]
    y_band = slice(h // 2 - 110, h // 2 + 110)

    pole_mask = torch.zeros((h, w), device=device, dtype=torch.bool)
    # Pole 1: straight ahead at theta=0° (columns 508..516)
    pole_mask[y_band, w // 2 - 4 : w // 2 + 4] = True
    # Pole 2: straddling the +-180° wrap seam (columns W-4..W-1 and 0..3)
    pole_mask[y_band, :4] = True
    pole_mask[y_band, w - 4 :] = True

    rgb = torch.where(pole_mask.unsqueeze(0), pole_color, rgb)
    radial_m = torch.where(pole_mask, torch.full_like(radial_m, 1.0), radial_m)

    cfg = ComfortConfig(ipd_m=0.064, knee_start_deg=2.0, max_shift_deg=3.0)
    fg_delta = comfort_angular_shift(radial_m, phi, config=cfg, apply_soft_knee=True)

    ldi_cfg = LDIConfig(crop_size=512, crop_overlap=64, crop_batch_size=2, grain_match=True)
    ldi = build_source_ldi(rgb, radial_m, fg_delta, config=ldi_cfg)

    # 1. Verify hole_mask covers BOTH thin poles completely (including wrap-seam pole!)
    assert bool(ldi.hole_mask[pole_mask].all()), "LDI hole mask must cover thin poles completely"
    # Verify extrapolated background depth behind poles equals ~10.0 m (background depth!)
    behind_pole_d = ldi.bg_radial_m[pole_mask]
    assert (behind_pole_d - 10.0).abs().max().item() < 0.05

    # 2. Single-pass foreground-sanitized LaMa + local grain matching
    lama = BigLaMaInpainter(device=device)
    ldi, stats = inpaint_ldi_background(ldi, lama, config=ldi_cfg)
    assert stats["tiles_inpainted"] >= 1

    # Verify zero bright-red foreground bleed into the inpainted Layer 1 behind BOTH poles!
    # True background has R ~= 0.12, G ~= 0.55; foreground pole had R = 0.96, G = 0.08.
    inpainted_r = ldi.bg_rgb[0][pole_mask].mean().item()
    inpainted_g = ldi.bg_rgb[1][pole_mask].mean().item()
    assert inpainted_r < 0.25, f"Bright-red foreground bled into LaMa background fill: mean R={inpainted_r:.3f}"
    assert inpainted_g > 0.40, f"Inpainted background lost green channel behind pole: mean G={inpainted_g:.3f}"

    # 3. Render Left & Right views from the shared 2-layer LDI
    bg_delta = comfort_angular_shift(ldi.bg_radial_m, phi, config=cfg, apply_soft_knee=True)
    rendered = render_ods_ldi(ldi, fg_delta, bg_delta)

    assert torch.isfinite(rendered.left_rgb).all() and torch.isfinite(rendered.right_rgb).all()

    # Check disoccluded pixels revealed behind the center pole in Left eye & Right eye:
    # They must match the shared inpainted Layer 1 (NOT red pole pixels and NOT black cracks!)
    l_gap = rendered.left_disocclusion[y_band, w // 2 - 20 : w // 2 + 20]
    r_gap = rendered.right_disocclusion[y_band, w // 2 - 20 : w // 2 + 20]
    assert int(l_gap.sum().item()) > 200 and int(r_gap.sum().item()) > 200

    l_revealed = rendered.left_rgb[:, y_band, w // 2 - 20 : w // 2 + 20][:, l_gap]
    r_revealed = rendered.right_rgb[:, y_band, w // 2 - 20 : w // 2 + 20][:, r_gap]
    # No black cracks (min intensity > 0.1) and no red foreground streaks (R < 0.25)
    assert l_revealed.mean().item() > 0.25 and r_revealed.mean().item() > 0.25
    assert l_revealed[0].max().item() < 0.35 and r_revealed[0].max().item() < 0.35

    # Binocular consistency check: un-shift Left and Right revealed background by bg_shift_px (~0.5 px)
    # and compare directly against the shared Layer 1 inpainted background `ldi.bg_rgb`!
    # Both eyes sample the EXACT SAME Layer 1 texture -> near-zero discrepancy against Layer 1!
    bg_shift = int(round(bg_delta[h // 2, w // 2].item() * (w / (2.0 * math.pi))))
    l_aligned_bg = torch.roll(ldi.bg_rgb, shifts=bg_shift, dims=2)
    r_aligned_bg = torch.roll(ldi.bg_rgb, shifts=-bg_shift, dims=2)
    l_consist_mae = (rendered.left_rgb[:, rendered.left_disocclusion] - l_aligned_bg[:, rendered.left_disocclusion]).abs().mean().item()
    r_consist_mae = (rendered.right_rgb[:, rendered.right_disocclusion] - r_aligned_bg[:, rendered.right_disocclusion]).abs().mean().item()
    assert l_consist_mae < 0.03, f"Left revealed BG diverges from shared Layer 1: MAE={l_consist_mae:.4f}"
    assert r_consist_mae < 0.03, f"Right revealed BG diverges from shared Layer 1: MAE={r_consist_mae:.4f}"


def test_ldi_cache_save_load_and_fast_rerender(tmp_path: Path) -> None:
    """Verify 2-layer LDI cache round-trip enables fast re-rendering with changed comfort settings."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = 256, 512
    _, phi = erp_angles(h, w, device=device)

    rgb = torch.rand((3, h, w), device=device, dtype=torch.float32) * 0.5 + 0.25
    d = torch.full((h, w), 5.0, device=device, dtype=torch.float32)
    d[90:160, 220:260] = 1.2
    delta = comfort_angular_shift(d, phi, config=ComfortConfig(), apply_soft_knee=True)

    ldi = build_source_ldi(rgb, d, delta)
    save_ldi_cache(tmp_path, "da2", "test_photo", ldi)

    loaded = load_ldi_cache(tmp_path, "da2", "test_photo", device=device)
    assert loaded is not None
    assert loaded.fg_rgb.shape == rgb.shape
    assert torch.equal(loaded.hole_mask, ldi.hole_mask)

    # Re-render with a slightly softer comfort ceiling straight from cache
    alt_cfg = ComfortConfig(max_shift_deg=1.40)
    fg_d = comfort_angular_shift(loaded.fg_radial_m, phi, config=alt_cfg, apply_soft_knee=True)
    bg_d = comfort_angular_shift(loaded.bg_radial_m, phi, config=alt_cfg, apply_soft_knee=True)
    res = render_ods_ldi(loaded, fg_d, bg_d)
    assert res.left_rgb.shape == (3, h, w) and torch.isfinite(res.left_rgb).all()
