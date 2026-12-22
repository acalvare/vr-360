"""CLI diagnostic contact sheets & DA² vs. MoGe-2 side-by-side bake-off sheets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.cm as cm


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _tensor_to_u8_hwc(t: torch.Tensor, out_h: int, out_w: int) -> np.ndarray:
    """Resize [3, H, W] float32 [0,1] tensor to [out_h, out_w, 3] uint8."""
    if t.shape[1] != out_h or t.shape[2] != out_w:
        t = F.interpolate(
            t.unsqueeze(0),
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
    return (
        t.clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )


def _colorize_inverse_depth(depth_m: torch.Tensor, out_h: int, out_w: int) -> np.ndarray:
    """Colorize radial distance [H, W] as inverse depth (near=warm/bright, sky/inf=dark purple)."""
    d = depth_m.to(torch.float32)
    inv_d = torch.where(torch.isinf(d), torch.zeros_like(d), 1.0 / d.clamp(0.25, 60.0))
    if inv_d.shape[0] != out_h or inv_d.shape[1] != out_w:
        inv_d = F.interpolate(
            inv_d.unsqueeze(0).unsqueeze(0),
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
    arr = inv_d.cpu().numpy()
    hi = float(np.percentile(arr, 98.5))
    norm = np.clip(arr / max(hi, 1e-4), 0.0, 1.0)
    rgba = cm.turbo(norm)
    return (rgba[..., :3] * 255.0).round().astype(np.uint8)


def make_anaglyph(left_rgb: torch.Tensor, right_rgb: torch.Tensor) -> torch.Tensor:
    """Create a red-cyan anaglyph [3, H, W] from Left (red) and Right (green/blue) views."""
    return torch.stack((left_rgb[0], right_rgb[1], right_rgb[2]), dim=0).clamp(0.0, 1.0)


def _disocclusion_overlay(
    src_u8: np.ndarray,
    left_disocc: torch.Tensor,
    right_disocc: torch.Tensor,
    shift_px: torch.Tensor,
    out_h: int,
    out_w: int,
) -> np.ndarray:
    """Visualize per-eye shift heat + left/right disocclusion holes."""
    s = shift_px.to(torch.float32)
    if s.shape[0] != out_h or s.shape[1] != out_w:
        s = F.interpolate(
            s.unsqueeze(0).unsqueeze(0),
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
    l_mask = F.interpolate(
        left_disocc.float().unsqueeze(0).unsqueeze(0),
        size=(out_h, out_w),
        mode="area",
    ).squeeze(0).squeeze(0).cpu().numpy()
    r_mask = F.interpolate(
        right_disocc.float().unsqueeze(0).unsqueeze(0),
        size=(out_h, out_w),
        mode="area",
    ).squeeze(0).squeeze(0).cpu().numpy()

    base = src_u8.astype(np.float32) * 0.45
    shift_norm = np.clip(s.cpu().numpy() / 48.0, 0.0, 1.0)
    heat = cm.inferno(shift_norm)[..., :3] * 255.0
    vis = base * 0.5 + heat * 0.5
    l_hit = l_mask > 0.05
    r_hit = r_mask > 0.05
    vis[l_hit] = np.array([40.0, 255.0, 80.0])
    vis[r_hit] = np.array([40.0, 220.0, 255.0])
    vis[l_hit & r_hit] = np.array([255.0, 60.0, 255.0])
    return np.clip(vis, 0, 255).astype(np.uint8)


def _crop_circular(rgb: torch.Tensor, center_x: int, center_y: int, crop_h: int, crop_w: int) -> np.ndarray:
    """Extract a 1:1 full-res crop centered at (center_x, center_y) with circular wrap in X."""
    _, h, w = rgb.shape
    y0 = max(0, min(h - crop_h, center_y - crop_h // 2))
    y1 = min(h, y0 + crop_h)
    x0 = (center_x - crop_w // 2) % w
    if x0 + crop_w <= w:
        patch = rgb[:, y0:y1, x0 : x0 + crop_w]
    else:
        first = w - x0
        rem = crop_w - first
        patch = torch.cat((rgb[:, y0:y1, x0:w], rgb[:, y0:y1, 0:rem]), dim=2)
    return (
        patch.clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )


def _crop_wrap_seam(rgb: torch.Tensor, crop_h: int = 320, crop_w: int = 640) -> np.ndarray:
    _, h, _ = rgb.shape
    return _crop_circular(rgb, center_x=0, center_y=h // 2, crop_h=crop_h, crop_w=crop_w)


def _crop_center_horizon(rgb: torch.Tensor, crop_h: int = 320, crop_w: int = 640) -> np.ndarray:
    _, h, w = rgb.shape
    return _crop_circular(rgb, center_x=w // 2, center_y=h // 2, crop_h=crop_h, crop_w=crop_w)


def render_contact_sheet(
    *,
    title: str,
    src_rgb: torch.Tensor,
    depth_m: torch.Tensor,
    left_rgb: torch.Tensor,
    right_rgb: torch.Tensor,
    left_disocc: torch.Tensor,
    right_disocc: torch.Tensor,
    shift_px: torch.Tensor,
    out_path: str | Path,
    stats: dict[str, Any] | None = None,
    stage_label: str = "M0 Baseline",
    ldi_bg_rgb: torch.Tensor | None = None,
    ldi_hole_mask: torch.Tensor | None = None,
    panel_w: int = 1024,
    panel_h: int = 512,
) -> Path:
    """Save a 2x2 + 1:1 full-res crop diagnostic contact sheet PNG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    src_u8 = _tensor_to_u8_hwc(src_rgb, panel_h, panel_w)
    depth_u8 = _colorize_inverse_depth(depth_m, panel_h, panel_w)
    anaglyph_full = make_anaglyph(left_rgb, right_rgb)
    anaglyph_u8 = _tensor_to_u8_hwc(anaglyph_full, panel_h, panel_w)
    if ldi_bg_rgb is not None and ldi_hole_mask is not None:
        bg_u8 = _tensor_to_u8_hwc(ldi_bg_rgb, panel_h, panel_w)
        hm = F.interpolate(
            ldi_hole_mask.float().unsqueeze(0).unsqueeze(0),
            size=(panel_h, panel_w),
            mode="area",
        ).squeeze(0).squeeze(0).cpu().numpy()
        # Subtle green outline tint where LDI LaMa filled Layer 1
        vis4 = bg_u8.astype(np.float32)
        in_h = hm > 0.08
        vis4[in_h] = vis4[in_h] * 0.72 + np.array([30.0, 255.0, 120.0]) * 0.28
        panel4_u8 = np.clip(vis4, 0, 255).astype(np.uint8)
        panel4_title = "4. Layer-1 LaMa Inpainted BG (Green Tint = Filled Occluded Bands)"
    else:
        panel4_u8 = _disocclusion_overlay(src_u8, left_disocc, right_disocc, shift_px, panel_h, panel_w)
        panel4_title = "4. Shift Heat + Disocclusion Holes (G=L, C=R)"

    crop_h, crop_w = 280, 680
    center_ana_crop = _crop_center_horizon(anaglyph_full, crop_h, crop_w)
    seam_ana_crop = _crop_wrap_seam(anaglyph_full, crop_h, crop_w)
    seam_left_crop = _crop_wrap_seam(left_rgb, crop_h, crop_w)

    pad = 16
    header_h = 66
    label_h = 26
    canvas_w = pad * 3 + panel_w * 2
    canvas_h = header_h + (label_h + panel_h + pad) * 2 + (label_h + crop_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(24)
    font_sub = _load_font(16)
    font_label = _load_font(17)

    d_fin = depth_m[torch.isfinite(depth_m)].detach().float().cpu().numpy()
    if d_fin.size > 0:
        p02, p50, p98 = np.percentile(d_fin, [2, 50, 98])
    else:
        p02, p50, p98 = 0.0, 0.0, 0.0
    sky_pct = 100.0 * float(torch.isinf(depth_m).float().mean().item())
    max_shift = float(shift_px.max().item())
    p99_shift = float(torch.quantile(shift_px.float().flatten()[::16], 0.99).item())
    l_hole_pct = 100.0 * float(left_disocc.float().mean().item())

    draw.text((pad, 10), f"{stage_label} Diagnostic — {title}", fill=(240, 245, 250), font=font_title)
    summary = (
        f"Finite Depth p02/50/98: {p02:.2f}/{p50:.2f}/{p98:.2f} m  |  Sky: {sky_pct:.1f}%  |  "
        f"Shift p99/max: {p99_shift:.1f}/{max_shift:.1f} px/eye @ 8K  |  L0 Disocc: {l_hole_pct:.2f}%"
    )
    if stats and "runtime_s" in stats:
        summary += f"  |  Total: {stats['runtime_s']:.2f}s"
    draw.text((pad, 40), summary, fill=(175, 195, 215), font=font_sub)

    panels = [
        ("1. Source Equirectangular (8K working)", src_u8, pad, header_h),
        ("2. Snapped Metric Inverse Radial Distance (Near=Red, Sky/Inf=Purple)", depth_u8, pad * 2 + panel_w, header_h),
        ("3. Final Stereo Anaglyph (Red=Left, Cyan=Right)", anaglyph_u8, pad, header_h + label_h + panel_h + pad),
        (panel4_title, panel4_u8, pad * 2 + panel_w, header_h + label_h + panel_h + pad),
    ]
    for label, arr, x, y in panels:
        draw.text((x, y), label, fill=(220, 228, 236), font=font_label)
        canvas.paste(Image.fromarray(arr), (x, y + label_h))

    crop_y = header_h + (label_h + panel_h + pad) * 2
    crops = [
        ("5a. 1:1 Center Horizon Anaglyph (theta=0°)", center_ana_crop, pad),
        ("5b. 1:1 Wrap Seam Anaglyph (theta=±180°)", seam_ana_crop, pad * 2 + crop_w),
        ("5c. 1:1 Wrap Seam Left Eye RGB (theta=±180°)", seam_left_crop, pad * 3 + crop_w * 2),
    ]
    for label, arr, x in crops:
        draw.text((x, crop_y), label, fill=(220, 228, 236), font=font_label)
        img_crop = Image.fromarray(arr)
        if "Wrap Seam" in label:
            cd = ImageDraw.Draw(img_crop)
            mid_x = arr.shape[1] // 2
            cd.line([(mid_x, 0), (mid_x, 18)], fill=(255, 255, 0), width=2)
            cd.line([(mid_x, arr.shape[0] - 18), (mid_x, arr.shape[0])], fill=(255, 255, 0), width=2)
        canvas.paste(img_crop, (x, crop_y + label_h))

    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def render_bakeoff_comparison(
    *,
    photo_stem: str,
    da2_depth_m: torch.Tensor,
    moge2_depth_m: torch.Tensor,
    da2_left_rgb: torch.Tensor,
    da2_right_rgb: torch.Tensor,
    moge2_left_rgb: torch.Tensor,
    moge2_right_rgb: torch.Tensor,
    out_path: str | Path,
    focus_crops: list[tuple[str, int, int]] | None = None,
    da2_meta: dict[str, Any] | None = None,
    moge2_meta: dict[str, Any] | None = None,
) -> Path:
    """Create a side-by-side DA² vs. MoGe-2 comparison sheet with 1:1 full-res 8K crops."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w = da2_left_rgb.shape

    panel_w, panel_h = 960, 480
    da2_d_u8 = _colorize_inverse_depth(da2_depth_m, panel_h, panel_w)
    moge_d_u8 = _colorize_inverse_depth(moge2_depth_m, panel_h, panel_w)

    # Downsample to panel size BEFORE constructing overview anaglyphs (prevents 12K VRAM spike!)
    def _small_ana(l_t: torch.Tensor, r_t: torch.Tensor) -> np.ndarray:
        ls = F.interpolate(l_t.detach().float().unsqueeze(0), size=(panel_h, panel_w), mode="area").squeeze(0)
        rs = F.interpolate(r_t.detach().float().unsqueeze(0), size=(panel_h, panel_w), mode="area").squeeze(0)
        return _tensor_to_u8_hwc(make_anaglyph(ls, rs), panel_h, panel_w)

    da2_ana_u8 = _small_ana(da2_left_rgb, da2_right_rgb)
    moge_ana_u8 = _small_ana(moge2_left_rgb, moge2_right_rgb)

    # Default 1:1 focus crops: wrap seam + most-foreground/high-disparity subject area!
    if focus_crops is None:
        focus_crops = [
            ("Wrap Seam ±180° (Left RGB)", 0, h // 2),
            ("Horizon Foreground (Left RGB)", int(w * 0.22), int(h * 0.58)),
        ]

    crop_h, crop_w = 340, 468
    pad = 16
    header_h = 68
    label_h = 26
    canvas_w = pad * 3 + panel_w * 2
    n_crop_rows = len(focus_crops)
    canvas_h = (
        header_h
        + (label_h + panel_h + pad) * 2
        + n_crop_rows * (label_h + crop_h + pad)
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(14, 16, 20))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(24)
    font_sub = _load_font(16)
    font_label = _load_font(17)

    draw.text((pad, 10), f"M2/M3 Bake-Off Comparison: DA² vs. MoGe-2 — {photo_stem}", fill=(245, 248, 252), font=font_title)
    da2_t = f"DA²: {da2_meta.get('runtime_s', '?')}s | scale={da2_meta.get('scale', '?')}" if da2_meta else "DA² (M1+M3)"
    moge_t = f"MoGe-2: {moge2_meta.get('runtime_s', '?')}s | scale={moge2_meta.get('scale', '?')}" if moge2_meta else "MoGe-2 (M1+M3)"
    draw.text((pad, 40), f"LEFT COLUMN = {da2_t}     ||     RIGHT COLUMN = {moge_t}", fill=(170, 200, 230), font=font_sub)

    # Row 1: Depth maps
    y_r1 = header_h
    draw.text((pad, y_r1), "DA² Snapped Metric Inverse Depth", fill=(140, 235, 190), font=font_label)
    canvas.paste(Image.fromarray(da2_d_u8), (pad, y_r1 + label_h))
    draw.text((pad * 2 + panel_w, y_r1), "MoGe-2 Snapped Metric Inverse Depth", fill=(255, 195, 110), font=font_label)
    canvas.paste(Image.fromarray(moge_d_u8), (pad * 2 + panel_w, y_r1 + label_h))

    # Row 2: Stereo Anaglyphs
    y_r2 = y_r1 + label_h + panel_h + pad
    draw.text((pad, y_r2), "DA² M3 Final Stereo Anaglyph (LDI + LaMa)", fill=(140, 235, 190), font=font_label)
    canvas.paste(Image.fromarray(da2_ana_u8), (pad, y_r2 + label_h))
    draw.text((pad * 2 + panel_w, y_r2), "MoGe-2 M3 Final Stereo Anaglyph (LDI + LaMa)", fill=(255, 195, 110), font=font_label)
    canvas.paste(Image.fromarray(moge_ana_u8), (pad * 2 + panel_w, y_r2 + label_h))

    # Row 3+: 1:1 full-res 8K crops (Left RGB + Anaglyph side-by-side per model!)
    y_curr = y_r2 + label_h + panel_h + pad
    for desc, cx, cy in focus_crops:
        da2_l_c = _crop_circular(da2_left_rgb, cx, cy, crop_h, crop_w)
        da2_r_c = _crop_circular(da2_right_rgb, cx, cy, crop_h, crop_w)
        da2_a_c = np.stack((da2_l_c[..., 0], da2_r_c[..., 1], da2_r_c[..., 2]), axis=-1)
        moge_l_c = _crop_circular(moge2_left_rgb, cx, cy, crop_h, crop_w)
        moge_r_c = _crop_circular(moge2_right_rgb, cx, cy, crop_h, crop_w)
        moge_a_c = np.stack((moge_l_c[..., 0], moge_r_c[..., 1], moge_r_c[..., 2]), axis=-1)

        draw.text((pad, y_curr), f"DA² 1:1 — {desc} (Left RGB | Anaglyph)", fill=(140, 235, 190), font=font_label)
        canvas.paste(Image.fromarray(da2_l_c), (pad, y_curr + label_h))
        canvas.paste(Image.fromarray(da2_a_c), (pad + crop_w + 16, y_curr + label_h))

        rx = pad * 2 + panel_w
        draw.text((rx, y_curr), f"MoGe-2 1:1 — {desc} (Left RGB | Anaglyph)", fill=(255, 195, 110), font=font_label)
        canvas.paste(Image.fromarray(moge_l_c), (rx, y_curr + label_h))
        canvas.paste(Image.fromarray(moge_a_c), (rx + crop_w + 16, y_curr + label_h))

        y_curr += label_h + crop_h + pad

    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def render_gallery_overview(
    sheet_paths: list[Path],
    out_path: str | Path,
    *,
    cols: int = 2,
    thumb_w: int = 1040,
) -> Path:
    """Combine per-photo contact sheets into a single gallery overview PNG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thumbs: list[Image.Image] = []
    for p in sheet_paths:
        with Image.open(p) as im:
            ratio = thumb_w / float(im.width)
            thumb_h = round(im.height * ratio)
            thumbs.append(im.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS))
    if not thumbs:
        raise ValueError("No contact sheet images provided")

    rows = (len(thumbs) + cols - 1) // cols
    thumb_h = thumbs[0].height
    pad = 16
    canvas = Image.new(
        "RGB",
        (pad * (cols + 1) + thumb_w * cols, pad * (rows + 1) + thumb_h * rows),
        color=(12, 14, 18),
    )
    for idx, th in enumerate(thumbs):
        r, c = divmod(idx, cols)
        canvas.paste(th, (pad + c * (thumb_w + pad), pad + r * (thumb_h + pad)))
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path
