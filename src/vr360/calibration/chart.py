"""Quest 3 8192x8192 Over-Under Stereoscopic 360° Calibration Panorama Generator (M0).

Implements PLAN.md §M0 Calibration Panorama Specification:
- 8192 x 8192 Over-Under (Top 8192x4096 = LEFT eye, Bottom 8192x4096 = RIGHT eye)
- Saved in baseline (non-progressive) Q95 JPEG across 3 player-detection filename variants:
  `_360_TB.jpg`, `_TB_360.jpg`, `_3dv.jpg`
- Features:
  1. Monocular-exclusive LEFT / RIGHT eye verification badges (zero rivalry, instant wink check)
  2. Exact ODS synthesized stereo depth ladder at 0.5 m, 1.0 m, 2.0 m, 5.0 m, and inf (0 disp)
  3. High-frequency pixel-aligned resolution wedge (1px, 2px, 4px, 8px bars + Siemens star)
  4. Elevation ring markers at +-60°, +-75°, +-85° with smoothstep pole-fade test targets
  5. High-contrast near target (1.5 m) straddling the theta = +-180° wrap seam
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vr360.io.images import encode_tb_jpeg
from vr360.stereo.comfort import pole_merge_weight

CALIBRATION_VARIANTS = ("_360_TB.jpg", "_TB_360.jpg", "_3dv.jpg")


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _theta_deg_to_x(theta_deg: float, width: int) -> float:
    return ((theta_deg + 180.0) % 360.0) / 360.0 * width


def _phi_deg_to_y(phi_deg: float, height: int) -> float:
    return (0.5 - phi_deg / 180.0) * height


def _composite_circular_shifted(
    left_canvas: np.ndarray,
    right_canvas: np.ndarray,
    patch_rgba: np.ndarray,
    center_x: float,
    center_y: float,
    distance_m: float,
    *,
    ipd_m: float = 0.064,
    apply_pole_fade: bool = True,
) -> None:
    """Composite an RGBA patch [ph, pw, 4] into Left (+Delta) and Right (-Delta) canvases.

    Handles exact per-row ODS angular shift and circular horizontal wrap across +-180°.
    """
    h, w, _ = left_canvas.shape
    ph, pw, _ = patch_rgba.shape

    y0 = int(round(center_y - ph / 2.0))
    x0 = int(round(center_x - pw / 2.0))

    rgb = patch_rgba[..., :3].astype(np.float32)
    alpha = patch_rgba[..., 3:4].astype(np.float32) / 255.0

    ys = np.arange(y0, y0 + ph)
    valid_rows = (ys >= 0) & (ys < h)
    if not np.any(valid_rows):
        return

    ys_v = ys[valid_rows]
    rgb_v = rgb[valid_rows]
    alpha_v = alpha[valid_rows]

    # Per-row elevation phi and exact ODS shift in pixels
    phi_rad = (0.5 - (ys_v + 0.5) / float(h)) * math.pi
    if math.isinf(distance_m):
        shift_px = np.zeros_like(phi_rad)
    else:
        import torch

        phi_t = torch.from_numpy(phi_rad.astype(np.float32))
        w_pole = pole_merge_weight(phi_t).numpy() if apply_pole_fade else np.ones_like(phi_rad)
        cos_phi = np.maximum(np.cos(phi_rad), 1e-4)
        rho = distance_m * cos_phi
        r_eff = np.minimum(0.5 * ipd_m * w_pole, 0.8 * rho)
        delta_rad = np.arcsin(np.clip(r_eff / np.maximum(rho, 1e-6), 0.0, 0.8))
        shift_px = delta_rad * (float(w) / (2.0 * math.pi))

    local_x = np.arange(pw, dtype=np.int64)
    for row_i, y in enumerate(ys_v):
        dx = int(round(float(shift_px[row_i])))
        a = alpha_v[row_i]  # [pw, 1]
        c = rgb_v[row_i]  # [pw, 3]
        nz = a[:, 0] > 0.002
        if not np.any(nz):
            continue
        lx = local_x[nz]
        a_nz = a[nz]
        c_nz = c[nz]

        # Left eye: +dx (shifted right)
        xl = (x0 + lx + dx) % w
        left_canvas[y, xl] = np.clip(
            left_canvas[y, xl].astype(np.float32) * (1.0 - a_nz) + c_nz * a_nz,
            0.0,
            255.0,
        ).astype(np.uint8)

        # Right eye: -dx (shifted left)
        xr = (x0 + lx - dx) % w
        right_canvas[y, xr] = np.clip(
            right_canvas[y, xr].astype(np.float32) * (1.0 - a_nz) + c_nz * a_nz,
            0.0,
            255.0,
        ).astype(np.uint8)


def _draw_base_grid(width: int, height: int) -> Image.Image:
    """Create the dark neutral spherical reference grid at optical infinity (0 disparity)."""
    img = Image.new("RGB", (width, height), color=(18, 22, 28))
    draw = ImageDraw.Draw(img)

    # Subtle 15° meridians & parallels
    for lon_deg in range(-180, 180, 15):
        x = int(round(_theta_deg_to_x(lon_deg, width))) % width
        is_cardinal = lon_deg % 90 == 0
        col = (72, 84, 102) if is_cardinal else (34, 40, 50)
        lw = max(2, width // 2048) if is_cardinal else max(1, width // 4096)
        draw.line([(x, 0), (x, height - 1)], fill=col, width=lw)

    for lat_deg in range(-75, 90, 15):
        y = int(round(_phi_deg_to_y(lat_deg, height)))
        is_eq = lat_deg == 0
        col = (95, 112, 136) if is_eq else (34, 40, 50)
        lw = max(3, width // 2048) if is_eq else max(1, width // 4096)
        draw.line([(0, y), (width - 1, y)], fill=col, width=lw)

    # Elevation pole-fade guide rings: +-50°, +-62.5°, +-75° (matches locked-in Quest 3 comfort)
    font_ring = _load_font(max(18, width // 190))
    ring_specs = [
        (50.0, (240, 200, 40), "+50° POLE FADE START"),
        (62.5, (255, 128, 30), "+62.5° POLE FADING (50%)"),
        (75.0, (60, 220, 255), "+75° MONO CAP (0 DISP)"),
        (-50.0, (240, 200, 40), "-50° POLE FADE START"),
        (-62.5, (255, 128, 30), "-62.5° POLE FADING (50%)"),
        (-75.0, (60, 220, 255), "-75° MONO CAP (0 DISP)"),
    ]
    ring_w = max(3, width // 1600)
    for lat_deg, color, label in ring_specs:
        y = int(round(_phi_deg_to_y(lat_deg, height)))
        draw.line([(0, y), (width - 1, y)], fill=color, width=ring_w)
        # Place ring labels at +-45° and +-135° so az=0° stays clear for stereo pole-fade markers
        for az_deg in (45, 135, -45, -135):
            lx = int(round(_theta_deg_to_x(az_deg, width))) % width
            ty = y + (10 if lat_deg > 0 else -int(width // 130))
            draw.text((min(width - 520, max(12, lx + 12)), ty), label, fill=color, font=font_ring)

    # Cardinal azimuth labels along horizon
    font_card = _load_font(max(22, width // 140))
    for az_deg, name in (
        (0, "FRONT 0°"),
        (90, "RIGHT +90°"),
        (-90, "LEFT -90°"),
        (170, "REAR +170° -> SEAM"),
        (-170, "SEAM <- REAR -170°"),
    ):
        cx = int(round(_theta_deg_to_x(az_deg, width))) % width
        cy = int(round(_phi_deg_to_y(-16.0, height)))
        draw.text((max(12, cx - 90), cy), name, fill=(140, 165, 195), font=font_card)

    # Title banner at front-top (phi = +34°, infinity)
    font_title = _load_font(max(30, width // 110))
    font_sub = _load_font(max(20, width // 180))
    cx0 = int(round(_theta_deg_to_x(0.0, width)))
    cy_top = int(round(_phi_deg_to_y(34.0, height)))
    draw.text(
        (cx0 - width // 9, cy_top),
        f"VR360 QUEST 3 CALIBRATION ({width}x{height} x2 TB)",
        fill=(235, 242, 250),
        font=font_title,
    )
    draw.text(
        (cx0 - width // 9, cy_top + width // 85),
        "IPD 64mm | Close one eye at a time to verify eye order | Check 1px wedge for true 8K",
        fill=(165, 185, 210),
        font=font_sub,
    )

    return img


def _add_monocular_eye_badges(left_img: Image.Image, right_img: Image.Image) -> None:
    """Burn non-overlapping monocular-only eye verification badges at 4 azimuths."""
    w, h = left_img.size
    draw_l = ImageDraw.Draw(left_img)
    draw_r = ImageDraw.Draw(right_img)

    font_big = _load_font(max(26, w // 120))
    font_sm = _load_font(max(18, w // 210))

    bw = int(w * 0.086)
    bh = int(h * 0.056)
    gap = int(w * 0.008)
    y_center = int(round(_phi_deg_to_y(21.0, h)))

    for az_deg in (0.0, 90.0, -90.0, 156.0):
        cx = int(round(_theta_deg_to_x(az_deg, w)))
        # Left badge sits to the LEFT of cx (only in TOP/LEFT eye)
        lx0 = max(12, cx - gap - bw)
        lx1 = lx0 + bw
        ly0 = y_center - bh // 2
        ly1 = ly0 + bh
        draw_l.rounded_rectangle(
            [lx0, ly0, lx1, ly1],
            radius=14,
            fill=(14, 78, 62),
            outline=(70, 255, 190),
            width=max(3, w // 1600),
        )
        draw_l.text((lx0 + 22, ly0 + 18), "LEFT EYE ONLY", fill=(220, 255, 240), font=font_big)
        draw_l.text((lx0 + 22, ly0 + bh // 2 + 12), "TOP HALF (Close Right Eye)", fill=(130, 245, 200), font=font_sm)

        # Right badge sits to the RIGHT of cx (only in BOTTOM/RIGHT eye)
        rx0 = min(w - bw - 12, cx + gap)
        rx1 = rx0 + bw
        draw_r.rounded_rectangle(
            [rx0, ly0, rx1, ly1],
            radius=14,
            fill=(96, 32, 18),
            outline=(255, 140, 70),
            width=max(3, w // 1600),
        )
        draw_r.text((rx0 + 22, ly0 + 18), "RIGHT EYE ONLY", fill=(255, 235, 220), font=font_big)
        draw_r.text((rx0 + 22, ly0 + bh // 2 + 12), "BOTTOM HALF (Close Left Eye)", fill=(255, 180, 130), font=font_sm)


def _make_depth_ladder_card(
    distance_m: float,
    card_w: int,
    card_h: int,
    erp_width: int,
    ipd_m: float = 0.064,
) -> np.ndarray:
    """Create a crisp RGBA target card for the synthesized stereo depth ladder."""
    img = Image.new("RGBA", (card_w, card_h), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if math.isinf(distance_m):
        dist_label = "INF"
        sub_label = "0.00° | 0.0px"
        note = "OPTICAL INFINITY"
        accent = (100, 190, 255, 255)
        bg = (18, 34, 52, 242)
    else:
        delta_rad = math.asin(min(0.5 * ipd_m / distance_m, 0.8))
        delta_deg = math.degrees(delta_rad)
        shift_px = delta_rad * (erp_width / (2.0 * math.pi))
        dist_label = f"{distance_m:.1f} m"
        sub_label = f"±{delta_deg:.2f}° | ±{shift_px:.1f}px"
        note = "VAC LIMIT" if distance_m <= 0.55 else "COMFORTABLE"
        if distance_m <= 0.55:
            accent = (255, 95, 85, 255)
            bg = (64, 20, 22, 245)
        elif distance_m <= 1.05:
            accent = (255, 190, 55, 255)
            bg = (58, 42, 16, 245)
        elif distance_m <= 2.1:
            accent = (80, 245, 145, 255)
            bg = (18, 52, 34, 245)
        else:
            accent = (130, 220, 255, 255)
            bg = (20, 42, 58, 245)

    bw = max(3, card_w // 48)
    draw.rounded_rectangle([bw, bw, card_w - bw, card_h - bw], radius=18, fill=bg, outline=accent, width=bw)

    # High-contrast fusion bullseye + crosshair in center
    cx, cy = card_w // 2, int(card_h * 0.56)
    rad = int(min(card_w, card_h) * 0.24)
    for r_scale, col in ((1.0, accent), (0.68, (250, 250, 250, 255)), (0.36, accent)):
        rr = max(4, int(rad * r_scale))
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=max(3, card_w // 55))
    draw.line([(cx - rad - 14, cy), (cx + rad + 14, cy)], fill=(255, 255, 255, 255), width=max(2, card_w // 80))
    draw.line([(cx, cy - rad - 14), (cx, cy + rad + 14)], fill=(255, 255, 255, 255), width=max(2, card_w // 80))

    font_dist = _load_font(max(24, card_w // 5))
    font_sub = _load_font(max(14, card_w // 11))
    font_note = _load_font(max(13, card_w // 12))

    draw.text((card_w // 2, int(card_h * 0.13)), dist_label, fill=(255, 255, 255, 255), font=font_dist, anchor="mm")
    draw.text((card_w // 2, int(card_h * 0.26)), sub_label, fill=accent, font=font_sub, anchor="mm")
    draw.text((card_w // 2, int(card_h * 0.90)), note, fill=(230, 235, 245, 255), font=font_note, anchor="mm")

    return np.asarray(img, dtype=np.uint8)


def _draw_resolution_wedge(canvas: np.ndarray, center_x: int, center_y: int) -> None:
    """Draw pixel-exact 1px/2px/4px/8px resolution bars + Siemens star at optical infinity."""
    h, w, _ = canvas.shape
    box_w = min(960, max(240, w // 12))
    box_h = min(840, max(220, h // 7))
    x0 = max(16, min(w - box_w - 16, center_x - box_w // 2))
    y0 = max(16, min(h - box_h - 16, center_y - box_h // 2))

    res_k = w / 1024.0
    res_tag = f"{res_k:.1f}K" if abs(res_k - round(res_k)) > 0.05 else f"{round(res_k)}K"

    # Background frame
    canvas[y0 : y0 + box_h, x0 : x0 + box_w] = np.array([22, 26, 34], dtype=np.uint8)
    pil = Image.fromarray(canvas[y0 : y0 + box_h, x0 : x0 + box_w])
    draw = ImageDraw.Draw(pil)
    draw.rectangle([0, 0, box_w - 1, box_h - 1], outline=(235, 240, 255), width=3)
    font_hdr = _load_font(max(16, box_w // 24))
    font_lbl = _load_font(max(13, box_w // 34))
    draw.text((14, 10), f"{res_tag} RESOLUTION WEDGE (0 DISP)", fill=(255, 255, 255), font=font_hdr)

    patch = np.asarray(pil, dtype=np.uint8).copy()

    # Four pixel-exact frequency blocks (vertical & horizontal alternating stripes)
    def _k_lbl(div: int) -> str:
        val = res_k / div
        return f"{val:.1f}K" if abs(val - round(val)) > 0.05 else f"{round(val)}K"

    periods = [
        (1, f"1px ({_k_lbl(1)})"),
        (2, f"2px ({_k_lbl(2)})"),
        (4, f"4px ({_k_lbl(4)})"),
        (8, f"8px ({_k_lbl(8)})"),
    ]
    margin = 16
    top_y = max(44, box_h // 11)
    strip_h = int(box_h * 0.34)
    col_w = (box_w - margin * 5) // 4

    pil_lbl = Image.fromarray(patch)
    draw_lbl = ImageDraw.Draw(pil_lbl)
    for idx, (p, lbl) in enumerate(periods):
        bx = margin + idx * (col_w + margin)
        draw_lbl.text((bx, top_y), lbl, fill=(195, 225, 255), font=font_lbl)
    patch = np.asarray(pil_lbl, dtype=np.uint8).copy()

    bar_y0 = top_y + max(22, box_h // 20)
    half_h = strip_h // 2
    for idx, (p, _) in enumerate(periods):
        bx = margin + idx * (col_w + margin)
        # Top half: vertical alternating bars of exact width p pixels
        xs = (np.arange(col_w) // p) & 1
        v_bars = np.where(xs[None, :] == 0, 255, 0).astype(np.uint8)
        patch[bar_y0 : bar_y0 + half_h, bx : bx + col_w] = v_bars[:, :, None]
        # Bottom half: horizontal alternating bars of exact height p pixels
        ys = (np.arange(half_h) // p) & 1
        h_bars = np.where(ys[:, None] == 0, 255, 0).astype(np.uint8)
        patch[bar_y0 + half_h + 4 : bar_y0 + half_h * 2 + 4, bx : bx + col_w] = h_bars[:, :, None]

    # Bottom half of box: high-frequency 72-spoke Siemens star
    star_cy = int(box_h * 0.74)
    star_cx = box_w // 2
    star_r = int(min(box_w * 0.24, box_h * 0.21))
    yy, xx = np.ogrid[0:box_h, 0:box_w]
    dy = yy - star_cy
    dx = xx - star_cx
    r2 = dx * dx + dy * dy
    in_star = (r2 <= star_r * star_r) & (r2 >= 9)
    ang = np.arctan2(dy, dx)
    spokes = (np.sin(ang * 36.0) >= 0.0)
    star_col = np.where(spokes, 255, 0).astype(np.uint8)
    patch[in_star] = star_col[in_star, None]

    canvas[y0 : y0 + box_h, x0 : x0 + box_w] = patch


def _make_wrap_seam_target(patch_w: int, patch_h: int) -> np.ndarray:
    """Create a high-contrast target straddling the theta = +-180° wrap seam at 1.5 m."""
    img = Image.new("RGBA", (patch_w, patch_h), color=(0, 0, 0, 0))
    arr = np.zeros((patch_h, patch_w, 4), dtype=np.uint8)
    # High-contrast yellow/black checkerboard pillar
    cell = max(16, patch_w // 14)
    yy, xx = np.indices((patch_h, patch_w))
    chk = ((xx // cell) + (yy // cell)) & 1
    arr[..., 0] = np.where(chk == 0, 250, 18)
    arr[..., 1] = np.where(chk == 0, 220, 18)
    arr[..., 2] = np.where(chk == 0, 30, 24)
    arr[..., 3] = 245

    img = Image.fromarray(arr, mode="RGBA")
    draw = ImageDraw.Draw(img)
    # Bright cyan seam centerline right at patch_w // 2 (which lands on theta = +-180°)
    mid = patch_w // 2
    draw.line([(mid, 0), (mid, patch_h - 1)], fill=(0, 240, 255, 255), width=max(4, patch_w // 80))
    draw.rectangle([0, 0, patch_w - 1, patch_h - 1], outline=(255, 255, 255, 255), width=6)

    # Center label banner
    bh = patch_h // 4
    by0 = patch_h // 2 - bh // 2
    draw.rectangle([10, by0, patch_w - 10, by0 + bh], fill=(12, 16, 22, 235), outline=(0, 240, 255, 255), width=4)
    font_big = _load_font(max(20, patch_w // 12))
    font_sm = _load_font(max(14, patch_w // 18))
    draw.text((mid, patch_h // 2 - bh // 5), "WRAP SEAM +-180°", fill=(255, 245, 100, 255), font=font_big, anchor="mm")
    draw.text((mid, patch_h // 2 + bh // 5), "d = 1.5 m (No Tear)", fill=(160, 245, 255, 255), font=font_sm, anchor="mm")
    return np.asarray(img, dtype=np.uint8)


def _make_pole_fade_marker(patch_w: int, patch_h: int, label: str) -> np.ndarray:
    """Small stereo chevron/bar target placed at +-60°, +-70°, +-75°, +-85° to inspect pole fade."""
    img = Image.new("RGBA", (patch_w, patch_h), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [2, 2, patch_w - 3, patch_h - 3],
        radius=10,
        fill=(24, 24, 34, 230),
        outline=(255, 110, 220, 255),
        width=4,
    )
    font = _load_font(max(16, patch_h // 2))
    draw.text((patch_w // 2, patch_h // 2), label, fill=(255, 220, 250, 255), font=font, anchor="mm")
    return np.asarray(img, dtype=np.uint8)


def generate_calibration_panoramas(
    output_dir: str | Path,
    *,
    width: int = 8192,
    height: int = 4096,
    ipd_m: float = 0.064,
    quality: int = 95,
    variants: tuple[str, ...] = CALIBRATION_VARIANTS,
    prefix: str = "quest3_calibration",
    lib_path: str | None = None,
) -> dict[str, Path]:
    """Generate the Quest 3 calibration panorama in all requested filename variants.

    Args:
        output_dir: Destination directory (e.g. `output/calibration`).
        width: Per-eye equirectangular width (default 8192 -> 8192x8192 Over-Under).
        height: Per-eye equirectangular height (default 4096 -> 8192x8192 Over-Under).
        ipd_m: Interpupillary distance in meters (default 0.064 m).
        quality: Baseline JPEG quality (default 95).
        variants: Filename suffixes to write (default `_360_TB.jpg`, `_TB_360.jpg`, `_3dv.jpg`).

    Returns:
        Mapping from suffix -> written Path (plus `"preview_png"` diagnostic thumbnail).
    """
    if width != 2 * height:
        raise ValueError(f"Calibration per-eye ERP must be 2:1, got {width}x{height}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Base spherical grid at optical infinity (identical in both eyes)
    base_img = _draw_base_grid(width, height)
    left_img = base_img.copy()
    right_img = base_img.copy()

    # 2. Monocular-exclusive LEFT / RIGHT eye verification badges
    _add_monocular_eye_badges(left_img, right_img)

    left_arr = np.asarray(left_img, dtype=np.uint8).copy()
    right_arr = np.asarray(right_img, dtype=np.uint8).copy()

    # 3. High-frequency resolution wedges at +-52° (at infinity, identical in both eyes)
    for az_deg in (-52.0, 52.0):
        wx = int(round(_theta_deg_to_x(az_deg, width)))
        wy = int(round(_phi_deg_to_y(0.0, height)))
        _draw_resolution_wedge(left_arr, wx, wy)
        _draw_resolution_wedge(right_arr, wx, wy)

    # 4. Synthesized stereo depth ladder at 0.5m, 1.0m, 2.0m, 5.0m, and infinity
    # Spaced 15° apart with 0.024*W card width so even the 0.5m (+-83.5px) shift never collides
    ladder_specs = [
        (-30.0, 0.5),
        (-15.0, 1.0),
        (0.0, 2.0),
        (15.0, 5.0),
        (30.0, float("inf")),
    ]
    card_w = max(140, int(width * 0.024))
    card_h = max(200, int(height * 0.115))
    cy_horizon = _phi_deg_to_y(0.0, height)
    for az_deg, dist_m in ladder_specs:
        card = _make_depth_ladder_card(dist_m, card_w, card_h, erp_width=width, ipd_m=ipd_m)
        cx = _theta_deg_to_x(az_deg, width)
        _composite_circular_shifted(
            left_arr,
            right_arr,
            card,
            center_x=cx,
            center_y=cy_horizon,
            distance_m=dist_m,
            ipd_m=ipd_m,
            apply_pole_fade=True,
        )

    # 5. Pole-fade test targets at +-50°, +-62.5°, +-75°, +-85° (d=1.5 m, smoothstep pole merge)
    mk_w = max(160, int(width * 0.042))
    mk_h = max(56, int(height * 0.022))
    for lat_deg in (50.0, 62.5, 75.0, 85.0, -50.0, -62.5, -75.0, -85.0):
        marker = _make_pole_fade_marker(mk_w, mk_h, f"{lat_deg:+.1f}° (1.5m)")
        _composite_circular_shifted(
            left_arr,
            right_arr,
            marker,
            center_x=_theta_deg_to_x(0.0, width),
            center_y=_phi_deg_to_y(lat_deg, height),
            distance_m=1.5,
            ipd_m=ipd_m,
            apply_pole_fade=True,
        )

    # 6. High-contrast near target crossing the theta = +-180° wrap seam (x=0 / W-1)
    seam_w = max(240, int(width * 0.055))
    seam_h = max(320, int(height * 0.17))
    seam_patch = _make_wrap_seam_target(seam_w, seam_h)
    _composite_circular_shifted(
        left_arr,
        right_arr,
        seam_patch,
        center_x=0.0,  # Exactly straddles x = W-1 and x = 0 (theta = +-180°)
        center_y=cy_horizon,
        distance_m=1.5,
        ipd_m=ipd_m,
        apply_pole_fade=True,
    )

    # Stack Over-Under: TOP = LEFT eye, BOTTOM = RIGHT eye -> [2H, W, 3] (8192 x 8192)
    tb_u8 = np.concatenate((left_arr, right_arr), axis=0)

    written: dict[str, Path] = {}
    for suffix in variants:
        out_path = out_dir / f"{prefix}{suffix}"
        encode_tb_jpeg(tb_u8, out_path, quality=quality, lib_path=lib_path)
        written[suffix] = out_path

    return written
