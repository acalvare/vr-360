"""Single-pass full-occluder depth-relative batched 1K LaMa + panorama grain matching (PLAN.md §3).

Key invariants:
1. Full-resolution per-tile depth-relative occluder masking (`c_occ_local`):
   - Propagates each hole's background disparity outward so midground objects (e.g. a person
     standing behind a closer person in `024`, or a purple poncho behind a foreground hat in
     `221`) stay 100% unmasked as genuine background context instead of being erased!
   - Eliminates the old 4x4 block overshoot into sharp background.
2. Full-occluder LaMa mask (`mask = c_occ_local`):
   - NEVER fills a person's face/body with flat grey push-pull mush and leaves it unmasked!
   - Every unmasked (`mask == 0`) pixel seen by BigLaMa is 100% crisp, untouched source background,
     so LaMa continues real tiles, wood planks, doorway edges, water, and foliage cleanly into the
     occluded band behind every person's head!
3. Centered `±180°` circular tile grid with exact partition-of-unity blending & zero full-frame
   `*_xpad` memory clones.
4. Panorama-space variance-corrected (`1.5523x`) local sensor grain matching applied ONCE after
   tile blending so grain stays seamless across tile overlaps.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from vr360.config import LDIConfig
from vr360.geometry.tiling import (
    TileSpec,
    add_circular_tile,
    build_centered_circular_grid,
    make_partition_tile_weight,
    slice_circular_tile,
)
from vr360.ldi.builder import TwoLayerLDI
from vr360.ldi.lama import BigLaMaInpainter

# Exact variance correction for 0.65 * luma_noise + 0.35 * rgb_noise:
# std = sqrt((0.65/3 + 0.35)^2 + 2*(0.65/3)^2) = sqrt(0.415) = 0.644205 -> 1 / std = 1.55230
_CORR_GRAIN_SCALE = 1.0 / math.sqrt((0.65 / 3.0 + 0.35) ** 2 + 2.0 * (0.65 / 3.0) ** 2)


def _push_pull_fill_background(
    rgb: torch.Tensor,  # [3, H, W]
    valid_bg_mask: torch.Tensor,  # [H, W] bool (True = genuine background pixel)
) -> torch.Tensor:
    """Fast sync-free GPU multiscale push-pull extrapolation from valid background pixels."""
    if not bool(valid_bg_mask.any()) or bool(valid_bg_mask.all()):
        return rgb

    val = valid_bg_mask.to(torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    img = rgb.unsqueeze(0) * val  # [1, 3, H, W]

    # Fixed pyramid depth down to <= 8 px (zero per-level CUDA sync stalls!)
    pyr_img = [img]
    pyr_w = [val]
    curr_i, curr_w = img, val
    while min(curr_i.shape[-2:]) > 8:
        curr_i = F.avg_pool2d(curr_i, kernel_size=2, stride=2, ceil_mode=True)
        curr_w = F.avg_pool2d(curr_w, kernel_size=2, stride=2, ceil_mode=True)
        pyr_img.append(curr_i)
        pyr_w.append(curr_w)

    coarse_w = pyr_w[-1]
    w_tot = coarse_w.sum(dim=(-2, -1), keepdim=True)
    mean_col = torch.where(
        w_tot > 1e-6,
        pyr_img[-1].sum(dim=(-2, -1), keepdim=True) / w_tot.clamp_min(1e-6),
        rgb.mean(dim=(-2, -1), keepdim=True).unsqueeze(0),
    )
    filled = torch.where(coarse_w > 1e-6, pyr_img[-1] / coarse_w.clamp_min(1e-6), mean_col)

    for lvl in range(len(pyr_img) - 2, -1, -1):
        target_hw = pyr_img[lvl].shape[-2:]
        up = F.interpolate(filled, size=target_hw, mode="bilinear", align_corners=False)
        w_l = pyr_w[lvl]
        has_w = w_l > 1e-5
        valid_col = torch.where(has_w, pyr_img[lvl] / w_l.clamp_min(1e-5), up)
        alpha = w_l.clamp(0.0, 1.0)
        filled = alpha * valid_col + (1.0 - alpha) * up

    return torch.where(valid_bg_mask.unsqueeze(0), rgb, filled.squeeze(0).clamp(0.0, 1.0))


def _jump_flood_hole_bg_disp(
    bg_disp_tile: torch.Tensor,  # [Ch, Cw]
    hole_mask_tile: torch.Tensor,  # [Ch, Cw] bool
) -> torch.Tensor:
    """Zero-sync log2 GPU Jump Flooding of `bg_disp_tile[hole_mask_tile]` across a tile."""
    h, w = bg_disp_tile.shape
    device = bg_disp_tile.device
    inf_coord = -100_000
    inf_d2 = 1_000_000_000

    yy = torch.arange(h, device=device, dtype=torch.int32)[:, None].expand(h, w)
    xx = torch.arange(w, device=device, dtype=torch.int32)[None, :].expand(h, w)

    best_y = torch.where(hole_mask_tile, yy, torch.full((h, w), inf_coord, device=device, dtype=torch.int32))
    best_x = torch.where(hole_mask_tile, xx, torch.full((h, w), inf_coord, device=device, dtype=torch.int32))
    best_d2 = torch.where(
        hole_mask_tile,
        torch.zeros((h, w), device=device, dtype=torch.int32),
        torch.full((h, w), inf_d2, device=device, dtype=torch.int32),
    )

    max_dim = max(h, w)
    step = 1
    while step * 2 < max_dim:
        step *= 2

    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    while step >= 1:
        py = F.pad(best_y[None, None].float(), (step, step, step, step), mode="constant", value=float(inf_coord))[0, 0].to(torch.int32)
        px = F.pad(best_x[None, None].float(), (step, step, step, step), mode="constant", value=float(inf_coord))[0, 0].to(torch.int32)
        for dy_s, dx_s in offsets:
            y0 = step + dy_s * step
            x0 = step + dx_s * step
            cy = py[y0 : y0 + h, x0 : x0 + w]
            cx = px[y0 : y0 + h, x0 : x0 + w]
            has_seed = cy > -50_000
            dy_c = yy - cy
            dx_c = xx - cx
            cand_d2 = torch.where(has_seed, dy_c * dy_c + dx_c * dx_c, torch.full_like(best_d2, inf_d2))
            better = cand_d2 < best_d2
            best_d2 = torch.where(better, cand_d2, best_d2)
            best_y = torch.where(better, cy, best_y)
            best_x = torch.where(better, cx, best_x)
        step //= 2

    gy = best_y.clamp(0, h - 1).to(torch.long)
    gx = best_x.clamp(0, w - 1).to(torch.long)
    flat = (gy * w + gx).reshape(-1)
    return bg_disp_tile.reshape(-1)[flat].reshape(h, w)


def _estimate_local_grain_sigmas(
    orig_crop: torch.Tensor,  # [3, Ch, Cw]
    valid_bg_mask: torch.Tensor,  # [Ch, Cw] bool
    *,
    strength: float = 0.85,
) -> tuple[float, float, float]:
    """Estimate per-channel local background sensor noise sigma via robust 3x3 residual MAD."""
    if strength <= 0.0 or int(valid_bg_mask.sum().item()) < 128:
        return (0.0, 0.0, 0.0)

    blur = F.avg_pool2d(
        F.pad(orig_crop.unsqueeze(0), (1, 1, 1, 1), mode="reflect"),
        kernel_size=3,
        stride=1,
    ).squeeze(0)
    resid = orig_crop - blur

    eroded_bg = (
        F.max_pool2d(
            F.pad((~valid_bg_mask).float().unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"),
            kernel_size=3,
            stride=1,
        ).squeeze(0).squeeze(0)
        < 0.5
    )
    sample_mask = eroded_bg if int(eroded_bg.sum().item()) >= 128 else valid_bg_mask

    sigmas: list[float] = []
    scale_3x3 = math.sqrt(8.0 / 9.0)
    for c in range(3):
        vals = resid[c][sample_mask]
        if vals.numel() > 65536:
            vals = vals[:: max(1, vals.numel() // 65536)]
        mad = float(torch.median(torch.abs(vals - torch.median(vals))).item())
        sigma_c = (1.4826 * mad / scale_3x3) * strength
        sigmas.append(min(0.032, max(0.0, sigma_c)))

    if max(sigmas) < 0.0015:
        return (0.0, 0.0, 0.0)
    return (sigmas[0], sigmas[1], sigmas[2])


def _make_tile_weight(ch: int, cw: int, overlap: int, device: torch.device) -> torch.Tensor:
    """Create smooth 2D cosine feather weights for overlapping crops (backwards-compat helper)."""
    wy = torch.ones(ch, device=device, dtype=torch.float32)
    wx = torch.ones(cw, device=device, dtype=torch.float32)
    ov_y = min(overlap, ch // 3)
    ov_x = min(overlap, cw // 3)
    if ov_y > 1:
        t = (torch.arange(ov_y, device=device, dtype=torch.float32) + 0.5) / float(ov_y)
        wy[:ov_y] = 0.5 * (1.0 - torch.cos(math.pi * t))
        wy[-ov_y:] = 0.5 * (1.0 + torch.cos(math.pi * t))
    if ov_x > 1:
        t = (torch.arange(ov_x, device=device, dtype=torch.float32) + 0.5) / float(ov_x)
        wx[:ov_x] = 0.5 * (1.0 - torch.cos(math.pi * t))
        wx[-ov_x:] = 0.5 * (1.0 + torch.cos(math.pi * t))
    return wy[:, None] * wx[None, :]


@torch.inference_mode()
def inpaint_ldi_background(
    ldi: TwoLayerLDI,
    inpainter: BigLaMaInpainter,
    config: LDIConfig | None = None,
) -> tuple[TwoLayerLDI, dict[str, Any]]:
    """Fill Layer 1 occluded background bands via full-occluder depth-relative batched 1K LaMa + grain.

    Uses centered circular tiling across `±180°`, per-tile full-res depth-relative occluder
    masking (preserving midground context and avoiding fake flat-grey push-pull inside LaMa's
    unmasked region), and variance-corrected panorama-space grain matching.
    """
    cfg = config or LDIConfig()
    _, h, w = ldi.fg_rgb.shape
    device = ldi.fg_rgb.device

    if not cfg.enabled or not bool(ldi.hole_mask.any()):
        return ldi, {"tiles_total": 0, "tiles_inpainted": 0, "hole_pct": 0.0}

    fg_disp = torch.where(
        torch.isinf(ldi.fg_radial_m), torch.zeros_like(ldi.fg_radial_m), 1.0 / ldi.fg_radial_m.clamp_min(0.15)
    )
    bg_disp = torch.where(
        torch.isinf(ldi.bg_radial_m), torch.zeros_like(ldi.bg_radial_m), 1.0 / ldi.bg_radial_m.clamp_min(0.15)
    )

    crop_sz = min(cfg.crop_size, h, w)
    overlap = min(cfg.crop_overlap, crop_sz // 4)
    all_tiles = build_centered_circular_grid(h, w, crop_sz, overlap)

    active_tiles: list[TileSpec] = []
    for tile in all_tiles:
        if bool(slice_circular_tile(ldi.hole_mask, tile).any()):
            active_tiles.append(tile)

    if not active_tiles:
        return ldi, {"tiles_total": len(all_tiles), "tiles_inpainted": 0, "hole_pct": 0.0}

    accum_rgb = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    accum_sigma = torch.zeros((3, h, w), device=device, dtype=torch.float32) if cfg.grain_match else None
    accum_w = torch.zeros((h, w), device=device, dtype=torch.float32)
    jump_thr = cfg.disp_jump_thresh

    bs = max(1, cfg.crop_batch_size)
    for b0 in range(0, len(active_tiles), bs):
        batch_tiles = active_tiles[b0 : b0 + bs]
        input_rgbs: list[torch.Tensor] = []
        lama_masks: list[torch.Tensor] = []
        tile_sigmas: list[tuple[float, float, float]] = []

        for tile in batch_tiles:
            c_rgb = slice_circular_tile(ldi.fg_rgb, tile)
            c_hole = slice_circular_tile(ldi.hole_mask, tile)
            c_fg_disp = slice_circular_tile(fg_disp, tile)
            c_bg_disp = slice_circular_tile(bg_disp, tile)

            # Full-res per-tile depth-relative occluder mask + 3-px outer halo guard around c_hole:
            # 1. Propagate each hole's background disparity via zero-sync Jump Flooding so midground
            #    objects (doorway man @ 0.30 in `024`, purple poncho @ 0.55 in `221`) stay UNMASKED.
            # 2. Expand LaMa's mask 3 px outward around `c_hole` so 1-2 px camera USM sharpening halos
            #    (e.g. bright edge beside `230` bamboo pole) and sub-cutoff hair tips (`046`) never
            #    contaminate LaMa's unmasked border context! (We still only write inside `hole_mask`.)
            hole_bg_field = _jump_flood_hole_bg_disp(c_bg_disp, c_hole)
            c_occ_local = c_hole | (c_fg_disp > hole_bg_field + 0.45 * jump_thr)
            dil_outer = (
                F.max_pool2d(
                    F.pad(c_hole.float()[None, None], (3, 3, 3, 3), mode="replicate"),
                    kernel_size=7,
                    stride=1,
                )[0, 0]
                > 0.5
            )
            full_mask = c_occ_local | dil_outer
            c_valid_bg = ~full_mask

            valid_bg_count = int(c_valid_bg.sum().item())
            if valid_bg_count >= 256:
                eff_mask = full_mask
                lama_rgb = c_rgb
            else:
                eff_mask = c_hole
                lama_rgb = _push_pull_fill_background(c_rgb, c_valid_bg) if valid_bg_count > 0 else c_rgb

            input_rgbs.append(lama_rgb)
            lama_masks.append(eff_mask.to(torch.float32).unsqueeze(0))
            if cfg.grain_match:
                tile_sigmas.append(_estimate_local_grain_sigmas(c_rgb, c_valid_bg, strength=cfg.grain_strength))

        rgb_b = torch.stack(input_rgbs, dim=0)
        mask_b = torch.stack(lama_masks, dim=0)
        pred_b = inpainter.inpaint_batch(rgb_b, mask_b)

        for bi, tile in enumerate(batch_tiles):
            pred_c = pred_b[bi]
            tile_w = make_partition_tile_weight(tile, device)
            add_circular_tile(accum_rgb, pred_c * tile_w.unsqueeze(0), tile)
            add_circular_tile(accum_w, tile_w, tile)
            if accum_sigma is not None:
                sr, sg, sb = tile_sigmas[bi]
                sig_t = torch.tensor([sr, sg, sb], device=device, dtype=torch.float32)[:, None, None]
                add_circular_tile(accum_sigma, sig_t * tile_w.unsqueeze(0), tile)

    filled = accum_w > 1e-6
    inv_w = 1.0 / accum_w.clamp_min(1e-6)
    blended_bg = torch.where(
        filled.unsqueeze(0),
        (accum_rgb * inv_w.unsqueeze(0)).clamp(0.0, 1.0),
        ldi.fg_rgb,
    )

    # Panorama-space variance-corrected (1.5523x) sensor grain applied ONCE after tile blending
    # so grain has exact local variance and zero tile-overlap attenuation or seams!
    if accum_sigma is not None:
        sigma_map = torch.where(filled.unsqueeze(0), accum_sigma * inv_w.unsqueeze(0), torch.zeros_like(accum_sigma))
        if float(sigma_map.max().item()) >= 0.0015:
            gen = torch.Generator(device=device)
            gen.manual_seed(1337)
            raw_noise = torch.randn((3, h, w), generator=gen, device=device, dtype=torch.float32)
            luma_noise = raw_noise.mean(dim=0, keepdim=True)
            corr_noise = (0.65 * luma_noise + 0.35 * raw_noise) * _CORR_GRAIN_SCALE * sigma_map
            blended_bg = torch.where(ldi.hole_mask.unsqueeze(0), (blended_bg + corr_noise).clamp(0.0, 1.0), blended_bg)

    # Smooth 1-px outer feather on hole_mask boundary into untouched source background
    hm_f = ldi.hole_mask.float()
    hm_pad = torch.cat((hm_f[:, -1:], hm_f, hm_f[:, :1]), dim=1)
    hm_pad = F.pad(hm_pad[None, None], (0, 0, 1, 1), mode="replicate")
    hm_soft = torch.maximum(hm_f, F.avg_pool2d(hm_pad, kernel_size=3, stride=1).squeeze(0).squeeze(0))
    ldi.bg_rgb = (
        hm_soft.unsqueeze(0) * blended_bg.clamp(0.0, 1.0) + (1.0 - hm_soft.unsqueeze(0)) * ldi.fg_rgb
    ).clamp(0.0, 1.0)

    stats = {
        "tiles_total": len(all_tiles),
        "tiles_inpainted": len(active_tiles),
        "hole_pct": round(100.0 * float(ldi.hole_mask.float().mean().item()), 3),
        "max_band_px": ldi.max_band_px,
    }
    return ldi, stats
