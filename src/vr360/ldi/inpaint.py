"""Single-pass foreground-sanitized context + batched 1K LaMa + local grain matching (PLAN.md §3).

Prevents LaMa from ever extending foreground objects (heads, shoulders, poles) into occluded
background holes by replacing adjacent foreground context pixels with smooth background-side
push-pull extrapolation before batched 1K LaMa inference, then matching local background sensor
grain onto every inpainted region.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from vr360.config import LDIConfig
from vr360.ldi.builder import TwoLayerLDI
from vr360.ldi.lama import BigLaMaInpainter


def _push_pull_fill_background(
    rgb: torch.Tensor,  # [3, H, W]
    valid_bg_mask: torch.Tensor,  # [H, W] bool (True = genuine background pixel)
) -> torch.Tensor:
    """Fast GPU multiscale push-pull extrapolation from ONLY genuine background pixels.

    Replaces all foreground-occluder and hole pixels with a smooth, artifact-free continuation
    of the surrounding true background so LaMa never sees foreground skin/clothes/poles as context.
    """
    if bool(valid_bg_mask.all()) or not bool(valid_bg_mask.any()):
        return rgb

    val = valid_bg_mask.to(torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    img = rgb.unsqueeze(0) * val  # [1, 3, H, W]

    # Push phase: build weighted Gaussian-like pyramid down until almost fully filled
    pyr_img = [img]
    pyr_w = [val]
    curr_i, curr_w = img, val
    while min(curr_i.shape[-2:]) > 8 and not bool((curr_w > 1e-4).all()):
        curr_i = F.avg_pool2d(curr_i, kernel_size=2, stride=2, ceil_mode=True)
        curr_w = F.avg_pool2d(curr_w, kernel_size=2, stride=2, ceil_mode=True)
        pyr_img.append(curr_i)
        pyr_w.append(curr_w)

    # Coarsest normalized estimate
    coarse_w = pyr_w[-1]
    if bool((coarse_w > 1e-6).any()):
        mean_col = pyr_img[-1].sum(dim=(-2, -1), keepdim=True) / coarse_w.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    else:
        mean_col = rgb.mean(dim=(-2, -1), keepdim=True).unsqueeze(0)
    filled = torch.where(coarse_w > 1e-6, pyr_img[-1] / coarse_w.clamp_min(1e-6), mean_col)

    # Pull phase: upsample and composite exact finer valid pixels back in
    for lvl in range(len(pyr_img) - 2, -1, -1):
        target_hw = pyr_img[lvl].shape[-2:]
        up = F.interpolate(filled, size=target_hw, mode="bilinear", align_corners=False)
        w_l = pyr_w[lvl]
        # Normalized valid color where weight > 0, blended smoothly with upsampled coarse background
        has_w = w_l > 1e-5
        valid_col = torch.where(has_w, pyr_img[lvl] / w_l.clamp_min(1e-5), up)
        alpha = w_l.clamp(0.0, 1.0)
        filled = alpha * valid_col + (1.0 - alpha) * up

    return torch.where(valid_bg_mask.unsqueeze(0), rgb, filled.squeeze(0).clamp(0.0, 1.0))


def _estimate_and_apply_local_grain(
    inpainted_crop: torch.Tensor,  # [3, Ch, Cw]
    orig_crop: torch.Tensor,  # [3, Ch, Cw]
    hole_mask: torch.Tensor,  # [Ch, Cw] bool
    valid_bg_mask: torch.Tensor,  # [Ch, Cw] bool
    *,
    strength: float = 0.85,
    seed: int = 0,
) -> torch.Tensor:
    """Estimate local background noise sigma from nearby valid background and match onto LaMa fills."""
    if strength <= 0.0 or not bool(hole_mask.any()) or int(valid_bg_mask.sum().item()) < 128:
        return inpainted_crop

    # Compute high-frequency residual on valid background: r = I - blur3x3(I)
    blur = F.avg_pool2d(
        F.pad(orig_crop.unsqueeze(0), (1, 1, 1, 1), mode="reflect"),
        kernel_size=3,
        stride=1,
    ).squeeze(0)
    resid = orig_crop - blur  # [3, Ch, Cw]

    # Restrict to valid background pixels away from sharp edges (avoid mistaking edges for noise)
    eroded_bg = (
        F.max_pool2d(
            F.pad((~valid_bg_mask).float().unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"),
            kernel_size=3,
            stride=1,
        ).squeeze(0).squeeze(0)
        < 0.5
    )
    sample_mask = eroded_bg if int(eroded_bg.sum().item()) >= 128 else valid_bg_mask

    # Robust MAD noise estimator per channel: sigma = 1.4826 * MAD / sqrt(8/9)
    sigmas: list[float] = []
    scale_3x3 = math.sqrt(8.0 / 9.0)
    for c in range(3):
        vals = resid[c][sample_mask]
        if vals.numel() > 65536:
            vals = vals[:: max(1, vals.numel() // 65536)]
        mad = float(torch.median(torch.abs(vals - torch.median(vals))).item())
        sigma_c = (1.4826 * mad / scale_3x3) * strength
        # Cap gently so textured foliage isn't over-noised while high-ISO indoor/night grain matches
        sigmas.append(min(0.032, max(0.0, sigma_c)))

    if max(sigmas) < 0.0015:
        return inpainted_crop

    gen = torch.Generator(device=inpainted_crop.device)
    gen.manual_seed(1337 + seed)
    sigma_t = torch.tensor(sigmas, device=inpainted_crop.device, dtype=torch.float32)[:, None, None]
    noise = torch.randn(inpainted_crop.shape, generator=gen, device=inpainted_crop.device, dtype=torch.float32) * sigma_t

    # Also match subtle residual luminance correlation across RGB (real sensor grain is partially luma-correlated)
    luma_noise = noise.mean(dim=0, keepdim=True)
    corr_noise = 0.65 * luma_noise + 0.35 * noise
    # Softly ramp noise into hole interior so border transition is invisible
    out = torch.where(hole_mask.unsqueeze(0), (inpainted_crop + corr_noise).clamp(0.0, 1.0), inpainted_crop)
    return out


def _make_tile_weight(ch: int, cw: int, overlap: int, device: torch.device) -> torch.Tensor:
    """Create smooth 2D cosine feather weights for overlapping 1K crops."""
    wy = torch.ones(ch, device=device, dtype=torch.float32)
    wx = torch.ones(cw, device=device, dtype=torch.float32)
    ov_y = min(overlap, ch // 3)
    ov_x = min(overlap, cw // 3)
    if ov_y > 1:
        ramp = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, ov_y, device=device)))
        wy[:ov_y] = ramp.clamp_min(1e-3)
        wy[-ov_y:] = torch.flip(ramp, dims=[0]).clamp_min(1e-3)
    if ov_x > 1:
        ramp = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, ov_x, device=device)))
        wx[:ov_x] = ramp.clamp_min(1e-3)
        wx[-ov_x:] = torch.flip(ramp, dims=[0]).clamp_min(1e-3)
    return wy[:, None] * wx[None, :]


@torch.inference_mode()
def inpaint_ldi_background(
    ldi: TwoLayerLDI,
    inpainter: BigLaMaInpainter,
    config: LDIConfig | None = None,
) -> tuple[TwoLayerLDI, dict[str, Any]]:
    """Fill Layer 1 occluded background bands via foreground-sanitized batched 1K LaMa + grain matching.

    Tiles circularly in X across the +-180° wrap seam, skips tiles with zero holes, and leaves
    all non-hole background pixels untouched.
    """
    cfg = config or LDIConfig()
    _, h, w = ldi.fg_rgb.shape
    device = ldi.fg_rgb.device

    if not cfg.enabled or not bool(ldi.hole_mask.any()):
        return ldi, {"tiles_total": 0, "tiles_inpainted": 0, "hole_pct": 0.0}

    crop_sz = min(cfg.crop_size, h, w)
    overlap = min(cfg.crop_overlap, crop_sz // 4)
    stride = max(64, crop_sz - overlap)

    # Vertical tile starts (clamped cleanly to [0, h - crop_sz])
    y_starts = list(range(0, max(1, h - crop_sz), stride))
    if not y_starts or y_starts[-1] + crop_sz < h:
        y_starts.append(max(0, h - crop_sz))
    # Horizontal tile starts (circularly covering [0, w) INCLUDING wrap across x=0 <-> w-1!)
    x_starts = list(range(0, w, stride))

    # Pre-filter tiles that actually contain hole pixels
    active_tiles: list[tuple[int, int]] = []
    # Build circularly padded views in X by `crop_sz` so slicing across +-180° is O(1)
    pad_x = crop_sz
    rgb_xpad = torch.cat((ldi.fg_rgb, ldi.fg_rgb[:, :, :pad_x]), dim=2)
    hole_xpad = torch.cat((ldi.hole_mask, ldi.hole_mask[:, :pad_x]), dim=1)
    occ_xpad = torch.cat((ldi.fg_occluder_mask, ldi.fg_occluder_mask[:, :pad_x]), dim=1)

    for y0 in y_starts:
        y1 = y0 + crop_sz
        for x0 in x_starts:
            x1 = x0 + crop_sz
            if bool(hole_xpad[y0:y1, x0:x1].any()):
                active_tiles.append((y0, x0))

    if not active_tiles:
        return ldi, {"tiles_total": len(y_starts) * len(x_starts), "tiles_inpainted": 0, "hole_pct": 0.0}

    accum_rgb = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    accum_w = torch.zeros((h, w), device=device, dtype=torch.float32)
    tile_w = _make_tile_weight(crop_sz, crop_sz, overlap, device)

    # Process active tiles in GPU batches
    bs = max(1, cfg.crop_batch_size)
    for b0 in range(0, len(active_tiles), bs):
        batch_coords = active_tiles[b0 : b0 + bs]
        sanitized_rgbs: list[torch.Tensor] = []
        lama_masks: list[torch.Tensor] = []
        orig_crops: list[torch.Tensor] = []
        hole_crops: list[torch.Tensor] = []
        valid_bg_crops: list[torch.Tensor] = []

        for y0, x0 in batch_coords:
            y1, x1 = y0 + crop_sz, x0 + crop_sz
            c_rgb = rgb_xpad[:, y0:y1, x0:x1]
            c_hole = hole_xpad[y0:y1, x0:x1]
            c_occ = occ_xpad[y0:y1, x0:x1]

            # Valid background pixels are strictly ~c_occ (with fg_dilate_px already enveloping
            # hair/ear rims into c_occ, every pixel outside c_occ is sharp, genuine 8K background!).
            # CRITICAL: NEVER overwrite unmasked pixels outside eff_mask with blurry push-pull,
            # or LaMa will see a flat push-pull border and extend a solid gray/olive ribbon!
            c_valid_bg = ~c_occ

            # Sanitize ONLY foreground occluder pixels (c_occ) using smooth background push-pull
            # so LaMa sees real sharp 8K background on the BG edge and clean extrapolated BG
            # (zero faces/ears/shirts) on the FG interior edge.
            sanitized = _push_pull_fill_background(c_rgb, c_valid_bg)

            # Dilate LaMa inpaint mask by 2 px strictly INTO c_occ (foreground side) so every
            # pixel outside eff_mask on the background side is 100% crisp original 8K RGB!
            dil_hole = (
                F.max_pool2d(
                    F.pad(c_hole.float().unsqueeze(0).unsqueeze(0), (2, 2, 2, 2), mode="replicate"),
                    kernel_size=5,
                    stride=1,
                ).squeeze(0).squeeze(0)
                > 0.5
            )
            eff_mask = c_hole | (dil_hole & c_occ)

            sanitized_rgbs.append(sanitized)
            lama_masks.append(eff_mask.to(torch.float32).unsqueeze(0))
            orig_crops.append(c_rgb)
            hole_crops.append(c_hole)
            valid_bg_crops.append(c_valid_bg)

        rgb_b = torch.stack(sanitized_rgbs, dim=0)  # [B, 3, C, C]
        mask_b = torch.stack(lama_masks, dim=0)  # [B, 1, C, C]
        pred_b = inpainter.inpaint_batch(rgb_b, mask_b)  # [B, 3, C, C]

        for bi, (y0, x0) in enumerate(batch_coords):
            y1 = y0 + crop_sz
            pred_c = pred_b[bi]
            if cfg.grain_match:
                pred_c = _estimate_and_apply_local_grain(
                    pred_c,
                    orig_crops[bi],
                    hole_crops[bi],
                    valid_bg_crops[bi],
                    strength=cfg.grain_strength,
                    seed=y0 * 10007 + x0,
                )

            # Accumulate with circular horizontal wrap back into [H, W]
            if x0 + crop_sz <= w:
                accum_rgb[:, y0:y1, x0 : x0 + crop_sz].add_(pred_c * tile_w.unsqueeze(0))
                accum_w[y0:y1, x0 : x0 + crop_sz].add_(tile_w)
            else:
                first_w = w - x0
                rem_w = crop_sz - first_w
                accum_rgb[:, y0:y1, x0:w].add_(pred_c[:, :, :first_w] * tile_w[:, :first_w].unsqueeze(0))
                accum_w[y0:y1, x0:w].add_(tile_w[:, :first_w])
                accum_rgb[:, y0:y1, 0:rem_w].add_(pred_c[:, :, first_w:] * tile_w[:, first_w:].unsqueeze(0))
                accum_w[y0:y1, 0:rem_w].add_(tile_w[:, first_w:])

    filled = accum_w > 1e-6
    blended_bg = torch.where(
        filled.unsqueeze(0),
        accum_rgb / accum_w.clamp_min(1e-6).unsqueeze(0),
        ldi.fg_rgb,
    )
    # Feather the transition of blended_bg gently across the 2-px outer edge of hole_mask so
    # Layer 1 background transitions seamlessly into crisp untouched 8K background!
    hm_f = ldi.hole_mask.float()
    hm_pad = torch.cat((hm_f[:, -1:], hm_f, hm_f[:, :1]), dim=1)
    hm_pad = F.pad(hm_pad[None, None], (0, 0, 1, 1), mode="replicate")
    hm_soft = torch.maximum(hm_f, F.avg_pool2d(hm_pad, kernel_size=3, stride=1).squeeze(0).squeeze(0))
    ldi.bg_rgb = (hm_soft.unsqueeze(0) * blended_bg.clamp(0.0, 1.0) + (1.0 - hm_soft.unsqueeze(0)) * ldi.fg_rgb).clamp(0.0, 1.0)

    stats = {
        "tiles_total": len(y_starts) * len(x_starts),
        "tiles_inpainted": len(active_tiles),
        "hole_pct": round(100.0 * float(ldi.hole_mask.float().mean().item()), 3),
        "max_band_px": ldi.max_band_px,
    }
    return ldi, stats
