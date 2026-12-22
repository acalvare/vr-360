"""Depth-trimap-guided ViTMatte neural alpha matting & regularized FG color estimation.

Eliminates stereoscopic floating cutout outlines around near/midground people, hair, hats,
and foreground silhouettes while preserving delicate hair strands and avoiding multi-depth
T-junction corruption:
1. Depth-gates matting strictly to near/midground occluders (`d_fg <= 4.5 m`, skipping far
   12–18 m tree canopies and mountain-vs-sky boundaries).
2. Computes the trimap unknown band globally with circular X wrap (`circular_x=True`) and
   uses a centered `±180°` circular tile grid with exact partition-of-unity blending.
3. Uses zero-sync log2 GPU Jump Flooding (Voronoi nearest-seed EDT) with upper-tier
   foreground protection at 3-depth T-junctions — zero CUDA sync stalls and zero cross-depth
   bleed between poles, hills, and sky.
4. Smoothly tapers low-alpha color decontamination back to raw RGB below `decontam_fade_end`
   so faint alpha pixels never paint floating foreground-colored veils.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from vr360.config import MattingConfig
from vr360.depth.snapping import SnappedDepthResult, _circular_max_min_pool
from vr360.geometry.tiling import (
    TileSpec,
    add_circular_tile,
    build_centered_circular_grid,
    make_partition_tile_weight,
    slice_circular_tile,
)
from vr360.ldi.inpaint import _push_pull_fill_background


@dataclass
class MattedDepthResult:
    """Output of depth-trimap-guided ViTMatte refinement."""

    radial_m: torch.Tensor  # [H, W] float32 refined metric radial distance (+inf for sky)
    disparity: torch.Tensor  # [H, W] float32 refined disparity (1/d, 0 for sky)
    discontinuity_mask: torch.Tensor  # [H, W] bool refined discontinuity contour
    boundary_alpha: torch.Tensor  # [H, W] float32 in [0, 1] (true continuous hair/edge alpha)
    fg_rgb_clean: torch.Tensor  # [3, H, W] float32 regularized FG color (untouched outside fringe)
    stats: dict[str, Any]


def _separable_max_pool_2d(x_bool: torch.Tensor, radius: int, *, circular_x: bool = False) -> torch.Tensor:
    """Fast separable 2D square dilation of a [H, W] bool mask."""
    if radius <= 0:
        return x_bool
    k = 2 * radius + 1
    f = x_bool.float().unsqueeze(0).unsqueeze(0)
    if circular_x:
        f = torch.cat((f[..., -radius:], f, f[..., :radius]), dim=-1)
    else:
        f = F.pad(f, (radius, radius, 0, 0), mode="replicate")
    f = F.max_pool2d(f, kernel_size=(1, k), stride=1)
    f = F.pad(f, (0, 0, radius, radius), mode="replicate")
    f = F.max_pool2d(f, kernel_size=(k, 1), stride=1)
    return f.squeeze(0).squeeze(0) > 0.5


def _separable_erode_2d(x_bool: torch.Tensor, radius: int, *, circular_x: bool = False) -> torch.Tensor:
    """Fast separable 2D square erosion of a [H, W] bool mask."""
    if radius <= 0:
        return x_bool
    return ~_separable_max_pool_2d(~x_bool, radius, circular_x=circular_x)


def _local_max_min_2d(x: torch.Tensor, radius: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast separable local max and min of [H, W] tensor within a (2r+1)x(2r+1) window."""
    if radius <= 0:
        return x, x
    k = 2 * radius + 1
    f = x.unsqueeze(0).unsqueeze(0)
    f_pad = F.pad(f, (radius, radius, 0, 0), mode="replicate")
    mx = F.max_pool2d(f_pad, kernel_size=(1, k), stride=1)
    mn = -F.max_pool2d(-f_pad, kernel_size=(1, k), stride=1)
    mx = F.max_pool2d(F.pad(mx, (0, 0, radius, radius), mode="replicate"), kernel_size=(k, 1), stride=1)
    mn = -F.max_pool2d(F.pad(-mn, (0, 0, radius, radius), mode="replicate"), kernel_size=(k, 1), stride=1)
    return mx.squeeze(0).squeeze(0), mn.squeeze(0).squeeze(0)


def _jump_flood_nearest_2d(
    vals: torch.Tensor,  # [H, W] or [C, H, W]
    valid_mask: torch.Tensor,  # [H, W] bool
    *,
    max_radius: int,
    fallback: torch.Tensor | None = None,
    smooth_result: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync log2 GPU Jump Flooding (Voronoi nearest-seed EDT) bounded by `max_radius`.

    Runs in O(log2(max_radius)) steps (typically 5 steps for max_radius <= 32) with ZERO
    GPU->CPU stream synchronizations. Strictly preserves per-object depth tiers without
    averaging across distinct depth discontinuities or max-pooling adjacent closer objects.
    """
    is_2d = vals.ndim == 2
    v = vals.unsqueeze(0) if is_2d else vals  # [C, H, W]
    _, h, w = v.shape
    device = v.device

    inf_coord = -100_000
    inf_d2 = 1_000_000_000

    yy = torch.arange(h, device=device, dtype=torch.int32)[:, None].expand(h, w)
    xx = torch.arange(w, device=device, dtype=torch.int32)[None, :].expand(h, w)

    best_y = torch.where(valid_mask, yy, torch.full((h, w), inf_coord, device=device, dtype=torch.int32))
    best_x = torch.where(valid_mask, xx, torch.full((h, w), inf_coord, device=device, dtype=torch.int32))
    best_d2 = torch.where(valid_mask, torch.zeros((h, w), device=device, dtype=torch.int32), torch.full((h, w), inf_d2, device=device, dtype=torch.int32))

    # Power-of-2 step schedule covering max_radius (e.g. 16, 8, 4, 2, 1)
    max_p = 1
    while max_p * 2 <= max(1, max_radius):
        max_p *= 2
    steps: list[int] = []
    s = max_p
    while s >= 1:
        steps.append(s)
        s //= 2

    # 8-neighbor Jump Flooding pass (zero CPU syncs!)
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for step in steps:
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

    reached = best_d2 <= (max_radius * max_radius)
    gy = best_y.clamp(0, h - 1).to(torch.long)
    gx = best_x.clamp(0, w - 1).to(torch.long)
    flat_idx = (gy * w + gx).reshape(-1)
    c = v.shape[0]
    gathered = v.reshape(c, h * w)[:, flat_idx].reshape(c, h, w)

    if smooth_result:
        # Gentle 3x3 smoothing strictly outside seeds softens single-pixel Voronoi seams on RGB colors
        sm = F.avg_pool2d(F.pad(gathered[None], (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)[0]
        gathered = torch.where(valid_mask.unsqueeze(0), v, sm)

    if fallback is not None:
        fb = fallback.unsqueeze(0) if is_2d else fallback
        out = torch.where(reached.unsqueeze(0), gathered, fb)
    else:
        out = torch.where(reached.unsqueeze(0), gathered, v)

    return (out[0] if is_2d else out), reached


def _push_pull_scalar(vals: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Fast GPU multiscale push-pull extrapolation for a single-channel [H, W] scalar field."""
    if not bool(valid_mask.any()) or bool(valid_mask.all()):
        return vals
    v_min = float(vals[valid_mask].min().item())
    v_max = float(vals[valid_mask].max().item())
    span = max(v_max - v_min, 1e-6)
    normed = ((vals - v_min) / span).clamp(0.0, 1.0)
    filled = _push_pull_fill_background(normed.unsqueeze(0).expand(3, -1, -1), valid_mask)[0]
    return filled * span + v_min


class ViTMatteRefiner:
    """Batched GPU `VitMatteForImageMatting` wrapper."""

    def __init__(
        self,
        config: MattingConfig | None = None,
        *,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = config or MattingConfig()
        self.device = torch.device(device)
        self._model: Any = None

    def load(self) -> Any:
        if self._model is not None:
            return self._model
        from transformers import VitMatteForImageMatting

        model = VitMatteForImageMatting.from_pretrained(self.cfg.model_id)
        model.eval()
        model.to(self.device)
        self._model = model
        return model

    @torch.inference_mode()
    def predict_batch(
        self,
        rgb_batch: torch.Tensor,  # [B, 3, H, W] float32 in [0, 1]
        trimap_batch: torch.Tensor,  # [B, 1, H, W] float32 in {0.0, 0.5, 1.0}
    ) -> torch.Tensor:
        """Predict continuous alpha matte [B, H, W] in [0, 1] for a batch of tiles."""
        model = self.load()
        _, _, h, w = rgb_batch.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32

        rgb_norm = rgb_batch.to(device=self.device, dtype=torch.float32) * 2.0 - 1.0
        tri = trimap_batch.to(device=self.device, dtype=torch.float32)

        if pad_h > 0 or pad_w > 0:
            rgb_norm = F.pad(rgb_norm, (0, pad_w, 0, pad_h), mode="reflect")
            tri = F.pad(tri, (0, pad_w, 0, pad_h), mode="reflect")

        pixel_values = torch.cat((rgb_norm, tri), dim=1)  # [B, 4, Hp, Wp]

        use_bf16 = self.cfg.bf16 and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            alphas = model(pixel_values=pixel_values).alphas  # [B, 1, Hp, Wp]

        alphas = alphas.to(torch.float32).clamp(0.0, 1.0)
        if pad_h > 0 or pad_w > 0:
            alphas = alphas[:, :, :h, :w]
        return alphas.squeeze(1)

    @torch.inference_mode()
    def refine(
        self,
        snapped: SnappedDepthResult,
        rgb_hr: torch.Tensor,
        *,
        sky_disp_thresh: float = 1e-4,
    ) -> MattedDepthResult:
        """Refine snapped near/midground foreground edges with depth-trimap-guided ViTMatte."""
        cfg = self.cfg
        _, h, w = rgb_hr.shape
        device = rgb_hr.device

        disp = snapped.disparity.to(device=device, dtype=torch.float32)
        if not cfg.enabled:
            return MattedDepthResult(
                radial_m=snapped.radial_m,
                disparity=disp,
                discontinuity_mask=snapped.discontinuity_mask,
                boundary_alpha=snapped.boundary_alpha,
                fg_rgb_clean=snapped.fg_rgb_clean,
                stats={"enabled": False, "tiles_matted": 0},
            )

        # Scale trimap widths cleanly with working resolution (at 8K: in=4px, out=10px; at 12K: in=6px, out=15px)
        scale_res = w / 8192.0
        r_in = max(2, min(20, round(cfg.trimap_in_px_8k * scale_res)))
        r_out = max(4, min(28, round(cfg.trimap_out_px_8k * scale_res)))

        # Depth-gate cliffs strictly to near/midground occluders (d_fg <= ~4.5 m),
        # skipping distant 12-18 m tree canopies & mountain-vs-sky ridges!
        d_max1, d_min1 = _circular_max_min_pool(disp, 1)
        span1 = d_max1 - d_min1
        cliff = (
            (d_max1 >= cfg.min_fg_disp)
            & (span1 > cfg.disp_jump_abs)
            & ((span1 / (d_max1 + 0.05)) > cfg.disp_jump_rel)
        )
        if not bool(cliff.any()):
            return MattedDepthResult(
                radial_m=snapped.radial_m,
                disparity=disp,
                discontinuity_mask=cliff,
                boundary_alpha=torch.ones((h, w), device=device, dtype=torch.float32),
                fg_rgb_clean=rgb_hr,
                stats={"enabled": True, "tiles_matted": 0, "unknown_pct": 0.0},
            )

        # Compute trimap dilation masks ONCE globally with circular X wrap so cliffs right next to
        # tile borders or theta = +-180° NEVER clip!
        near_in_g = _separable_max_pool_2d(cliff, r_in, circular_x=True)
        near_out_g = _separable_max_pool_2d(cliff, r_out, circular_x=True)

        crop_sz = min(cfg.crop_size, h, w)
        crop_sz = max(64, (crop_sz // 32) * 32)
        overlap = min(cfg.crop_overlap, crop_sz // 4)
        all_tiles = build_centered_circular_grid(h, w, crop_sz, overlap)

        # Select tiles containing genuine depth-gated cliffs (or their global unknown band)
        active_tiles: list[TileSpec] = []
        for tile in all_tiles:
            if int(slice_circular_tile(near_out_g, tile).sum().item()) >= 64:
                active_tiles.append(tile)

        if not active_tiles:
            return MattedDepthResult(
                radial_m=snapped.radial_m,
                disparity=disp,
                discontinuity_mask=cliff,
                boundary_alpha=torch.ones((h, w), device=device, dtype=torch.float32),
                fg_rgb_clean=rgb_hr,
                stats={"enabled": True, "tiles_matted": 0, "unknown_pct": 0.0},
            )

        # Accumulators over the full panorama (only updated inside unknown bands; zero *_xpad clones!)
        acc_alpha = torch.zeros((h, w), device=device, dtype=torch.float32)
        acc_fg_disp = torch.zeros((h, w), device=device, dtype=torch.float32)
        acc_bg_disp = torch.zeros((h, w), device=device, dtype=torch.float32)
        acc_fg_rgb = torch.zeros((3, h, w), device=device, dtype=torch.float32)
        acc_w = torch.zeros((h, w), device=device, dtype=torch.float32)

        r_loc = max(r_in, r_out) + 6
        bs = max(1, cfg.crop_batch_size)
        for b0 in range(0, len(active_tiles), bs):
            batch_tiles = active_tiles[b0 : b0 + bs]
            rgb_list: list[torch.Tensor] = []
            tri_list: list[torch.Tensor] = []
            meta_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

            for tile in batch_tiles:
                c_rgb = slice_circular_tile(rgb_hr, tile)
                c_disp = slice_circular_tile(disp, tile)
                c_cliff = slice_circular_tile(cliff, tile)
                c_dmax1 = slice_circular_tile(d_max1, tile)
                c_dmin1 = slice_circular_tile(d_min1, tile)
                c_near_in = slice_circular_tile(near_in_g, tile)
                c_near_out = slice_circular_tile(near_out_g, tile)

                # Local cliff threshold via zero-sync Jump Flooding (Voronoi nearest-cliff)
                # falling back to smooth push-pull ONLY far outside local cliff neighborhoods
                thr_seed = 0.5 * (c_dmax1 + c_dmin1)
                if bool(c_cliff.any()):
                    thr_global = _push_pull_scalar(thr_seed, c_cliff)
                    thr_local, _ = _jump_flood_nearest_2d(
                        thr_seed, c_cliff, max_radius=r_loc + 6, fallback=thr_global
                    )
                else:
                    # Tile only overlaps a cliff's global dilation margin from an adjacent tile
                    d_hi_t, d_lo_t = _local_max_min_2d(c_disp, r_loc)
                    thr_local = 0.5 * (d_hi_t + d_lo_t)

                is_fg_tile = c_disp >= thr_local

                # Unknown band using the globally dilated circular masks (zero cross-tile clipping!)
                unknown = (is_fg_tile & c_near_in) | ((~is_fg_tile) & c_near_out)

                # Upper-tier foreground protection at 3-depth T-junctions (e.g. 2m pole crossing 12.5m hill):
                # only pixels belonging to the local upper depth tier (>= 0.85 * d_hi_loc) count as
                # `upper_def_fg` so a distant hill's cliff can NEVER suppress a thin pole's rescued core
                # or overwrite a thin pole's disparity!
                d_hi_loc, d_lo_loc = _local_max_min_2d(c_disp, r_loc)
                def_fg = is_fg_tile & (~unknown)
                upper_def_fg = def_fg & (c_disp >= 0.85 * d_hi_loc)

                thin_core = _separable_erode_2d(is_fg_tile, 2, circular_x=False)
                if bool(thin_core.any()):
                    near_upper_fg = _separable_max_pool_2d(upper_def_fg, max(12, r_in * 3), circular_x=False)
                    rescued_core = thin_core & (~near_upper_fg)
                    def_fg = def_fg | rescued_core
                    upper_def_fg = upper_def_fg | rescued_core
                    unknown = unknown & (~rescued_core)

                def_bg = (~is_fg_tile) & (~unknown)

                # Degenerate tile safeguard
                if not (bool(def_fg.any()) and bool(def_bg.any())):
                    def_fg = is_fg_tile & (~c_cliff)
                    upper_def_fg = def_fg
                    def_bg = (~is_fg_tile) & (~c_cliff)
                    unknown = c_cliff

                trimap = torch.where(
                    def_fg,
                    torch.ones_like(c_disp),
                    torch.where(def_bg, torch.zeros_like(c_disp), torch.full_like(c_disp, 0.5)),
                )

                # Zero-sync Voronoi nearest-seed extrapolation clamped strictly to [d_lo_loc, d_hi_loc]
                fg_seed_mask = upper_def_fg if bool(upper_def_fg.any()) else def_fg
                fg_disp_f, _ = _jump_flood_nearest_2d(
                    c_disp, fg_seed_mask, max_radius=r_loc + 4, fallback=d_hi_loc
                )
                bg_disp_f, _ = _jump_flood_nearest_2d(
                    c_disp, def_bg, max_radius=r_loc + 4, fallback=d_lo_loc
                )
                fg_disp_f = fg_disp_f.clamp(d_lo_loc, d_hi_loc)
                bg_disp_f = bg_disp_f.clamp(d_lo_loc, d_hi_loc)

                rgb_list.append(c_rgb)
                tri_list.append(trimap.unsqueeze(0))
                meta_list.append((unknown, def_fg, def_bg, fg_disp_f, bg_disp_f))

            alphas_b = self.predict_batch(torch.stack(rgb_list, dim=0), torch.stack(tri_list, dim=0))

            for bi, tile in enumerate(batch_tiles):
                c_rgb = rgb_list[bi]
                c_alpha = alphas_b[bi]  # [ch, cw] in [0, 1]
                unknown, def_fg, def_bg, fg_disp_f, bg_disp_f = meta_list[bi]

                c_alpha = torch.where(
                    def_fg, torch.ones_like(c_alpha), torch.where(def_bg, torch.zeros_like(c_alpha), c_alpha)
                )

                # Zero-sync local nearest-seed FG/BG color estimation + low-alpha decontamination taper
                pure_fg_m = c_alpha >= cfg.alpha_fg_cutoff
                pure_bg_m = c_alpha <= cfg.alpha_bg_cutoff
                col_rad = max(r_in, r_out) + 8
                f_seed_m = pure_fg_m if bool(pure_fg_m.any()) else def_fg
                b_seed_m = pure_bg_m if bool(pure_bg_m.any()) else def_bg

                f_bar, f_ok = _jump_flood_nearest_2d(c_rgb, f_seed_m, max_radius=col_rad, smooth_result=True)
                b_bar, b_ok = _jump_flood_nearest_2d(c_rgb, b_seed_m, max_radius=col_rad, smooth_result=True)
                if not bool(f_ok[unknown].all()):
                    f_fb = _push_pull_fill_background(c_rgb, f_seed_m)
                    f_bar = torch.where(f_ok.unsqueeze(0), f_bar, f_fb)
                if not bool(b_ok[unknown].all()):
                    b_fb = _push_pull_fill_background(c_rgb, b_seed_m)
                    b_bar = torch.where(b_ok.unsqueeze(0), b_bar, b_fb)

                a3 = c_alpha.unsqueeze(0)
                lam = cfg.fg_color_reg
                f_raw = ((a3 * (c_rgb - (1.0 - a3) * b_bar) + lam * f_bar) / (a3 * a3 + lam)).clamp(0.0, 1.0)
                f_lo = (torch.minimum(c_rgb, f_bar) - 0.12).clamp(0.0, 1.0)
                f_hi = (torch.maximum(c_rgb, f_bar) + 0.12).clamp(0.0, 1.0)
                f_raw = f_raw.clamp(f_lo, f_hi)

                # Taper color decontamination smoothly back to raw c_rgb at low alpha so faint alpha
                # pixels (0.11..0.30) NEVER paint floating foreground-colored veils!
                fade_span = max(0.05, cfg.decontam_fade_end - cfg.alpha_bg_cutoff)
                w_dec = ((a3 - cfg.alpha_bg_cutoff) / fade_span).clamp(0.0, 1.0)
                f_est = w_dec * f_raw + (1.0 - w_dec) * c_rgb

                semi_m = unknown & (c_alpha > cfg.alpha_bg_cutoff) & (c_alpha < cfg.alpha_fg_cutoff)
                c_fg_rgb = torch.where(semi_m.unsqueeze(0), f_est, c_rgb)

                tile_w = make_partition_tile_weight(tile, device)
                uw = torch.where(unknown, tile_w, torch.zeros_like(tile_w))
                add_circular_tile(acc_alpha, c_alpha * uw, tile)
                add_circular_tile(acc_fg_disp, fg_disp_f * uw, tile)
                add_circular_tile(acc_bg_disp, bg_disp_f * uw, tile)
                add_circular_tile(acc_fg_rgb, c_fg_rgb * uw.unsqueeze(0), tile)
                add_circular_tile(acc_w, uw, tile)

        in_unk = acc_w > 1e-6
        inv_w = 1.0 / acc_w.clamp_min(1e-6)
        matted_alpha = (acc_alpha * inv_w).clamp(0.0, 1.0)
        fg_disp_g = acc_fg_disp * inv_w
        bg_disp_g = acc_bg_disp * inv_w
        fg_rgb_g = (acc_fg_rgb * inv_w.unsqueeze(0)).clamp(0.0, 1.0)

        is_matted_fg = in_unk & (matted_alpha > cfg.alpha_bg_cutoff)
        is_matted_bg = in_unk & (~is_matted_fg)
        is_semi = in_unk & (matted_alpha > cfg.alpha_bg_cutoff) & (matted_alpha < cfg.alpha_fg_cutoff)

        out_disp = torch.where(is_matted_fg, fg_disp_g, torch.where(is_matted_bg, bg_disp_g, disp))
        out_alpha = torch.where(is_semi, matted_alpha, torch.ones_like(matted_alpha))
        out_fg_rgb = torch.where(is_semi.unsqueeze(0), fg_rgb_g, rgb_hr)

        dm_hi, dm_lo = _circular_max_min_pool(out_disp, 1)
        out_cliff = ((dm_hi - dm_lo) > cfg.disp_jump_abs) & (((dm_hi - dm_lo) / (dm_hi + 0.05)) > cfg.disp_jump_rel)

        out_radial = torch.where(
            out_disp <= sky_disp_thresh,
            torch.full_like(out_disp, float("inf")),
            1.0 / out_disp.clamp_min(1e-5),
        )

        stats = {
            "enabled": True,
            "tiles_total": len(all_tiles),
            "tiles_matted": len(active_tiles),
            "trimap_in_out_px": [r_in, r_out],
            "unknown_pct": round(100.0 * float(in_unk.float().mean().item()), 3),
            "semi_transparent_pct": round(100.0 * float(is_semi.float().mean().item()), 3),
        }
        return MattedDepthResult(
            radial_m=out_radial,
            disparity=out_disp,
            discontinuity_mask=out_cliff,
            boundary_alpha=out_alpha,
            fg_rgb_clean=out_fg_rgb,
            stats=stats,
        )
