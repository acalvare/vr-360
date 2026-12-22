"""Centered circular equirectangular tile grid with exact partition-of-unity blending.

Eliminates asymmetric blind-border seams at theta = +-180° (x = 0 / W-1) and avoids
allocating full-frame horizontally padded copies at 10K/12K/15.5K resolutions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TileSpec:
    """One circularly-wrapped equirectangular tile with exact partition-of-unity overlaps."""

    y0: int
    x0: int
    ch: int
    cw: int
    ov_top: int
    ov_bot: int
    ov_left: int
    ov_right: int


def build_centered_circular_grid(
    h: int,
    w: int,
    crop_sz: int,
    overlap: int,
) -> list[TileSpec]:
    """Build a uniform 2D tile grid with Tile 0 centered on x = 0 (theta = +-180°).

    Adjacent tiles overlap symmetrically so per-tile cosine feather weights sum strictly
    to 1.000000 at every pixel of the panorama (exact partition of unity).
    """
    ch = min(crop_sz, h)
    cw = min(crop_sz, w)
    ov = min(overlap, ch // 3, cw // 3)

    # Vertical grid (non-circular, flush with y=0 and y=h)
    if ch >= h:
        y_starts = [0]
    else:
        stride_y = max(1, ch - ov)
        n_y = max(2, math.ceil((h - ch) / float(stride_y)) + 1)
        y_starts = [int(round(k * (h - ch) / float(n_y - 1))) for k in range(n_y)]

    # Horizontal grid (circular, Tile 0 centered on x=0 -> starts at (-cw // 2) % w)
    if cw >= w:
        x_starts = [0]
    else:
        stride_x = max(1, cw - ov)
        n_x = max(2, math.ceil(w / float(stride_x)))
        x_starts = [(int(round(k * w / float(n_x))) - cw // 2) % w for k in range(n_x)]

    tiles: list[TileSpec] = []
    n_y_len = len(y_starts)
    n_x_len = len(x_starts)

    for ry, y0 in enumerate(y_starts):
        ov_t = max(0, y_starts[ry - 1] + ch - y0) if ry > 0 else 0
        ov_b = max(0, y0 + ch - y_starts[ry + 1]) if ry < n_y_len - 1 else 0
        # Guard against triple overlap on tiny images
        if ov_t + ov_b > ch:
            ov_t = min(ov_t, ch // 2)
            ov_b = min(ov_b, ch - ov_t)

        for rx, x0 in enumerate(x_starts):
            if n_x_len == 1:
                ov_l, ov_r = 0, 0
            else:
                x_prev = x_starts[(rx - 1) % n_x_len]
                x_next = x_starts[(rx + 1) % n_x_len]
                step_l = (x0 - x_prev) % w
                step_r = (x_next - x0) % w
                ov_l = max(0, cw - step_l)
                ov_r = max(0, cw - step_r)
                if ov_l + ov_r > cw:
                    ov_l = min(ov_l, cw // 2)
                    ov_r = min(ov_r, cw - ov_l)

            tiles.append(
                TileSpec(
                    y0=y0,
                    x0=x0,
                    ch=ch,
                    cw=cw,
                    ov_top=ov_t,
                    ov_bot=ov_b,
                    ov_left=ov_l,
                    ov_right=ov_r,
                )
            )
    return tiles


def make_partition_tile_weight(tile: TileSpec, device: torch.device) -> torch.Tensor:
    """Create exact partition-of-unity 2D cosine feather weight [ch, cw] for `tile`.

    Uses half-pixel-centered ramp t(i) = (i + 0.5) / ov so left_ramp(i) + right_ramp(ov-1-i) == 1.0
    identically everywhere with zero non-zero border clamp bias.
    """
    wy = torch.ones(tile.ch, device=device, dtype=torch.float32)
    wx = torch.ones(tile.cw, device=device, dtype=torch.float32)

    if tile.ov_top > 0:
        t = (torch.arange(tile.ov_top, device=device, dtype=torch.float32) + 0.5) / float(tile.ov_top)
        wy[: tile.ov_top] = 0.5 * (1.0 - torch.cos(math.pi * t))
    if tile.ov_bot > 0:
        t = (torch.arange(tile.ov_bot, device=device, dtype=torch.float32) + 0.5) / float(tile.ov_bot)
        wy[-tile.ov_bot :] = 0.5 * (1.0 + torch.cos(math.pi * t))

    if tile.ov_left > 0:
        t = (torch.arange(tile.ov_left, device=device, dtype=torch.float32) + 0.5) / float(tile.ov_left)
        wx[: tile.ov_left] = 0.5 * (1.0 - torch.cos(math.pi * t))
    if tile.ov_right > 0:
        t = (torch.arange(tile.ov_right, device=device, dtype=torch.float32) + 0.5) / float(tile.ov_right)
        wx[-tile.ov_right :] = 0.5 * (1.0 + torch.cos(math.pi * t))

    return wy[:, None] * wx[None, :]


def slice_circular_tile(tensor: torch.Tensor, tile: TileSpec) -> torch.Tensor:
    """Slice [..., ch, cw] circularly in X without allocating full-frame padded copies."""
    w = tensor.shape[-1]
    y0, y1 = tile.y0, tile.y0 + tile.ch
    x0 = tile.x0
    if x0 + tile.cw <= w:
        return tensor[..., y0:y1, x0 : x0 + tile.cw]
    rem = (x0 + tile.cw) - w
    return torch.cat((tensor[..., y0:y1, x0:w], tensor[..., y0:y1, :rem]), dim=-1)


def add_circular_tile(accum: torch.Tensor, patch: torch.Tensor, tile: TileSpec) -> None:
    """Accumulate `patch` [..., ch, cw] into `accum` [..., H, W] with circular X wrap."""
    w = accum.shape[-1]
    y0, y1 = tile.y0, tile.y0 + tile.ch
    x0 = tile.x0
    if x0 + tile.cw <= w:
        accum[..., y0:y1, x0 : x0 + tile.cw].add_(patch)
    else:
        fw = w - x0
        rw = tile.cw - fw
        accum[..., y0:y1, x0:w].add_(patch[..., :fw])
        accum[..., y0:y1, :rw].add_(patch[..., fw:])
