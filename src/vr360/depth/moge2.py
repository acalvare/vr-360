"""MoGe-2 multi-view spherical panorama depth estimator (Milestone 2).

Uses `microsoft/moge-2-vitl` (metric scale, sharp boundaries, built-in sky/validity mask)
across 14 equatorial-priority tangent perspective views:
- 8 level horizon views (pitch=0°, yaw every 45°, fov=95°) so people, faces, boats, and
  the +-180° wrap seam sit dead-center in upright perspective frames
- 3 upper views (pitch=+55°, yaw=0°/120°/-120°, fov=100°)
- 3 lower views (pitch=-55°, yaw=60°/180°/-60°, fov=100°)

Explicitly converts each view's planar depth z to true spherical radial distance r = z / cos(alpha)
via `vr360.geometry.spherical.planar_z_to_radial_r`, aligns inter-view log-scale residuals while
preserving MoGe-2's metric scale (zero mean shift), and solves a fast GPU circular gradient-domain
Poisson merge (wrap_x=True) at 2048x1024 for zero seams across views and across +-180°.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from vr360.config import MoGe2Config
from vr360.depth.base import DepthPrediction
from vr360.geometry.spherical import erp_rays, erp_to_tangent, planar_z_to_radial_r


def _get_moge_cameras(fov_eq_deg: float = 95.0) -> list[tuple[float, float, float]]:
    """Return list of (yaw_deg, pitch_deg, fov_deg) for 14 equatorial-priority spherical views."""
    cams: list[tuple[float, float, float]] = []
    # 8 level equatorial views (every 45°, covering +-180° wrap seam dead-center at yaw=180°)
    for k in range(8):
        yaw = -180.0 + k * 45.0
        cams.append((yaw, 0.0, fov_eq_deg))
    # 3 upper views covering +20°..+90°
    for yaw in (0.0, 120.0, -120.0):
        cams.append((yaw, 55.0, max(fov_eq_deg, 102.0)))
    # 3 lower views covering -20°..-90° (floor + nadir)
    for yaw in (60.0, 180.0, -60.0):
        cams.append((yaw, -55.0, max(fov_eq_deg, 102.0)))
    return cams


def _project_erp_to_view(
    erp_dirs: torch.Tensor,  # [H, W, 3] world unit rays (+X right, +Y up, +Z forward)
    yaw_rad: float,
    pitch_rad: float,
    fov_rad: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project ERP world rays into a perspective tangent camera looking at (yaw, pitch).

    Returns:
        grid [1, H, W, 2] in [-1, 1] for grid_sample,
        in_fov [H, W] bool,
        weight [H, W] float32 (sharp center-dominant angular + border taper weight).
    """
    wx, wy, wz = erp_dirs[..., 0], erp_dirs[..., 1], erp_dirs[..., 2]

    # Inverse yaw around +Y (world -> yaw-aligned):
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    rx = wx * cy - wz * sy
    ry = wy
    rz = wx * sy + wz * cy

    # Inverse pitch around +X (yaw-aligned -> camera local where +Z is optical axis, +Y up, +X right):
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cx = rx
    cy_cam = ry * cp - rz * sp
    cz = ry * sp + rz * cp

    tan_half = math.tan(0.5 * fov_rad)
    cz_safe = cz.clamp_min(1e-5)
    nx = cx / (cz_safe * tan_half)  # [-1, 1] left-to-right
    ny = -cy_cam / (cz_safe * tan_half)  # [-1, 1] top-to-bottom (grid_sample y=-1 is top!)

    # Keep slight inner margin (0.98) so extreme perspective corners never bleed
    in_fov = (cz > 0.05) & (nx.abs() <= 0.98) & (ny.abs() <= 0.98)

    # Smooth border taper * sharp center cosine weight (favors view closest to optical axis)
    margin = (0.98 - torch.maximum(nx.abs(), ny.abs())).clamp(0.0, 0.25) / 0.25
    border_w = margin * margin * (3.0 - 2.0 * margin)
    cos_ang = cz.clamp(0.0, 1.0)
    weight = torch.where(in_fov, border_w * (cos_ang**6), torch.zeros_like(cos_ang))

    grid = torch.stack((nx, ny), dim=-1).unsqueeze(0)
    return grid, in_fov, weight


def _weighted_median_1d(vals: torch.Tensor, weights: torch.Tensor) -> float:
    """Compute weighted median of 1D float tensors on GPU."""
    order = torch.argsort(vals)
    v_sorted = vals[order]
    w_sorted = weights[order].clamp_min(0.0)
    total = float(w_sorted.sum().item())
    if total <= 1e-12:
        return float(torch.median(vals).item())
    cdf = torch.cumsum(w_sorted, dim=0)
    idx = int(torch.searchsorted(cdf, 0.5 * total).clamp(0, v_sorted.numel() - 1).item())
    return float(v_sorted[idx].item())


def _suppress_isolated_sky_pockets(
    sky_mask: torch.Tensor,
    *,
    min_area_frac: float = 0.0015,
) -> torch.Tensor:
    """Remove tiny isolated backlit cave/canopy sky pockets while preserving real open sky.

    Operates at 1/4 resolution with circular horizontal connectivity so components crossing
    +-180° stay unified. Only removes small components (< min_area_frac of image) that do
    NOT touch the zenith border (row 0) and are surrounded above and below by finite geometry.
    """
    if not bool(sky_mask.any()):
        return sky_mask
    import numpy as np
    from scipy.ndimage import label as cc_label

    mh, mw = sky_mask.shape
    ds = 4 if mw >= 1024 else 1
    sh, sw = max(1, mh // ds), max(1, mw // ds)
    sm_lr = (
        F.max_pool2d(sky_mask.float()[None, None], kernel_size=ds, stride=ds).squeeze(0).squeeze(0) > 0.5
        if ds > 1
        else sky_mask
    )
    sm_np = sm_lr.detach().cpu().numpy()
    # Tile 2x horizontally to capture circular wrap across x=0 <-> x=sw-1 cleanly
    tiled = np.concatenate((sm_np, sm_np), axis=1)
    lbl, n_comp = cc_label(tiled)
    if n_comp == 0:
        return sky_mask

    # Map each component id to its unique pixel count inside one period [0..sw)
    lbl_left = lbl[:, :sw]
    lbl_right = lbl[:, sw:]
    # Union ids that touch across the wrap seam (column sw-1 <-> column sw)
    parent = np.arange(n_comp + 1, dtype=np.int32)

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    seam_a = lbl[:, sw - 1]
    seam_b = lbl[:, sw]
    for a, b in zip(seam_a, seam_b, strict=False):
        if a > 0 and b > 0:
            ra, rb = _find(int(a)), _find(int(b))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    # Also equate duplicate copies of wrapped components via left vs right half
    both_m = (lbl_left > 0) & (lbl_right > 0)
    if np.any(both_m):
        for a, b in np.unique(np.stack((lbl_left[both_m], lbl_right[both_m]), axis=-1), axis=0):
            ra, rb = _find(int(a)), _find(int(b))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    # Flatten union-find on lbl_left
    lut = np.array([_find(i) for i in range(n_comp + 1)], dtype=np.int32)
    comp = lut[lbl_left]
    unique_ids, counts = np.unique(comp, return_counts=True)
    min_px = max(4, int(round(min_area_frac * sh * sw)))
    zenith_ids = set(np.unique(comp[0, :]).tolist())

    drop_mask = np.zeros_like(sm_np, dtype=bool)
    for cid, cnt in zip(unique_ids, counts, strict=False):
        if cid == 0 or cid in zenith_ids:
            continue
        if cnt < min_px:
            # Verify component actually has finite geometry above it (inside a cave/canopy)
            ys = np.where(comp == cid)[0]
            y_min = int(ys.min())
            if y_min > 2:
                drop_mask |= comp == cid

    if not np.any(drop_mask):
        return sky_mask

    drop_t = torch.from_numpy(drop_mask).to(device=sky_mask.device, dtype=torch.float32)
    if ds > 1:
        drop_hr = F.interpolate(drop_t[None, None], size=(mh, mw), mode="nearest").squeeze(0).squeeze(0) > 0.5
    else:
        drop_hr = drop_t > 0.5
    return sky_mask & (~drop_hr)


def _solve_circular_poisson_single_level(
    init_log_d: torch.Tensor,  # [H, W]
    gx_target: torch.Tensor,  # [H, W]
    gy_target: torch.Tensor,  # [H-1, W]
    valid_mask: torch.Tensor,  # [H, W] bool
    *,
    anchor_weight: float = 5e-4,
    num_iters: int = 40,
    x0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve sky-masked circular log-distance Poisson system on GPU via Conjugate Gradient.

    Masks finite-difference edges strictly to valid-to-valid transitions so `sky_mask`
    (`far_log`) is completely decoupled from finite mountain ridges and treetops!
    """
    w_valid = valid_mask.to(torch.float32)
    ok_x = (valid_mask & torch.roll(valid_mask, shifts=-1, dims=1)).to(torch.float32)
    ok_y = (valid_mask[:-1, :] & valid_mask[1:, :]).to(torch.float32)

    def _apply_div(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
        div_x = torch.roll(px, shifts=1, dims=1) - px
        div_y = torch.zeros_like(px)
        div_y[:-1, :] -= py
        div_y[1:, :] += py
        return div_x + div_y

    def _apply_A(u: torch.Tensor) -> torch.Tensor:
        dx = (torch.roll(u, shifts=-1, dims=1) - u) * ok_x
        dy = (u[1:, :] - u[:-1, :]) * ok_y
        lap = _apply_div(dx, dy)
        return lap + anchor_weight * w_valid * u

    b = _apply_div(gx_target * ok_x, gy_target * ok_y) + anchor_weight * w_valid * init_log_d

    x = (init_log_d if x0 is None else x0).clone()
    r = b - _apply_A(x)
    p = r.clone()
    rs_old = float((r * r).sum().item())
    if rs_old < 1e-10:
        return x

    for _ in range(num_iters):
        ap = _apply_A(p)
        denom = float((p * ap).sum().item())
        if denom < 1e-12:
            break
        alpha = rs_old / denom
        x.add_(p, alpha=alpha)
        r.sub_(ap, alpha=alpha)
        rs_new = float((r * r).sum().item())
        if rs_new < 1e-8 * max(1.0, rs_old):
            break
        p.mul_(rs_new / max(rs_old, 1e-12)).add_(r)
        rs_old = rs_new

    return x


def _solve_circular_poisson_gpu(
    init_log_d: torch.Tensor,  # [H, W]
    gx_target: torch.Tensor,  # [H, W] target forward x-diff: u[:, x+1] - u[:, x] (circular)
    gy_target: torch.Tensor,  # [H-1, W] target forward y-diff: u[y+1, :] - u[y, :]
    valid_mask: torch.Tensor,  # [H, W] bool
    anchor_weight: float = 5e-3,
    num_iters: int = 40,
    max_dev_log: float = 0.45,
) -> torch.Tensor:
    """3-level coarse-to-fine sky-masked circular Poisson solver on GPU (eliminates FOV seam arcs).

    Masks gradients strictly to valid-to-valid edges BEFORE pooling so sky-surrounded tree twigs
    never accumulate unbalanced gradients, and clamps output to `init_log_d ± max_dev_log`.
    """
    h, w = init_log_d.shape
    ok_x_fin = (valid_mask & torch.roll(valid_mask, shifts=-1, dims=1)).to(torch.float32)
    ok_y_fin = (valid_mask[:-1, :] & valid_mask[1:, :]).to(torch.float32)
    gx_clean = gx_target * ok_x_fin
    gy_clean = gy_target * ok_y_fin

    if min(h, w) < 256:
        solved = _solve_circular_poisson_single_level(
            init_log_d, gx_clean, gy_clean, valid_mask, anchor_weight=anchor_weight, num_iters=num_iters
        )
        return torch.where(
            valid_mask,
            solved.clamp(init_log_d - max_dev_log, init_log_d + max_dev_log),
            init_log_d,
        )

    # Build 3-level hierarchy: 1/4 -> 1/2 -> 1x with valid-edge-normalized gradient pooling!
    scales = [4, 2, 1]
    x_curr: torch.Tensor | None = None
    for s in scales:
        if s == 1:
            init_s, gx_s, gy_s, vm_s = init_log_d, gx_clean, gy_clean, valid_mask
            iters_s = num_iters
        else:
            vm_f = valid_mask.float()[None, None]
            v_sum = F.avg_pool2d(vm_f, kernel_size=s, stride=s).squeeze(0).squeeze(0)
            i_sum = F.avg_pool2d((init_log_d * valid_mask.float())[None, None], kernel_size=s, stride=s).squeeze(0).squeeze(0)
            vm_s = v_sum > 0.25
            init_s = torch.where(vm_s, i_sum / v_sum.clamp_min(1e-5), torch.zeros_like(i_sum))

            # Valid-edge-normalized coarse gradient pooling (prevents sky/twig boundary overshoot!)
            gx_num = F.avg_pool2d(gx_clean[None, None], kernel_size=s, stride=s).squeeze(0).squeeze(0)
            gx_den = F.avg_pool2d(ok_x_fin[None, None], kernel_size=s, stride=s).squeeze(0).squeeze(0)
            gx_s = torch.where(gx_den > 0.25, (gx_num / gx_den.clamp_min(1e-5)) * float(s), torch.zeros_like(gx_num))

            gy_pad = F.pad(gy_clean[None, None], (0, 0, 0, 1), mode="constant", value=0.0)
            oky_pad = F.pad(ok_y_fin[None, None], (0, 0, 0, 1), mode="constant", value=0.0)
            gy_num = F.avg_pool2d(gy_pad, kernel_size=s, stride=s).squeeze(0).squeeze(0)[:-1, :]
            gy_den = F.avg_pool2d(oky_pad, kernel_size=s, stride=s).squeeze(0).squeeze(0)[:-1, :]
            gy_s = torch.where(gy_den > 0.25, (gy_num / gy_den.clamp_min(1e-5)) * float(s), torch.zeros_like(gy_num))
            iters_s = num_iters + 15

        if x_curr is not None:
            x_up = F.interpolate(x_curr[None, None], size=init_s.shape, mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
            x0 = torch.where(vm_s, x_up, init_s)
        else:
            x0 = init_s

        x_curr = _solve_circular_poisson_single_level(
            init_s,
            gx_s,
            gy_s,
            vm_s,
            anchor_weight=anchor_weight,
            num_iters=iters_s,
            x0=x0,
        )
        # Keep coarse/fine iterates tightly bounded around aligned multi-view init_s
        x_curr = torch.where(vm_s, x_curr.clamp(init_s - max_dev_log, init_s + max_dev_log), init_s)

    assert x_curr is not None
    return x_curr


class MoGe2DepthEstimator:
    """Wrapper around `microsoft/moge-2-vitl` for metric spherical 360° panorama depth."""

    name = "moge2"
    is_metric = True

    def __init__(
        self,
        config: MoGe2Config | None = None,
        *,
        device: torch.device | str = "cuda",
        moge_repo_path: str | Path | None = None,
    ) -> None:
        self.cfg = config or MoGe2Config()
        self.device = torch.device(device)
        default_repo = Path(__file__).resolve().parents[3] / "third_party" / "MoGe"
        self.moge_repo_path = Path(moge_repo_path) if moge_repo_path is not None else default_repo
        self._model: Any = None

    def load(self) -> Any:
        if self._model is not None:
            return self._model
        repo_str = str(self.moge_repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        from moge.model.v2 import MoGeModel

        model = MoGeModel.from_pretrained(self.cfg.model_id)
        model.eval()
        model = model.to(self.device)
        self._model = model
        return model

    @torch.inference_mode()
    def predict(
        self,
        erp_rgb: torch.Tensor,
        *,
        upsample_to_input: bool = False,
    ) -> DepthPrediction:
        """Estimate metric spherical radial distance from ERP RGB [3, H, W] float32 in [0, 1]."""
        if erp_rgb.ndim != 3 or erp_rgb.shape[0] != 3:
            raise ValueError(f"Expected ERP RGB [3, H, W], got {tuple(erp_rgb.shape)}")
        _, orig_h, orig_w = erp_rgb.shape

        model = self.load()
        dev = self.device
        erp_dev = erp_rgb.to(device=dev, dtype=torch.float32)

        cams = _get_moge_cameras(fov_eq_deg=self.cfg.fov_deg)
        n_views = len(cams)
        # First 8 views are level equatorial (pitch=0°); run them at high resolution (1024px, level 9)
        # for razor-sharp head/hair/hat silhouettes; remaining 6 dome views run at 640px (level 7).
        eq_count = 8
        eq_vr = self.cfg.eq_view_resolution
        dome_vr = self.cfg.dome_view_resolution

        view_radial: list[torch.Tensor] = []
        view_valid: list[torch.Tensor] = []

        def _infer_group(
            indices: list[int],
            vr: int,
            res_level: int,
            bs: int,
        ) -> None:
            group_views = [
                erp_to_tangent(
                    erp_dev,
                    yaw_rad=math.radians(cams[i][0]),
                    pitch_rad=math.radians(cams[i][1]),
                    fov_x_rad=math.radians(cams[i][2]),
                    out_h=vr,
                    out_w=vr,
                    mode="bilinear",
                )
                for i in indices
            ]
            for start in range(0, len(indices), bs):
                end = min(len(indices), start + bs)
                batch_imgs = torch.stack(group_views[start:end], dim=0)
                batch_fovs = torch.tensor(
                    [cams[indices[k]][2] for k in range(start, end)],
                    device=dev,
                    dtype=torch.float32,
                )
                out = model.infer(
                    batch_imgs,
                    fov_x=batch_fovs,
                    resolution_level=res_level,
                    apply_mask=False,
                    use_fp16=self.cfg.fp16 and dev.type == "cuda",
                )
                z_depth = out["depth"].to(torch.float32)
                mask_bin = out["mask"].to(torch.bool)
                for bi, k in enumerate(range(start, end)):
                    cam_idx = indices[k]
                    fov_rad = math.radians(cams[cam_idx][2])
                    # Mandatory explicit z -> r conversion (PLAN.md §2) + NaN sanitization
                    r_dist = planar_z_to_radial_r(z_depth[bi], fov_x_rad=fov_rad)
                    v_ok = mask_bin[bi] & torch.isfinite(r_dist) & (r_dist > 0.15) & (r_dist < 250.0)
                    r_safe = torch.nan_to_num(r_dist, nan=250.0, posinf=250.0, neginf=0.15).clamp(0.15, 250.0)
                    view_radial.append(r_safe)
                    view_valid.append(v_ok)

        _infer_group(list(range(eq_count)), eq_vr, self.cfg.eq_resolution_level, self.cfg.eq_batch_size)
        _infer_group(
            list(range(eq_count, n_views)),
            dome_vr,
            self.cfg.dome_resolution_level,
            self.cfg.dome_batch_size,
        )

        # 3. Project all 14 views onto circular merge grid [mh, mw] and align inter-view scale residuals
        mh, mw = self.cfg.merge_height, self.cfg.merge_width
        erp_dirs = erp_rays(mh, mw, device=dev, dtype=torch.float32)

        proj_log_d: list[torch.Tensor] = []
        proj_w: list[torch.Tensor] = []
        proj_valid: list[torch.Tensor] = []
        proj_sky_w = torch.zeros((mh, mw), device=dev, dtype=torch.float32)
        proj_cov_w = torch.zeros((mh, mw), device=dev, dtype=torch.float32)

        for idx, (yaw_deg, pitch_deg, fov_deg) in enumerate(cams):
            grid, in_fov, weight = _project_erp_to_view(
                erp_dirs,
                math.radians(yaw_deg),
                math.radians(pitch_deg),
                math.radians(fov_deg),
            )
            log_v = torch.log(view_radial[idx])[None, None]  # [1, 1, vr, vr]
            val_v = view_valid[idx].float()[None, None]

            # Mask-normalized bilinear projection: prevents 250 m sky pixels from bleeding
            # into adjacent foreground silhouettes on 2x2 bilinear taps!
            num_v = F.grid_sample(
                log_v * val_v, grid, mode="bilinear", padding_mode="border", align_corners=False
            ).squeeze(0).squeeze(0)
            den_v = F.grid_sample(
                val_v, grid, mode="bilinear", padding_mode="border", align_corners=False
            ).squeeze(0).squeeze(0)
            sampled_val = (den_v > 0.25) & in_fov
            sampled_log = torch.where(sampled_val, num_v / den_v.clamp_min(1e-5), torch.zeros_like(num_v))

            proj_cov_w.add_(weight)
            proj_sky_w.add_(torch.where(in_fov & (~sampled_val), weight, torch.zeros_like(weight)))
            proj_log_d.append(sampled_log)
            proj_valid.append(sampled_val)
            proj_w.append(torch.where(sampled_val, weight, torch.zeros_like(weight)))

        # 4. Solve tiny 14x14 inter-view additive log-scale alignment anchored strictly to the 8 equatorial views
        A_mat = torch.zeros((n_views, n_views), device=dev, dtype=torch.float64)
        b_vec = torch.zeros((n_views,), device=dev, dtype=torch.float64)
        for i in range(n_views):
            wi = proj_w[i][::4, ::4]
            li = proj_log_d[i][::4, ::4]
            vi = proj_valid[i][::4, ::4]
            for j in range(i + 1, n_views):
                ov = vi & proj_valid[j][::4, ::4]
                if int(ov.sum().item()) < 32:
                    continue
                wij = (wi[ov] * proj_w[j][::4, ::4][ov]).to(torch.float64)
                wsum = float(wij.sum().item())
                if wsum < 1e-6:
                    continue
                # Center-weighted median log difference on overlap (suppresses extreme corner drift)
                diffs = proj_log_d[j][::4, ::4][ov] - li[ov]
                diff_ij = _weighted_median_1d(diffs, wij.to(torch.float32))
                A_mat[i, i] += wsum
                A_mat[j, j] += wsum
                A_mat[i, j] -= wsum
                A_mat[j, i] -= wsum
                b_vec[i] += wsum * diff_ij
                b_vec[j] -= wsum * diff_ij

        # Stronger ridge prior on equatorial views (0..7) than dome views (8..13), and pin zero-mean
        # strictly to equatorial views so sky/ceiling dome outliers never bias horizon metric scale!
        mean_diag = float(A_mat.diag().mean().item())
        reg_eq = max(1e-3, mean_diag * 0.08)
        reg_dome = max(1e-3, mean_diag * 0.02)
        for i in range(n_views):
            A_mat[i, i] += reg_eq if i < eq_count else reg_dome
        offsets = torch.linalg.solve(A_mat, b_vec).to(torch.float32)
        offsets = offsets - offsets[:eq_count].mean()

        # 5. Compute initial center-dominant weighted log-distance + target circular gradients
        num_log = torch.zeros((mh, mw), device=dev, dtype=torch.float32)
        den_w = torch.zeros((mh, mw), device=dev, dtype=torch.float32)
        num_gx = torch.zeros((mh, mw), device=dev, dtype=torch.float32)
        den_gx = torch.zeros((mh, mw), device=dev, dtype=torch.float32)
        num_gy = torch.zeros((mh - 1, mw), device=dev, dtype=torch.float32)
        den_gy = torch.zeros((mh - 1, mw), device=dev, dtype=torch.float32)

        for idx in range(n_views):
            ld = proj_log_d[idx] + offsets[idx]
            w_i = proj_w[idx]
            v_i = proj_valid[idx]

            num_log.add_(ld * w_i)
            den_w.add_(w_i)

            # Circular horizontal forward gradient inside valid region of view idx
            v_next_x = torch.roll(v_i, shifts=-1, dims=1)
            ok_x = v_i & v_next_x
            w_gx = torch.where(ok_x, torch.minimum(w_i, torch.roll(w_i, shifts=-1, dims=1)), torch.zeros_like(w_i))
            gx_i = torch.roll(ld, shifts=-1, dims=1) - ld
            num_gx.add_(gx_i * w_gx)
            den_gx.add_(w_gx)

            # Vertical forward gradient inside valid region of view idx
            ok_y = v_i[:-1, :] & v_i[1:, :]
            w_gy = torch.where(ok_y, torch.minimum(w_i[:-1, :], w_i[1:, :]), torch.zeros_like(w_i[:-1, :]))
            gy_i = ld[1:, :] - ld[:-1, :]
            num_gy.add_(gy_i * w_gy)
            den_gy.add_(w_gy)

        any_valid = den_w > 1e-6

        # Physics guard 1: Sky CANNOT exist below the horizon (phi < -3°)!
        # Bright cloud reflections in river/bay water (e.g. photo 221) can trigger MoGe-2's
        # sky mask below the horizon; keep them finite so Poisson smoothly fills water depth.
        v_coords = (torch.arange(mh, device=dev, dtype=torch.float32) + 0.5) / mh
        phi_deg = (0.5 - v_coords) * 180.0
        above_horizon = (phi_deg >= -3.0)[:, None]
        sky_mask = ((proj_sky_w > 0.5 * proj_cov_w.clamp_min(1e-6)) | (~any_valid)) & above_horizon

        # Physics guard 2: Pitch-black flat night sky above +8° (e.g. photo 022) has zero texture
        # and can cause an upper view to predict a finite depth rectangle; ONLY enable when the
        # upper sky hemisphere itself is genuinely nighttime (median luma < 0.08) so shaded
        # daytime pavilion roofs (e.g. photo 216) are never misclassified as night sky!
        rgb_mh = F.interpolate(
            erp_dev.unsqueeze(0),
            size=(mh, mw),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        max_rgb = rgb_mh.max(dim=0).values
        luma = 0.299 * rgb_mh[0] + 0.587 * rgb_mh[1] + 0.114 * rgb_mh[2]
        upper_sky_rows = phi_deg > 25.0
        is_night_scene = float(torch.median(luma[upper_sky_rows]).item()) < 0.08
        if is_night_scene:
            luma_mean = F.avg_pool2d(F.pad(luma[None, None], (4, 4, 4, 4), mode="replicate"), 9, 1).squeeze(0).squeeze(0)
            luma_sq = F.avg_pool2d(F.pad((luma * luma)[None, None], (4, 4, 4, 4), mode="replicate"), 9, 1).squeeze(0).squeeze(0)
            luma_std = torch.sqrt((luma_sq - luma_mean * luma_mean).clamp_min(0.0))
            dark_night_sky = ((phi_deg > 8.0)[:, None]) & (max_rgb < 0.065) & (luma_std < 0.018)
            sky_mask = sky_mask | dark_night_sky

        # Physics guard 3: Suppress tiny isolated backlit sky pockets inside caves/foliage (e.g. photo 224)
        sky_mask = _suppress_isolated_sky_pockets(sky_mask, min_area_frac=0.0015)

        # Fill invalid water-reflection / suppressed-pocket holes cleanly with circular isotropic fill
        # before Poisson solve so depth interpolates seamlessly!
        far_log = math.log(60.0)
        if bool(((~any_valid) & (~sky_mask)).any()):
            tmp_log = torch.where(any_valid, num_log / den_w.clamp_min(1e-6), torch.zeros_like(num_log))
            tmp_m = any_valid.float()
            for _ in range(80):
                log_p = torch.cat((tmp_log[:, -2:], tmp_log, tmp_log[:, :2]), dim=1)
                log_p = F.pad(log_p[None, None], (0, 0, 2, 2), mode="replicate")
                m_p = torch.cat((tmp_m[:, -2:], tmp_m, tmp_m[:, :2]), dim=1)
                m_p = F.pad(m_p[None, None], (0, 0, 2, 2), mode="replicate")
                nb_l = F.avg_pool2d(log_p, 5, 1).squeeze(0).squeeze(0)
                nb_m = F.avg_pool2d(m_p, 5, 1).squeeze(0).squeeze(0)
                fill_here = (tmp_m < 0.5) & (nb_m > 1e-4) & (~sky_mask)
                if not bool(fill_here.any()):
                    break
                tmp_log = torch.where(fill_here, nb_l / nb_m.clamp_min(1e-5), tmp_log)
                tmp_m = torch.where(fill_here, torch.ones_like(tmp_m), tmp_m)
            init_log = torch.where(tmp_m > 0.5, tmp_log, torch.full_like(num_log, far_log))
            valid_solve = (tmp_m > 0.5) & (~sky_mask)
        else:
            init_log = torch.where(any_valid, num_log / den_w.clamp_min(1e-6), torch.full_like(num_log, far_log))
            valid_solve = any_valid & (~sky_mask)
        gx_target = torch.where(den_gx > 1e-6, num_gx / den_gx.clamp_min(1e-6), torch.zeros_like(num_gx))
        gy_target = torch.where(den_gy > 1e-6, num_gy / den_gy.clamp_min(1e-6), torch.zeros_like(num_gy))

        # 6. Fast GPU 3-level multigrid sky-masked circular Poisson solve (wrap_x=True)
        merged_log = _solve_circular_poisson_gpu(
            init_log,
            gx_target,
            gy_target,
            valid_solve,
            anchor_weight=5e-3,
            num_iters=40,
            max_dev_log=0.45,
        )
        # Re-anchor exact global median log-scale strictly on finite non-sky valid pixels!
        if bool(valid_solve.any()):
            drift = torch.median((init_log - merged_log)[valid_solve])
            merged_log = merged_log + drift

        radial_lr = torch.exp(merged_log.clamp(math.log(0.15), math.log(250.0)))
        radial_lr = torch.where(sky_mask, torch.full_like(radial_lr, float("inf")), radial_lr)

        meta = {
            "merge_shape": [mh, mw],
            "num_views": n_views,
            "eq_view_resolution": eq_vr,
            "dome_view_resolution": dome_vr,
            "max_view_scale_adj_pct": round(100.0 * float((torch.exp(offsets.abs()).max().item()) - 1.0), 2),
            "sky_pct": round(100.0 * float(sky_mask.float().mean().item()), 2),
        }

        if not upsample_to_input:
            return DepthPrediction(
                radial_distance_m=radial_lr,
                raw_relative=radial_lr,
                model_name=self.name,
                scale_factor=1.0,
                is_metric=True,
                sky_mask=sky_mask,
                meta=meta,
            )

        disp_lr = torch.where(sky_mask, torch.zeros_like(radial_lr), 1.0 / radial_lr.clamp_min(0.15))
        disp_hr = F.interpolate(
            disp_lr.unsqueeze(0).unsqueeze(0),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        sky_hr = (
            F.interpolate(sky_mask.float().unsqueeze(0).unsqueeze(0), size=(orig_h, orig_w), mode="nearest")
            .squeeze(0)
            .squeeze(0)
            > 0.5
        )
        radial_hr = torch.where(
            sky_hr | (disp_hr <= 1e-4),
            torch.full_like(disp_hr, float("inf")),
            1.0 / disp_hr.clamp_min(1e-5),
        )
        return DepthPrediction(
            radial_distance_m=radial_hr,
            raw_relative=radial_hr,
            model_name=self.name,
            scale_factor=1.0,
            is_metric=True,
            sky_mask=sky_hr,
            meta=meta,
        )
