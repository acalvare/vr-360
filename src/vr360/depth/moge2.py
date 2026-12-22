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


def _solve_circular_poisson_gpu(
    init_log_d: torch.Tensor,  # [H, W]
    gx_target: torch.Tensor,  # [H, W] target forward x-diff: u[:, x+1] - u[:, x] (circular)
    gy_target: torch.Tensor,  # [H-1, W] target forward y-diff: u[y+1, :] - u[y, :]
    valid_mask: torch.Tensor,  # [H, W] bool
    anchor_weight: float = 0.015,
    num_iters: int = 80,
) -> torch.Tensor:
    """Solve circular log-distance Poisson system on GPU via Conjugate Gradient.

    Minimizes:
        ||D_x u - gx_target||^2 + ||D_y u - gy_target||^2 + anchor_weight * ||u - init_log_d||^2
    with exact circular wrap in X (`wrap_x=True`) so +-180° is 100% seamless and metric scale
    is strictly anchored to `init_log_d`!
    """
    w_valid = valid_mask.to(torch.float32)

    def _apply_div(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
        # Adjoint of forward differences: (D_x^T px)[x] = px[x-1] - px[x] (Wait: D_x u = u[x+1]-u[x]
        # so <D_x u, px> = sum u[x] * (px[x-1] - px[x])).
        div_x = torch.roll(px, shifts=1, dims=1) - px
        div_y = torch.zeros_like(px)
        div_y[:-1, :] -= py
        div_y[1:, :] += py
        return div_x + div_y

    def _apply_A(u: torch.Tensor) -> torch.Tensor:
        dx = torch.roll(u, shifts=-1, dims=1) - u
        dy = u[1:, :] - u[:-1, :]
        # Laplacian term D^T D u + gentle anchor to preserve global metric scale
        lap = _apply_div(dx, dy)
        return lap + anchor_weight * w_valid * u

    # Right-hand side: D^T g + anchor_weight * w_valid * init_log_d
    b = _apply_div(gx_target, gy_target) + anchor_weight * w_valid * init_log_d

    x = init_log_d.clone()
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


class MoGe2DepthEstimator:
    """Wrapper around `microsoft/moge-2-vitl` for metric spherical 360° panorama depth."""

    name = "moge2"
    is_metric = True

    def __init__(
        self,
        config: MoGe2Config | None = None,
        *,
        device: torch.device | str = "cuda",
        moge_repo_path: str | Path = Path("/home/alexc/Workspace/vr360/third_party/MoGe"),
    ) -> None:
        self.cfg = config or MoGe2Config()
        self.device = torch.device(device)
        self.moge_repo_path = Path(moge_repo_path)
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
                    # Mandatory explicit z -> r conversion (PLAN.md §2)
                    r_dist = planar_z_to_radial_r(z_depth[bi], fov_x_rad=fov_rad)
                    v_ok = mask_bin[bi] & torch.isfinite(r_dist) & (r_dist > 0.15) & (r_dist < 250.0)
                    view_radial.append(r_dist.clamp(0.15, 250.0))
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

            sampled_log = F.grid_sample(
                log_v, grid, mode="bilinear", padding_mode="border", align_corners=False
            ).squeeze(0).squeeze(0)
            sampled_val = (
                F.grid_sample(
                    val_v, grid, mode="nearest", padding_mode="border", align_corners=False
                ).squeeze(0).squeeze(0)
                > 0.5
            ) & in_fov

            proj_cov_w.add_(weight)
            proj_sky_w.add_(torch.where(in_fov & (~sampled_val), weight, torch.zeros_like(weight)))
            proj_log_d.append(sampled_log)
            proj_valid.append(sampled_val)
            proj_w.append(torch.where(sampled_val, weight, torch.zeros_like(weight)))

        # 4. Solve tiny 14x14 inter-view additive log-scale alignment (zero-mean -> preserves metric scale!)
        # Subsample every 4th pixel for fast overlap statistics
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
                # Robust median log difference on overlap
                diff_ij = float(torch.median(proj_log_d[j][::4, ::4][ov] - li[ov]).item())
                A_mat[i, i] += wsum
                A_mat[j, j] += wsum
                A_mat[i, j] -= wsum
                A_mat[j, i] -= wsum
                b_vec[i] += wsum * diff_ij
                b_vec[j] -= wsum * diff_ij

        # Ridge prior toward 0 keeps MoGe-2's native metric scale intact
        reg = max(1e-3, float(A_mat.diag().mean().item()) * 0.05)
        A_mat.diagonal().add_(reg)
        offsets = torch.linalg.solve(A_mat, b_vec).to(torch.float32)
        offsets = offsets - offsets.mean()  # Strictly zero-mean -> exact metric scale preserved!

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

        # Fill invalid water-reflection holes below horizon cleanly with circular isotropic fill
        # before Poisson solve so water surface depth interpolates seamlessly!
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
        else:
            init_log = torch.where(any_valid, num_log / den_w.clamp_min(1e-6), torch.full_like(num_log, far_log))
        gx_target = torch.where(den_gx > 1e-6, num_gx / den_gx.clamp_min(1e-6), torch.zeros_like(num_gx))
        gy_target = torch.where(den_gy > 1e-6, num_gy / den_gy.clamp_min(1e-6), torch.zeros_like(num_gy))

        # 6. Fast GPU circular Poisson solve (wrap_x=True)
        merged_log = _solve_circular_poisson_gpu(
            init_log,
            gx_target,
            gy_target,
            any_valid & (~sky_mask),
            anchor_weight=0.02,
            num_iters=80,
        )
        # Re-anchor exact global median log-scale against init_log on valid pixels (zero drift!)
        if bool(any_valid.any()):
            drift = torch.median((init_log - merged_log)[any_valid])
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
