"""Spherical depth model wrappers: DA² (SphereViT) with 2-pass circular wrap seam fusion."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF
from einops import rearrange

from vr360.config import BaselineDepthConfig
from vr360.depth._da2_model.sphere import Sphere
from vr360.depth._da2_model.spherevit import (
    IMAGENET_DATASET_MEAN,
    IMAGENET_DATASET_STD,
    SphereViT,
)
from vr360.depth.base import DepthPrediction

DEFAULT_DA2_CONFIG: dict[str, Any] = {
    "inference": {
        "min_pixels": 580000,
        "max_pixels": 620000,
    },
    "spherevit": {
        "vit_w_esphere": {
            "input_dims": [1024, 1024, 1024, 1024],
            "hidden_dim": 512,
            "num_heads": 8,
            "expansion": 4,
            "num_layers_head": [2, 2, 2],
            "dropout": 0.0,
            "layer_scale": 0.0001,
            "out_dim": 64,
            "kernel_size": 3,
            "num_prompt_blocks": 1,
            "use_norm": False,
        },
        "sphere": {
            "width": 1092,
            "height": 546,
            "hfov": 2.0 * math.pi,
            "vfov": math.pi,
        },
    },
}


class DA2DepthEstimator:
    """Wrapper around `haodongli/DA-2` (SphereViT) native ERP spherical distance estimator.

    Enhancements over upstream:
    - Fixes upstream sphere direction scaling bug on high-res inputs
    - Extracts FP32 log-distance before q98 normalization (prevents outdoor sky dynamic-range crush)
    - Optional 2-pass 180°-rolled circular blend (`circular_two_pass=True`) eliminating
      the +-180° wrap-seam discontinuity from DA²'s reflect-padded conv head.
    """

    name = "da2"
    is_metric = False

    def __init__(
        self,
        config: BaselineDepthConfig | None = None,
        *,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = config or BaselineDepthConfig()
        self.device = torch.device(device)
        self.model_config = deepcopy(DEFAULT_DA2_CONFIG)
        self._model: SphereViT | None = None

    def load(self) -> SphereViT:
        if self._model is not None:
            return self._model
        model = SphereViT.from_pretrained(self.cfg.model_id, config=self.model_config)
        model.eval()
        model = model.to(self.device)
        self._model = model
        return model

    def _infer_log_distance(
        self,
        model: SphereViT,
        img_norm: torch.Tensor,
        sphere_dirs: torch.Tensor,
    ) -> torch.Tensor:
        _, _, infer_h, infer_w = img_norm.shape
        use_amp = self.cfg.fp16 and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            features = model.dino(img_norm)
            features = [features[i:j][-1].contiguous() for i, j in model.feature_slices]
            vwe = model.vit_w_esphere
            common_shape = features[0].shape[1:3]
            aligned = vwe.dim_aligner(features)
            dirs_flat = rearrange(sphere_dirs, "b c h w -> b (h w) c")
            vwe._vit_w_esphere.set_shapes(common_shape)
            vwe._vit_w_esphere.set_original_shapes((infer_h, infer_w))
            log_d = vwe._vit_w_esphere(features=aligned, sphere_dirs=dirs_flat)
        return log_d.to(torch.float32).clamp(-8.0, 8.0).squeeze(0).squeeze(0)  # [infer_h, infer_w]

    @torch.inference_mode()
    def predict(
        self,
        erp_rgb: torch.Tensor,
        *,
        upsample_to_input: bool = True,
    ) -> DepthPrediction:
        """Estimate spherical radial distance from ERP RGB [3, H, W] float32 in [0, 1]."""
        if erp_rgb.ndim != 3 or erp_rgb.shape[0] != 3:
            raise ValueError(f"Expected ERP RGB [3, H, W], got {tuple(erp_rgb.shape)}")
        _, orig_h, orig_w = erp_rgb.shape

        model = self.load()
        infer_h, infer_w = 546, 1092

        img_lr = F.interpolate(
            erp_rgb.to(device=self.device, dtype=torch.float32).unsqueeze(0),
            size=(infer_h, infer_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        img_norm = TF.normalize(
            img_lr,
            mean=IMAGENET_DATASET_MEAN,
            std=IMAGENET_DATASET_STD,
        )

        sphere_cfg = {
            "width": infer_w,
            "height": infer_h,
            "hfov": 2.0 * math.pi,
            "vfov": math.pi,
        }
        sphere_dirs = Sphere(config=sphere_cfg, device=self.device).get_directions(
            shape=(infer_h, infer_w)
        )

        log_d0 = self._infer_log_distance(model, img_norm, sphere_dirs)

        if self.cfg.circular_two_pass:
            # Second pass rolled by 180° puts the +-180° wrap seam dead-center with full context
            half_w = infer_w // 2
            img_rolled = torch.roll(img_norm, shifts=half_w, dims=3)
            log_d1_rolled = self._infer_log_distance(model, img_rolled, sphere_dirs)
            log_d1 = torch.roll(log_d1_rolled, shifts=-half_w, dims=1)

            # Align additive log-offset between pass 1 and pass 0 robustly on finite equatorial overlap
            v_coords = (torch.arange(infer_h, device=self.device, dtype=torch.float32) + 0.5) / infer_h
            phi_deg = (0.5 - v_coords) * 180.0
            eq_rows = (phi_deg >= -50.0) & (phi_deg <= 20.0)
            offset = torch.median((log_d0 - log_d1)[eq_rows])
            log_d1_aligned = log_d1 + offset

            # Smooth C^inf cosine^2 blend: weight=1 for pass 0 at theta=0°, weight=1 for pass 1 at +-180°
            u_coords = (torch.arange(infer_w, device=self.device, dtype=torch.float32) + 0.5) / infer_w
            theta = (u_coords - 0.5) * (2.0 * math.pi)
            w0 = (0.5 * (1.0 + torch.cos(theta)))[None, :]  # 1 at center (theta=0), 0 at seam (+-pi)
            log_d = w0 * log_d0 + (1.0 - w0) * log_d1_aligned
        else:
            log_d = log_d0

        # Anchor median of lower-equatorial band (-50°..+10°) to m0_median_distance_m
        v_coords = (torch.arange(infer_h, device=self.device, dtype=torch.float32) + 0.5) / infer_h
        phi_deg = (0.5 - v_coords) * 180.0
        band_rows = (phi_deg >= -50.0) & (phi_deg <= 10.0)
        ref_log_d = torch.median(log_d[band_rows, :])

        rel_lr = torch.exp((log_d - ref_log_d).clamp(-6.0, 6.0))
        scale = float(self.cfg.m0_median_distance_m)
        dist_lr = (rel_lr * scale).clamp(self.cfg.min_distance_m, 200.0)

        # Conservative sky mask for DA²: upper hemisphere regions at very large relative distance
        sky_lr = (phi_deg[:, None] > 2.0) & (dist_lr > 55.0)

        if not upsample_to_input:
            return DepthPrediction(
                radial_distance_m=dist_lr,
                raw_relative=rel_lr,
                model_name=self.name,
                scale_factor=scale,
                is_metric=False,
                sky_mask=sky_lr,
                meta={"infer_shape": [infer_h, infer_w], "circular_two_pass": self.cfg.circular_two_pass},
            )

        inv_lr = 1.0 / dist_lr.unsqueeze(0).unsqueeze(0)
        inv_hr = F.interpolate(
            inv_lr,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        radial_m = (1.0 / inv_hr.clamp_min(1e-5)).squeeze(0).squeeze(0).clamp_min(self.cfg.min_distance_m)
        raw_hr = radial_m / scale

        return DepthPrediction(
            radial_distance_m=radial_m,
            raw_relative=raw_hr,
            model_name=self.name,
            scale_factor=scale,
            is_metric=False,
            sky_mask=(
                F.interpolate(sky_lr.float().unsqueeze(0).unsqueeze(0), size=(orig_h, orig_w), mode="nearest")
                .squeeze(0)
                .squeeze(0)
                > 0.5
            ),
            meta={"infer_shape": [infer_h, infer_w], "circular_two_pass": self.cfg.circular_two_pass},
        )
