"""Depth estimation protocol and shared result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import torch


@dataclass
class DepthPrediction:
    """Output of a spherical depth estimator."""

    radial_distance_m: torch.Tensor  # [H, W] float32 in meters (or +inf for sky)
    raw_relative: torch.Tensor  # [H, W] float32 raw model distance at native/merged grid
    model_name: str
    scale_factor: float
    is_metric: bool = False
    sky_mask: torch.Tensor | None = None  # [H, W] bool (True = sky / optical infinity)
    meta: dict[str, Any] = field(default_factory=dict)


class DepthEstimator(Protocol):
    """Thin protocol implemented by DA², DA360, MoGe-2, etc."""

    name: str
    is_metric: bool

    def predict(self, erp_rgb: torch.Tensor) -> DepthPrediction:
        """Estimate radial distance from ERP RGB tensor [3, H, W] float32 in [0, 1]."""
        ...
