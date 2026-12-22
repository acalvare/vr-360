"""Spherical depth estimators, metric scale calibration, bimodal snapping, and float16 cache."""

from .base import DepthEstimator, DepthPrediction
from .cache import depth_cache_paths, load_depth_cache, save_depth_cache
from .matting import MattedDepthResult, ViTMatteRefiner
from .models import DA2DepthEstimator
from .moge2 import MoGe2DepthEstimator
from .scale import (
    CalibratedDepth,
    calibrate_metric_depth,
    combine_metric_scales,
    compute_metric_model_vote,
    enforce_circular_seam_continuity,
    estimate_ground_plane_scale,
)
from .snapping import SnappedDepthResult, snap_depth_edges

__all__ = [
    "CalibratedDepth",
    "DA2DepthEstimator",
    "DepthEstimator",
    "DepthPrediction",
    "MattedDepthResult",
    "MoGe2DepthEstimator",
    "SnappedDepthResult",
    "ViTMatteRefiner",
    "calibrate_metric_depth",
    "combine_metric_scales",
    "compute_metric_model_vote",
    "depth_cache_paths",
    "enforce_circular_seam_continuity",
    "estimate_ground_plane_scale",
    "load_depth_cache",
    "save_depth_cache",
    "snap_depth_edges",
]
