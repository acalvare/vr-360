"""Stereoscopic ODS comfort mapping and crack-free 1D / 2-layer LDI GPU rendering."""

from .comfort import (
    comfort_angular_shift,
    compute_auto_comfort_shift,
    compute_auto_delta_max_rad,
    pole_merge_weight,
    smoothstep,
)
from .renderer import (
    RenderResult,
    render_ods_1d,
    render_ods_ldi,
)

__all__ = [
    "RenderResult",
    "comfort_angular_shift",
    "compute_auto_comfort_shift",
    "compute_auto_delta_max_rad",
    "pole_merge_weight",
    "render_ods_1d",
    "render_ods_ldi",
    "smoothstep",
]
