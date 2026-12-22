"""Spherical geometry, equirectangular coordinates, and tangent view projection."""

from .spherical import (
    erp_angles,
    erp_pixel_to_angles,
    erp_rays,
    erp_to_tangent,
    planar_z_to_radial_r,
    radial_r_to_planar_z,
    rotate_erp_horizon,
    sample_erp_circular,
)

__all__ = [
    "erp_angles",
    "erp_pixel_to_angles",
    "erp_rays",
    "erp_to_tangent",
    "planar_z_to_radial_r",
    "radial_r_to_planar_z",
    "rotate_erp_horizon",
    "sample_erp_circular",
]
