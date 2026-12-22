"""Image I/O, EXIF/XMP metadata handling, and diagnostic contact sheet rendering."""

from .diagnostics import (
    make_anaglyph,
    render_bakeoff_comparison,
    render_contact_sheet,
    render_gallery_overview,
)
from .images import (
    decode_erp_jpeg,
    encode_tb_jpeg,
    get_turbojpeg,
    stack_top_bottom,
)
from .metadata import (
    ExifToolSession,
    copy_allowlisted_metadata,
    find_exiftool,
    read_metadata,
)

__all__ = [
    "ExifToolSession",
    "copy_allowlisted_metadata",
    "decode_erp_jpeg",
    "encode_tb_jpeg",
    "find_exiftool",
    "get_turbojpeg",
    "make_anaglyph",
    "read_metadata",
    "render_bakeoff_comparison",
    "render_contact_sheet",
    "render_gallery_overview",
    "stack_top_bottom",
]
