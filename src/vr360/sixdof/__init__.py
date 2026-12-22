"""Option 1: Fast 2-layer 6DoF 3D scene export + local Meta Quest 3 WebXR gallery."""

from vr360.sixdof.builder import (
    SixDoFSceneData,
    build_sixdof_ldi,
    inpaint_sixdof_background,
)
from vr360.sixdof.config import SixDoFConfig
from vr360.sixdof.export import (
    decode_u16_log_depth,
    encode_u16_log_depth,
    export_sixdof_scene,
    write_gallery_manifest,
)

__all__ = [
    "SixDoFConfig",
    "SixDoFSceneData",
    "build_sixdof_ldi",
    "decode_u16_log_depth",
    "encode_u16_log_depth",
    "export_sixdof_scene",
    "inpaint_sixdof_background",
    "write_gallery_manifest",
]
