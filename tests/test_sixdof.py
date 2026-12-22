"""CPU-only unit tests for Option 1 2-layer 6DoF LDI builder, exporter, and local WebXR server."""

from __future__ import annotations

import json
import ssl
import threading
from pathlib import Path
from urllib.request import HTTPSHandler, ProxyHandler, build_opener

import numpy as np
import torch
from PIL import Image

from vr360.sixdof.builder import build_sixdof_ldi, inpaint_sixdof_background
from vr360.sixdof.config import SixDoFConfig
from vr360.sixdof.export import (
    decode_u16_log_depth,
    encode_u16_log_depth,
    export_sixdof_scene,
    write_gallery_manifest,
)
from vr360.sixdof.server import create_sixdof_server


def test_u16_log_depth_roundtrip_accuracy() -> None:
    """uint16 normalized log-depth encodes 0.45 m .. 60 m with <0.05% relative error everywhere."""
    d = torch.tensor([[0.45, 1.0, 2.5, 8.0, 25.0, 60.0]], dtype=torch.float32)
    q, log_min, log_max = encode_u16_log_depth(d, min_depth_m=0.45, sky_depth_m=60.0)
    assert q.dtype == np.dtype("<u2")
    rec = decode_u16_log_depth(q, log_min=log_min, log_max=log_max)
    rel_err = np.abs(rec - d.numpy()) / d.numpy()
    assert float(rel_err.max()) < 5e-4


def test_sixdof_2d_isotropic_band_wrap_seam_skirt_and_floor_merge() -> None:
    """Verify 2D horizontal+vertical parallax band across +-180° seam, extended skirt, and soft floor merge."""
    h, w = 256, 512
    cfg = SixDoFConfig(
        tex_width=w,
        tex_height=h,
        fg_mesh_width=256,
        fg_mesh_height=128,
        bg_mesh_width=128,
        bg_mesh_height=64,
        head_box_m=0.25,
        skirt_cells=2,
    )

    # Synthetic scene on CPU:
    # - 12 m blue background wall everywhere
    # - Foreground red person standing straddling the +-180° wrap seam (x < 24 or x >= w - 24, y in 60..190) at 1.4 m
    # - Smooth continuous ramp at y >= 190 (slanted floor without cliff)
    rgb = torch.zeros((3, h, w), dtype=torch.float32)
    rgb[2] = 0.85  # blue BG

    radial = torch.full((h, w), 12.0, dtype=torch.float32)
    # Slanted floor below y=190 (continuous 12m -> 2m, zero cliff)
    yy = torch.arange(h, dtype=torch.float32)[:, None].expand(h, w)
    floor_mask = yy >= 190
    floor_disp = (1.0 / 12.0) + ((yy - 190.0) / 65.0).clamp(0.0, 1.0) * (1.0 / 2.0 - 1.0 / 12.0)
    radial = torch.where(floor_mask, 1.0 / floor_disp, radial)

    # Foreground subject straddling +-180° wrap seam at 1.4 m
    xx = torch.arange(w, dtype=torch.float32)[None, :].expand(h, w)
    fg_person = (yy >= 70) & (yy < 190) & ((xx < 22) | (xx >= w - 22))
    radial = torch.where(fg_person, torch.full_like(radial, 1.4), radial)
    rgb[0, fg_person] = 0.90
    rgb[2, fg_person] = 0.10

    scene = build_sixdof_ldi(rgb, radial, config=cfg)
    scene, stats = inpaint_sixdof_background(scene, mode="fast")

    assert stats["mode"] == "fast"
    assert scene.fg_mesh_radial_m.shape == (128, 256)
    assert scene.bg_mesh_radial_m.shape == (64, 128)
    assert torch.isfinite(scene.fg_mesh_radial_m).all()
    assert torch.isfinite(scene.bg_mesh_radial_m).all()

    # 1. Background depth behind the foreground person (including wrap seam x=0 and top-of-head y=72)
    # must extrapolate cleanly to ~12 m (NOT stay stuck at 1.4 m)!
    bg_behind_head = float(scene.bg_radial_hr[74:120, 0:10].mean().item())
    assert bg_behind_head > 8.0, f"Background depth failed to extrapolate behind wrap-seam head: {bg_behind_head:.2f}m"

    # 2. Fast background inpainting behind the red person must be blue (no foreground red bleed!)
    bg_red = float(scene.bg_rgb[0, 80:160, 0:12].mean().item())
    bg_blue = float(scene.bg_rgb[2, 80:160, 0:12].mean().item())
    assert bg_blue > 0.70 and bg_red < 0.20, f"FG color bled into 6DoF BG: R={bg_red:.3f}, B={bg_blue:.3f}"

    # 3. Extended skirt: active foreground mesh mask must extend 2 cells past person's right edge (x=22 -> m_x=11),
    # while alpha right outside the person silhouette (even 1 px outside!) stays strictly 0.0 (ZERO fuzzy outer halo)!
    assert bool(scene.fg_mesh_mask[50, 12].item()), "Skirt did not extend outward past foreground edge"
    assert float(scene.fg_alpha[100, 22].item()) < 0.01, "Outer fuzzy halo leaked 1 px outside foreground cliff!"
    assert float(scene.fg_alpha[100, 26].item()) < 0.01, "Alpha leaked outside foreground silhouette into skirt"

    # 4. Continuous floor far away from person has ZERO Layer-0 foreground mask or false cliffs
    assert float(scene.fg_alpha[220, w // 2].item()) < 0.01


def test_export_sixdof_bundle_and_local_https_server(tmp_path: Path) -> None:
    """Verify full scene export, gallery.json generation, and local HTTPS/HTTP WebXR server responses."""
    h, w = 128, 256
    cfg = SixDoFConfig(
        tex_width=w,
        tex_height=h,
        fg_mesh_width=128,
        fg_mesh_height=64,
        bg_mesh_width=64,
        bg_mesh_height=32,
        thumb_width=128,
        thumb_height=64,
    )
    rgb = torch.full((3, h, w), 0.5, dtype=torch.float32)
    rgb[0, 30:90, 90:150] = 0.9
    radial = torch.full((h, w), 10.0, dtype=torch.float32)
    radial[30:90, 90:150] = 1.5

    scene = build_sixdof_ldi(rgb, radial, config=cfg)
    scene, _ = inpaint_sixdof_background(scene, mode="fast")

    scenes_root = tmp_path / "sixdof_out"
    scene_dir = scenes_root / "trip1" / "IMG_TEST_001"
    meta = export_sixdof_scene(
        scene,
        scene_dir,
        title="IMG_TEST_001",
        config=cfg,
        camera_meta={"make": "Arashi Vision", "model": "Insta360 X6"},
        inpaint_mode="fast",
    )
    assert meta["format"] == "vr360-sixdof-v1"
    assert (scene_dir / "fg_color.jpg").exists()
    assert (scene_dir / "bg_color.jpg").exists()
    assert (scene_dir / "fg_alpha.png").exists()
    assert (scene_dir / "fg_depth.u16").stat().st_size == 128 * 64 * 2
    assert (scene_dir / "bg_depth.u16").stat().st_size == 64 * 32 * 2
    assert (scene_dir / "fg_mask.u8").stat().st_size == 128 * 64
    assert Image.open(scene_dir / "fg_alpha.png").mode == "L"

    manifest_path = write_gallery_manifest(scenes_root)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["count"] == 1
    assert manifest["scenes"][0]["path"] == "trip1/IMG_TEST_001"

    # Spin up local self-signed HTTPS server on ephemeral port 0 and verify viewer + assets!
    httpd, info = create_sixdof_server(
        scenes_root,
        host="127.0.0.1",
        port=0,
        use_https=True,
        cert_dir=tmp_path / ".certs",
    )
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        ctx = ssl._create_unverified_context()
        opener = build_opener(ProxyHandler({}), HTTPSHandler(context=ctx))
        base = info["local_url"].rstrip("/")
        with opener.open(f"{base}/", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "gl-canvas" in html and "/app.js" in html

        with opener.open(f"{base}/app.js", timeout=5) as r:
            assert r.status == 200
            assert b"buildSphericalMesh" in r.read()

        with opener.open(f"{base}/scenes/gallery.json", timeout=5) as r:
            assert r.status == 200
            served = json.loads(r.read().decode("utf-8"))
            assert served["count"] == 1

        with opener.open(f"{base}/scenes/trip1/IMG_TEST_001/fg_depth.u16", timeout=5) as r:
            assert r.status == 200
            assert len(r.read()) == 128 * 64 * 2
    finally:
        httpd.shutdown()
        httpd.server_close()
