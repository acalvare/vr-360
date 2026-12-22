"""Local HTTPS/HTTP server for the Meta Quest 3 WebXR 6DoF photo gallery.

Meta Quest Browser requires a Secure Context (HTTPS or localhost) to expose `navigator.xr`.
This server auto-generates a local self-signed TLS certificate (covering both localhost and
your PC's LAN IP) into `<project_root>/.certs/` so you can view private 6DoF photos over
home Wi-Fi with zero cloud uploads.
"""

from __future__ import annotations

import mimetypes
import socket
import ssl
import subprocess
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from vr360.sixdof.export import write_gallery_manifest

VIEWER_DIR = Path(__file__).resolve().parent / "viewer"


def detect_lan_ip() -> str:
    """Best-effort detection of the local Wi-Fi/Ethernet LAN IP address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def ensure_self_signed_cert(cert_dir: Path, lan_ip: str) -> tuple[Path, Path]:
    """Ensure a local self-signed TLS cert+key exist for localhost and `lan_ip`."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "vr360_local.crt"
    key_path = cert_dir / "vr360_local.key"
    ip_stamp = cert_dir / "vr360_local.ip"

    if cert_path.exists() and key_path.exists() and ip_stamp.exists() and ip_stamp.read_text().strip() == lan_ip:
        return cert_path, key_path

    san = f"DNS:localhost,IP:127.0.0.1,IP:{lan_ip}" if lan_ip != "127.0.0.1" else "DNS:localhost,IP:127.0.0.1"
    cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-sha256",
        "-days",
        "365",
        "-nodes",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-subj",
        "/CN=vr360-local",
        "-addext",
        f"subjectAltName={san}",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    ip_stamp.write_text(lan_ip)
    return cert_path, key_path


def _make_handler(viewer_dir: Path, scenes_dir: Path) -> type[SimpleHTTPRequestHandler]:
    viewer_root = viewer_dir.resolve()
    scenes_root = scenes_dir.resolve()

    class SixDoFGalleryHandler(SimpleHTTPRequestHandler):
        extensions_map = {
            **mimetypes.types_map,
            ".js": "application/javascript; charset=utf-8",
            ".mjs": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".html": "text/html; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".u16": "application/octet-stream",
            ".u8": "application/octet-stream",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
        }

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def translate_path(self, path: str) -> str:
            raw_path = unquote(path.split("?", 1)[0].split("#", 1)[0])
            if raw_path in ("", "/"):
                return str(viewer_root / "index.html")
            if raw_path.startswith("/scenes/"):
                rel = raw_path[len("/scenes/") :].lstrip("/")
                target = (scenes_root / rel).resolve()
                if target == scenes_root or scenes_root in target.parents:
                    return str(target)
                return str(scenes_root / "__forbidden__")
            rel = raw_path.lstrip("/")
            target = (viewer_root / rel).resolve()
            if target == viewer_root or viewer_root in target.parents:
                return str(target)
            return str(viewer_root / "__forbidden__")

        def do_GET(self) -> None:
            raw_path = unquote(self.path.split("?", 1)[0])
            if raw_path == "/scenes/gallery.json":
                write_gallery_manifest(scenes_root)
            resolved = Path(self.translate_path(self.path))
            if not resolved.exists() or resolved.is_dir():
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            super().do_GET()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return SixDoFGalleryHandler


def create_sixdof_server(
    scenes_dir: Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8443,
    use_https: bool = True,
    cert_dir: Path | None = None,
    viewer_dir: Path = VIEWER_DIR,
) -> tuple[ThreadingHTTPServer, dict[str, Any]]:
    """Create (without blocking) a configured local HTTPS/HTTP WebXR gallery server."""
    scenes_dir = scenes_dir.resolve()
    write_gallery_manifest(scenes_dir)
    lan_ip = detect_lan_ip()

    handler_cls = _make_handler(viewer_dir, scenes_dir)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    actual_port = int(httpd.server_address[1])

    scheme = "http"
    cert_info: dict[str, str] = {}
    if use_https:
        cdir = cert_dir if cert_dir is not None else (Path(__file__).resolve().parents[3] / ".certs")
        cert_path, key_path = ensure_self_signed_cert(cdir, lan_ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        scheme = "https"
        cert_info = {"cert": str(cert_path), "key": str(key_path)}

    info = {
        "scheme": scheme,
        "host": host,
        "port": actual_port,
        "lan_ip": lan_ip,
        "local_url": f"{scheme}://localhost:{actual_port}/",
        "quest_url": f"{scheme}://{lan_ip}:{actual_port}/",
        "scenes_dir": str(scenes_dir),
        **cert_info,
    }
    return httpd, info
