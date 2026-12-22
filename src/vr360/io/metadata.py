"""Allow-listed EXIF/ICC metadata copying and stale GPano XMP stripping via exiftool.

Follows PLAN.md §4:
- Never copies stale mono GPano XMP tags (which carry 15520x7760 dimensions and break TB viewers)
- Copies only allow-listed EXIF tags (Date/Make/Model/Camera settings/ICC, plus optional GPS)
- Supports persistent `exiftool -stay_open True` for fast batch processing
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

_DEFAULT_EXIFTOOL_CANDIDATES = (
    Path.home() / ".local" / "bin" / "exiftool",
    Path("/usr/bin/exiftool"),
    Path("/usr/local/bin/exiftool"),
)

ALLOWLIST_BASE_TAGS = (
    "DateTimeOriginal",
    "CreateDate",
    "ModifyDate",
    "Make",
    "Model",
    "Software",
    "ExposureTime",
    "FNumber",
    "ISO",
    "FocalLength",
    "FocalLengthIn35mmFormat",
)


def find_exiftool(explicit_path: str | None = None) -> str:
    """Locate the exiftool executable."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return str(p)
        raise FileNotFoundError(f"Configured exiftool not found: {explicit_path}")
    which = shutil.which("exiftool")
    if which:
        return which
    for candidate in _DEFAULT_EXIFTOOL_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError("exiftool executable not found in PATH or ~/.local/bin/exiftool")


class ExifToolSession:
    """Persistent `exiftool -stay_open True` subprocess wrapper."""

    _SENTINEL = "{ready}"

    def __init__(self, exiftool_path: str | None = None) -> None:
        self.exiftool_path = find_exiftool(exiftool_path)
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> ExifToolSession:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [self.exiftool_path, "-stay_open", "True", "-@", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write("-stay_open\nFalse\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()
        finally:
            self._proc = None

    def execute(self, *args: str) -> str:
        """Run one exiftool command inside the persistent session and return stdout."""
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        cmd = "\n".join(args) + "\n-execute\n"
        self._proc.stdin.write(cmd)
        self._proc.stdin.flush()

        lines: list[str] = []
        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"exiftool terminated unexpectedly: {stderr}")
            if line.strip() == self._SENTINEL:
                break
            lines.append(line)
        return "".join(lines)


def _build_copy_args(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    strip_gps: bool = False,
    output_width: int | None = None,
    output_height: int | None = None,
    preserve_original_icc: bool = False,
) -> list[str]:
    args = [
        "-overwrite_original",
        "-all=",  # Start clean so no stale GPano / XMP / orientation / non-sRGB ICC survives
        "-tagsFromFile",
        str(src_path),
    ]
    for tag in ALLOWLIST_BASE_TAGS:
        args.append(f"-{tag}")
    if preserve_original_icc:
        args.extend(["-ColorSpace", "-ICC_Profile"])
    if not strip_gps:
        args.append("-GPS:all")
    # Explicitly ensure GPano is absent, Orientation is normal, and ColorSpace matches sRGB pixels
    args.extend(
        [
            "-XMP-GPano:all=",
            "-Orientation=Horizontal (normal)",
        ]
    )
    if not preserve_original_icc:
        args.append("-ColorSpace=sRGB")
    if output_width is not None:
        args.append(f"-ExifImageWidth={int(output_width)}")
    if output_height is not None:
        args.append(f"-ExifImageHeight={int(output_height)}")
    args.append(str(dst_path))
    return args


def copy_allowlisted_metadata(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    strip_gps: bool = False,
    output_width: int | None = None,
    output_height: int | None = None,
    preserve_original_icc: bool = False,
    session: ExifToolSession | None = None,
    exiftool_path: str | None = None,
) -> str:
    """Copy allow-listed EXIF tags from src_path to dst_path while stripping GPano XMP."""
    args = _build_copy_args(
        src_path,
        dst_path,
        strip_gps=strip_gps,
        output_width=output_width,
        output_height=output_height,
        preserve_original_icc=preserve_original_icc,
    )
    if session is not None:
        return session.execute(*args)
    exe = find_exiftool(exiftool_path)
    proc = subprocess.run([exe, *args], capture_output=True, text=True, check=True)
    return proc.stdout


def read_metadata(
    path: str | Path,
    *,
    session: ExifToolSession | None = None,
    exiftool_path: str | None = None,
) -> dict[str, Any]:
    """Read metadata of an image as a flat JSON dictionary via exiftool."""
    args = ["-j", "-G1", "-s", str(path)]
    if session is not None:
        raw = session.execute(*args)
    else:
        exe = find_exiftool(exiftool_path)
        proc = subprocess.run([exe, *args], capture_output=True, text=True, check=True)
        raw = proc.stdout
    parsed = json.loads(raw)
    return parsed[0] if parsed else {}
