"""
Manifest of upstream anomalyco/opencode prebuilt ``opencode`` binaries.

Maps ``(os_name, arch)`` to release archive filenames and download URLs,
with pinned SHA-256 lookup ready for verified release digests.
"""

from __future__ import annotations

import os
import platform
from typing import Any, Dict, Optional, Tuple

DEFAULT_OPENCODE_TAG = "v1.2.15"
OPENCODE_RELEASES_BASE = "https://github.com/anomalyco/opencode/releases/download"
OPENCODE_RELEASES_API = "https://api.github.com/repos/anomalyco/opencode/releases"


def get_opencode_tag() -> str:
    """Return the pinned OpenCode release tag (overridable via VESPER_OPENCODE_TAG)."""
    return (os.getenv("VESPER_OPENCODE_TAG") or "").strip() or DEFAULT_OPENCODE_TAG


def _normalize_os(os_name: Optional[str]) -> str:
    raw = (os_name or platform.system() or "").strip().lower()
    if raw in ("win32", "windows", "win"):
        return "windows"
    if raw in ("darwin", "macos", "osx"):
        return "darwin"
    if raw in ("linux", "linux2"):
        return "linux"
    return raw


def _normalize_arch(arch: Optional[str]) -> str:
    raw = (arch or platform.machine() or "").strip().lower()
    if raw in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if raw in ("arm64", "aarch64"):
        return "arm64"
    return raw


_ARCHIVE_FILENAMES: Dict[Tuple[str, str], str] = {
    ("darwin", "arm64"): "opencode-darwin-arm64.zip",
    ("darwin", "x86_64"): "opencode-darwin-x64.zip",
    ("linux", "x86_64"): "opencode-linux-x64.tar.gz",
    ("linux", "arm64"): "opencode-linux-arm64.tar.gz",
    ("windows", "x86_64"): "opencode-windows-x64.zip",
}

# Pinned release archive SHA-256 digests keyed by (tag -> filename -> hex digest).
_KNOWN_TAG_SHA256: Dict[str, Dict[str, str]] = {}


def get_opencode_spec(
    os_name: Optional[str] = None,
    arch: Optional[str] = None,
    tag: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve OpenCode archive specification for ``(os_name, arch, tag)``.

    Returns ``None`` if the OS/architecture pair has no prebuilt archive.
    """
    norm_os = _normalize_os(os_name)
    norm_arch = _normalize_arch(arch)
    resolved_tag = (tag or "").strip() or get_opencode_tag()

    filename = _ARCHIVE_FILENAMES.get((norm_os, norm_arch))
    if filename is None:
        return None

    known_digests = _KNOWN_TAG_SHA256.get(resolved_tag, {})
    return {
        "tag": resolved_tag,
        "os": norm_os,
        "arch": norm_arch,
        "filename": filename,
        "url": f"{OPENCODE_RELEASES_BASE}/{resolved_tag}/{filename}",
        "sha256": known_digests.get(filename),
        "license": "MIT",
    }
