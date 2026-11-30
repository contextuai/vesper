"""
Manifest of verified upstream ggml-org/llama.cpp prebuilt ``llama-server`` binaries.

Maps ``(os_name, arch, backend)`` to archive specifications (filename, download
URL, optional SHA-256) with clean fallback to ``cpu`` (or ``metal`` on macOS
arm64) when an accelerated backend is unavailable for the target platform.
"""

from __future__ import annotations

import os
import platform
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_LLAMA_RUNTIME_TAG = "b12864"
LLAMA_CPP_RELEASES_BASE = "https://github.com/ggml-org/llama.cpp/releases/download"


def get_runtime_tag() -> str:
    """Return the pinned llama.cpp release tag (overridable via VESPER_LLAMA_RUNTIME_TAG)."""
    return (os.getenv("VESPER_LLAMA_RUNTIME_TAG") or "").strip() or DEFAULT_LLAMA_RUNTIME_TAG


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


def _normalize_backend(backend: Optional[str]) -> str:
    raw = (backend or "").strip().lower()
    if raw in ("cuda", "vulkan", "metal", "cpu"):
        return raw
    return raw or "cpu"


# Mapping of (os_name, arch, backend) -> list of (filename_template, optional sha256)
_RUNTIME_TEMPLATES: Dict[Tuple[str, str, str], List[Tuple[str, Optional[str]]]] = {
    ("darwin", "arm64", "metal"): [
        ("llama-{tag}-bin-macos-arm64.tar.gz", None),
    ],
    ("windows", "x86_64", "cuda"): [
        ("llama-{tag}-bin-win-cuda-12.4-x64.zip", None),
        ("cudart-llama-bin-win-cuda-12.4-x64.zip", None),
    ],
    ("windows", "x86_64", "vulkan"): [
        ("llama-{tag}-bin-win-vulkan-x64.zip", None),
    ],
    ("windows", "x86_64", "cpu"): [
        ("llama-{tag}-bin-win-cpu-x64.zip", None),
    ],
    ("linux", "x86_64", "vulkan"): [
        ("llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz", None),
    ],
    ("linux", "x86_64", "cuda"): [
        ("llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", None),
        ("cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", None),
    ],
    ("linux", "x86_64", "cpu"): [
        ("llama-{tag}-bin-ubuntu-x64.tar.gz", None),
    ],
}


def _build_archive_specs(
    templates: List[Tuple[str, Optional[str]]],
    tag: str,
) -> List[Dict[str, Optional[str]]]:
    specs: List[Dict[str, Optional[str]]] = []
    for tpl, sha256 in templates:
        filename = tpl.format(tag=tag)
        specs.append({
            "filename": filename,
            "url": f"{LLAMA_CPP_RELEASES_BASE}/{tag}/{filename}",
            "sha256": sha256,
        })
    return specs


def build_runtime_manifest(tag: Optional[str] = None) -> Dict[Tuple[str, str, str], List[Dict[str, Optional[str]]]]:
    """Return the full ``(os_name, arch, backend) -> [archive_spec, ...]`` map for ``tag``."""
    resolved_tag = (tag or "").strip() or get_runtime_tag()
    return {
        key: _build_archive_specs(templates, resolved_tag)
        for key, templates in _RUNTIME_TEMPLATES.items()
    }


def get_runtime_spec(
    os_name: Optional[str] = None,
    arch: Optional[str] = None,
    backend: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve runtime archive specs for ``(os_name, arch, backend)``.

    Falls back cleanly to ``cpu`` if ``cuda`` or ``vulkan`` has no entry for
    that OS/arch (and on ``darwin/arm64``, falls back to ``metal`` if ``cpu``
    is requested since the macOS arm64 binary supports both).
    Returns ``None`` if the OS/arch pair has no prebuilt runtime.
    """
    norm_os = _normalize_os(os_name)
    norm_arch = _normalize_arch(arch)
    req_backend = _normalize_backend(backend)
    tag = get_runtime_tag()

    resolved_backend = req_backend
    templates = _RUNTIME_TEMPLATES.get((norm_os, norm_arch, req_backend))

    if templates is None and req_backend in ("cuda", "vulkan", "metal"):
        templates = _RUNTIME_TEMPLATES.get((norm_os, norm_arch, "cpu"))
        if templates is not None:
            resolved_backend = "cpu"

    if templates is None and norm_os == "darwin" and norm_arch == "arm64":
        templates = _RUNTIME_TEMPLATES.get(("darwin", "arm64", "metal"))
        if templates is not None:
            resolved_backend = "metal"

    if templates is None:
        return None

    return {
        "tag": tag,
        "os": norm_os,
        "arch": norm_arch,
        "requested_backend": req_backend,
        "backend": resolved_backend,
        "fallback_to_cpu": resolved_backend == "cpu" and req_backend != "cpu",
        "archives": _build_archive_specs(templates, tag),
    }
