"""
Manifest & GitHub Release Asset Resolver for ``Strata`` (MoE Turbo Runtime).

Resolves platform/architecture/backend asset matching tokens for
``Niko1221/Strata`` (MIT license) and selects the best matching release asset
from GitHub Releases API payloads.
"""

from __future__ import annotations

import os
import platform
from typing import Any, Dict, Iterable, List, Optional, Tuple

DEFAULT_STRATA_RUNTIME_TAG = "latest"
STRATA_GITHUB_REPO = "Niko1221/Strata"
STRATA_RELEASES_API = f"https://api.github.com/repos/{STRATA_GITHUB_REPO}/releases"

_SKIP_EXTENSIONS = (
    ".sha256",
    ".sha256sum",
    ".sha512",
    ".sig",
    ".asc",
    ".txt",
    ".md",
    ".json",
    ".dsym",
    ".dmg",
    ".appimage",
    ".pkg",
    ".msi",
    ".sh",
    ".ps1",
)

_SKIP_NAME_PATTERNS = (
    "-setup.exe",
    "setup.exe",
    ".app.tar.gz",
    "strata-q4-lite",
    "strata-feed",
)

_ARCHIVE_EXTENSIONS = (".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar", ".zip")


def get_strata_runtime_tag() -> str:
    """Return the pinned Strata release tag (overridable via ``VESPER_STRATA_RUNTIME_TAG``)."""
    return (os.getenv("VESPER_STRATA_RUNTIME_TAG") or "").strip() or DEFAULT_STRATA_RUNTIME_TAG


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


def _normalize_backend(backend: Optional[str], norm_os: str, norm_arch: str) -> str:
    raw = (backend or "").strip().lower()
    if raw in ("cuda", "vulkan", "metal", "rocm", "cpu"):
        return raw
    if norm_os == "darwin" and norm_arch == "arm64":
        return "metal"
    return raw or "cpu"


def _os_tokens(norm_os: str) -> Tuple[str, ...]:
    if norm_os == "windows":
        return ("windows", "win")
    if norm_os == "linux":
        return ("linux", "ubuntu")
    if norm_os == "darwin":
        return ("darwin", "macos", "osx")
    return (norm_os,) if norm_os else ()


def _arch_tokens(norm_arch: str) -> Tuple[str, ...]:
    if norm_arch == "x86_64":
        return ("x86_64", "x64", "amd64")
    if norm_arch == "arm64":
        return ("arm64", "aarch64")
    return (norm_arch,) if norm_arch else ()


def _backend_tokens(norm_backend: str) -> Tuple[str, ...]:
    if norm_backend == "cuda":
        return ("cuda",)
    if norm_backend == "vulkan":
        return ("vulkan",)
    if norm_backend == "metal":
        return ("metal",)
    if norm_backend == "rocm":
        return ("rocm",)
    return ("cpu",)


def get_strata_runtime_spec(
    os_name: Optional[str] = None,
    arch: Optional[str] = None,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Return release spec and asset-matching tokens for ``Strata``."""
    norm_os = _normalize_os(os_name)
    norm_arch = _normalize_arch(arch)
    req_backend = _normalize_backend(backend, norm_os, norm_arch)
    tag = get_strata_runtime_tag()

    # On macOS arm64, metal is the native backend if cpu wasn't explicitly forced;
    # otherwise preserve the requested backend.
    resolved_backend = req_backend
    if norm_os == "darwin" and norm_arch == "arm64" and not (backend or "").strip():
        resolved_backend = "metal"

    release_url = (
        f"{STRATA_RELEASES_API}/latest"
        if tag.lower() == "latest"
        else f"{STRATA_RELEASES_API}/tags/{tag}"
    )

    return {
        "repo": STRATA_GITHUB_REPO,
        "releases_api": STRATA_RELEASES_API,
        "release_url": release_url,
        "license": "MIT",
        "os": norm_os,
        "arch": norm_arch,
        "requested_backend": req_backend,
        "backend": resolved_backend,
        "tag": tag,
        "os_tokens": list(_os_tokens(norm_os)),
        "arch_tokens": list(_arch_tokens(norm_arch)),
        "backend_tokens": list(_backend_tokens(resolved_backend)),
    }


def _contains_any(text: str, tokens: Iterable[str]) -> bool:
    return any(tok in text for tok in tokens if tok)


def select_release_asset(
    assets: List[Dict[str, Any]],
    spec: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Select the best matching release asset from GitHub release ``assets`` for ``spec``."""
    if not assets:
        return None

    target_os = str(spec.get("os") or "").lower()
    target_arch = str(spec.get("arch") or "").lower()
    target_backend = str(spec.get("backend") or "cpu").lower()

    os_tokens = tuple(t.lower() for t in (spec.get("os_tokens") or _os_tokens(target_os)))
    arch_tokens = tuple(t.lower() for t in (spec.get("arch_tokens") or _arch_tokens(target_arch)))
    backend_tokens = tuple(t.lower() for t in (spec.get("backend_tokens") or _backend_tokens(target_backend)))

    other_os_tokens = {
        tok
        for os_key in ("windows", "linux", "darwin")
        if os_key != target_os
        for tok in _os_tokens(os_key)
    }
    other_arch_tokens = {
        tok
        for arch_key in ("x86_64", "arm64")
        if arch_key != target_arch
        for tok in _arch_tokens(arch_key)
    }
    all_accel_backends = ("cuda", "vulkan", "metal", "rocm")
    conflicting_backends = tuple(
        b for b in all_accel_backends + ("cpu",) if b not in backend_tokens
    )

    best_asset: Optional[Dict[str, Any]] = None
    best_score = -1

    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "").strip()
        url = str(asset.get("browser_download_url") or asset.get("url") or "").strip()
        if not name or not url:
            continue

        low = name.lower()
        if (
            any(low.endswith(ext) for ext in _SKIP_EXTENSIONS)
            or any(pat in low for pat in _SKIP_NAME_PATTERNS)
            or "sha256" in low
            or "checksum" in low
        ):
            continue

        # Must match target OS and must not explicitly target a different OS
        if os_tokens and not _contains_any(low, os_tokens):
            continue
        if _contains_any(low, other_os_tokens):
            # Guard against "win" matching inside unrelated words? "windows"/"win" in "darwin" won't trigger
            # because darwin wasn't in other_os_tokens when target_os == "darwin", wait:
            # "win" IS a substring of "darwin"! Exclude "darwin" before checking "win".
            cleaned = low.replace("darwin", "")
            if _contains_any(cleaned, other_os_tokens):
                continue

        # Reject conflicting arch
        if _contains_any(low, other_arch_tokens):
            continue

        score = 10  # OS matched

        if arch_tokens and _contains_any(low, arch_tokens):
            score += 10
        elif target_os == "darwin" and target_arch == "arm64" and "universal" in low:
            score += 5

        if "strata-control" in low:
            # Official Strata Terminal CLI control archive (fetches matching GPU engine on demand)
            score += 25
        elif backend_tokens and _contains_any(low, backend_tokens):
            score += 20
        elif target_backend == "cpu" and not _contains_any(low, conflicting_backends):
            # Generic binary with no backend tag works as CPU build
            score += 10
        elif _contains_any(low, ("cpu",)) and not _contains_any(low, ("cuda", "vulkan", "metal", "rocm")):
            # Fallback to CPU build when requested accelerated build is unavailable
            score += 5
        elif _contains_any(low, conflicting_backends):
            # Conflicting accelerated backend (e.g. cuda asset when user asked for metal/cpu)
            continue

        if any(low.endswith(ext) for ext in _ARCHIVE_EXTENSIONS):
            score += 2
        elif target_os == "windows" and low.endswith(".exe"):
            score += 2

        if score > best_score:
            best_score = score
            best_asset = asset

    return best_asset
