"""
Shared Dual-Runtime Inference Contracts & Safe Archive/Port Helpers (SPEC-35).

Defines the clean object model shared by ``LlamaRuntimeManager``,
``StrataRuntimeManager``, ``RuntimeRegistry``, and ``LocalModelService``:
- ``RuntimeKind`` & ``ComputeBackend`` enums
- ``ModelProfile``, ``RuntimeLaunchConfig``, ``RuntimeCapabilities``, ``RuntimeCompatibility``
- ``RuntimeCompatibilityError``
- ``InferenceRuntime`` abstract base class
- Shared loopback port picker, SHA-256 checksum helper, and zip-slip/tar-slip
  safe archive extraction utilities.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import tarfile
import zipfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional


class RuntimeKind(str, Enum):
    """Supported local inference runtime engines."""

    LLAMA_SERVER = "llama-server"
    STRATA = "strata"


class ComputeBackend(str, Enum):
    """Hardware compute backends."""

    CUDA = "cuda"
    METAL = "metal"
    VULKAN = "vulkan"
    ROCM = "rocm"
    CPU = "cpu"


class RuntimeCompatibilityError(ValueError):
    """Raised when a runtime cannot execute the requested model format/architecture."""

    def __init__(
        self,
        runtime_id: str,
        model_id: str,
        reason: str,
        suggested_runtime: Optional[str] = None,
    ) -> None:
        self.runtime_id = runtime_id
        self.model_id = model_id
        self.reason = reason
        self.suggested_runtime = suggested_runtime
        msg = f"Runtime '{runtime_id}' is incompatible with model '{model_id}': {reason}"
        if suggested_runtime:
            msg += f" Use '{suggested_runtime}' instead."
        super().__init__(msg)


@dataclass
class ModelProfile:
    """Normalized structural profile of a local model or pack."""

    model_id: str
    model_path: str
    architecture: str = "unknown"
    quantization: str = "Unknown"
    size_gb: float = 0.0
    context_length: int = 4096
    block_count: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    is_moe: bool = False
    has_mmproj: bool = False
    mmproj_path: Optional[str] = None
    strata_pack_dir: Optional[str] = None
    strata_config_path: Optional[str] = None
    has_mtp: bool = False
    nextn_predict_layers: int = 0
    resident_size_gb: Optional[float] = None
    lazy_ple_gb: float = 0.0
    has_lazy_ple: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_gguf_info(
        cls,
        model_id: str,
        model_path: str,
        info: Dict[str, Any],
        size_gb: float = 0.0,
        strata_config_path: Optional[str] = None,
    ) -> "ModelProfile":
        expert_count = int(info.get("expert_count") or 0)
        expert_used_count = int(info.get("expert_used_count") or 0)
        is_moe = bool(info.get("is_moe") or expert_count > 1)
        pack_dir = str(Path(strata_config_path).parent) if strata_config_path else None
        total_gb = float(info.get("total_size_gb") or 0.0) or float(size_gb or 0.0)
        raw_resident = info.get("resident_size_gb")
        resident_gb = (
            round(float(raw_resident), 3)
            if isinstance(raw_resident, (int, float)) and float(raw_resident) > 0
            else None
        )
        lazy_ple_gb = round(float(info.get("lazy_ple_gb") or 0.0), 3)
        has_lazy_ple = bool(info.get("has_lazy_ple") or lazy_ple_gb > 0)
        nextn_layers = int(info.get("nextn_predict_layers") or 0)
        has_mtp = bool(info.get("has_mtp") or nextn_layers > 0)
        return cls(
            model_id=model_id,
            model_path=model_path,
            architecture=str(info.get("architecture") or "unknown"),
            quantization=str(info.get("quantization") or "Unknown"),
            size_gb=round(total_gb, 3),
            context_length=int(info.get("context_length") or 4096),
            block_count=int(info.get("block_count") or 0),
            expert_count=expert_count,
            expert_used_count=expert_used_count,
            is_moe=is_moe,
            has_mmproj=bool(info.get("has_mmproj")),
            mmproj_path=info.get("mmproj_path"),
            strata_pack_dir=pack_dir,
            strata_config_path=strata_config_path,
            has_mtp=has_mtp,
            nextn_predict_layers=nextn_layers,
            resident_size_gb=resident_gb,
            lazy_ple_gb=lazy_ple_gb,
            has_lazy_ple=has_lazy_ple,
        )


@dataclass
class RuntimeLaunchConfig:
    """Unified runtime launch parameters for local inference engines."""

    model_path: str
    model_id: Optional[str] = None
    n_ctx: int = 8192
    n_batch: int = 512
    n_ubatch: int = 512
    n_threads: int = 4
    n_threads_batch: Optional[int] = None
    n_gpu_layers: int = -1
    parallel: int = 1
    flash_attn: bool = True
    mmproj_path: Optional[str] = None
    cpu_moe: bool = False
    n_cpu_moe: Optional[int] = None
    moe_cache_mib: Optional[int] = None
    moe_cache_cpu_share: Optional[float] = None
    use_fit: bool = False
    slot_save_path: Optional[str] = None
    strata_config_path: Optional[str] = None
    spec_type: Optional[str] = None
    spec_draft_n_max: Optional[int] = None
    extra_args: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class RuntimeCapabilities:
    """Feature capabilities advertised by a runtime implementation."""

    supports_arbitrary_gguf: bool
    supports_vision_mmproj: bool
    supports_gbnf_grammar: bool
    supports_openai_tools: bool
    supports_fim_completions: bool
    supports_moe_expert_cache: bool
    supports_slot_kv_cache: bool

    def to_dict(self) -> Dict[str, bool]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeCompatibility:
    """Result of checking whether a runtime can execute a specific model."""

    runtime_id: str
    compatible: bool
    recommended: bool
    reason: str
    requires_repack: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class InferenceRuntime(ABC):
    """Abstract base class for auto-managed local inference runtime supervisors."""

    @property
    @abstractmethod
    def runtime_id(self) -> str:
        """Stable identifier (e.g. ``'llama-server'``, ``'strata'``)."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable runtime display name."""

    @property
    @abstractmethod
    def license_name(self) -> str:
        """SPDX license string for the managed binary."""

    @property
    @abstractmethod
    def capabilities(self) -> RuntimeCapabilities:
        """Static capability flags for this runtime."""

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Whether the supervised runtime process is alive and listening."""

    @property
    @abstractmethod
    def base_url(self) -> Optional[str]:
        """Loopback base URL (``http://127.0.0.1:<port>``) when running."""

    @abstractmethod
    def find_binary(self, backend: Optional[str] = None) -> Optional[Path]:
        """Locate an installed runtime executable."""

    @abstractmethod
    def is_available(self, backend: Optional[str] = None) -> bool:
        """Return True if a runnable binary is available."""

    @abstractmethod
    def get_runtime_status(self, backend: Optional[str] = None) -> Dict[str, Any]:
        """Return diagnostic/status payload for UI and API consumers."""

    @abstractmethod
    def get_recent_stderr(self) -> List[str]:
        """Return recent stderr lines captured from the subprocess."""

    @abstractmethod
    def check_model_compatibility(
        self,
        profile: ModelProfile,
        catalog_entry: Optional[Dict[str, Any]] = None,
    ) -> RuntimeCompatibility:
        """Assess whether ``profile`` can run cleanly on this runtime."""

    @abstractmethod
    def install_runtime(
        self, backend: Optional[str] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream SSE progress events while downloading/installing the binary."""

    @abstractmethod
    async def start_with_config(self, config: RuntimeLaunchConfig) -> str:
        """Launch the runtime subprocess and wait until healthy, returning ``base_url``."""

    @abstractmethod
    async def stop(self) -> None:
        """Asynchronously terminate the supervised subprocess."""

    @abstractmethod
    def stop_sync(self) -> None:
        """Synchronously terminate the supervised subprocess."""


# ---------------------------------------------------------------------------
# Shared loopback, hashing, and safe archive extraction utilities
# ---------------------------------------------------------------------------


def pick_free_port() -> int:
    """Bind an ephemeral loopback port and return the assigned port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of ``path``."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Extract a ``.zip`` archive into ``dest_dir`` with zip-slip & symlink guards."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            member_name = info.filename
            if not member_name or member_name.startswith(("/", "\\")):
                raise ValueError(f"Unsafe zip member path: {member_name!r}")
            target = (dest_resolved / member_name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Zip-slip path traversal blocked: {member_name!r}")
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValueError(f"Symlink in zip archive blocked: {member_name!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    """Extract a ``.tar*`` archive into ``dest_dir`` with tar-slip & link guards."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            name = member.name
            if not name or name.startswith(("/", "\\")):
                raise ValueError(f"Unsafe tar member path: {name!r}")
            target = (dest_resolved / name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Tar-slip path traversal blocked: {name!r}")

            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if os.name != "nt" and (member.mode & 0o111):
                        os.chmod(target, (member.mode & 0o755) | 0o100)
            elif member.issym():
                linkname = member.linkname
                if not linkname or linkname.startswith(("/", "\\")):
                    raise ValueError(f"Unsafe tar symlink target: {linkname!r}")
                link_target = (target.parent / linkname).resolve()
                if not link_target.is_relative_to(dest_resolved):
                    raise ValueError(
                        f"Tar-slip symlink traversal blocked: {name!r} -> {linkname!r}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(linkname, target)
            elif member.islnk():
                linkname = member.linkname
                if not linkname or linkname.startswith(("/", "\\")):
                    raise ValueError(f"Unsafe tar hardlink target: {linkname!r}")
                link_target = (dest_resolved / linkname).resolve()
                if not link_target.is_relative_to(dest_resolved):
                    raise ValueError(
                        f"Tar-slip hardlink traversal blocked: {name!r} -> {linkname!r}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                if link_target.exists():
                    os.link(link_target, target)
            else:
                raise ValueError(f"Unsupported special file in tar archive: {name!r}")


def safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Extract ``.zip`` or ``.tar*`` archive safely into ``dest_dir``."""
    lower = archive_path.name.lower()
    if lower.endswith(".zip"):
        safe_extract_zip(archive_path, dest_dir)
    elif lower.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
        safe_extract_tar(archive_path, dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")
