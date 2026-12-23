"""
Local GGUF Model Service

Provides inference for locally-downloaded GGUF models via the managed
``llama-server`` subprocess (S4) over loopback HTTP (``127.0.0.1``).
Mirrors the OllamaService interface so callers can route to local models
transparently, while supporting OpenAI chat/tools/vision/GBNF grammars and FIM
completions.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import pathlib
import re
import time
import weakref
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, AsyncIterator, Dict, List, Optional, Tuple, Union

import httpx

from services.llama_runtime_manager import LlamaRuntimeManager, llama_runtime_manager
from services.runtime_base import ModelProfile, RuntimeKind, RuntimeLaunchConfig
from services.think_tag_parser import StreamingThinkParser, parse_think_tags

logger = logging.getLogger(__name__)

_INITIAL_RUNTIME_AVAILABLE: bool = llama_runtime_manager.is_available()
LLAMA_CPP_AVAILABLE: bool = _INITIAL_RUNTIME_AVAILABLE

MODELS_DIR = os.getenv(
    "MODELS_DIR",
    os.path.join(pathlib.Path.home(), ".contextuai-solo", "models"),
)


def _is_runtime_available(runtime_manager: Optional[LlamaRuntimeManager] = None) -> bool:
    mgr = runtime_manager or llama_runtime_manager
    if mgr is llama_runtime_manager and LLAMA_CPP_AVAILABLE != _INITIAL_RUNTIME_AVAILABLE:
        return bool(LLAMA_CPP_AVAILABLE)
    return mgr.is_available()


def _supports_gpu_offload() -> bool:
    """Whether the selected llama-server runtime and host GPU support offload."""
    if not _is_runtime_available():
        return False
    try:
        from services.hardware import get_hardware_profile

        profile = get_hardware_profile()
        backend = (
            (os.getenv("VESPER_LLAMA_BACKEND") or "").strip().lower()
            or str(profile.get("recommended_backend") or "cpu").strip().lower()
        )
        return backend in ("cuda", "metal", "vulkan")
    except Exception:  # pragma: no cover - defensive
        return False


def _resolve_gpu_layers() -> int:
    """Decide ``n_gpu_layers`` from the ``LOCAL_MODEL_GPU_LAYERS`` env var.

    - ``auto`` (default): offload all layers (``-1``) when hardware + runtime
      support GPU offload (CUDA / Metal / Vulkan), otherwise CPU (``0``).
    - ``0``: force CPU — useful to benchmark CPU vs GPU on the same machine.
    - ``<int>``: offload exactly that many layers.
    """
    raw = os.getenv("LOCAL_MODEL_GPU_LAYERS", "auto").strip().lower()
    if raw not in ("", "auto"):
        try:
            return int(raw)
        except ValueError:
            logger.warning(
                "Invalid LOCAL_MODEL_GPU_LAYERS=%r — falling back to auto", raw
            )
    return -1 if _supports_gpu_offload() else 0


class LocalModelService:
    """Service for running local models via managed ``llama-server`` or ``strata``."""

    def __init__(
        self,
        runtime_manager: Optional[LlamaRuntimeManager] = None,
        runtime_registry: Optional[Any] = None,
    ) -> None:
        self._runtime_manager: Any = runtime_manager or llama_runtime_manager
        if runtime_registry is not None:
            self._runtime_registry: Optional[Any] = runtime_registry
        elif runtime_manager is not None:
            self._runtime_registry = None
        else:
            from services.runtime_registry import runtime_registry as default_registry

            self._runtime_registry = default_registry

        self._active_runtime: Any = self._runtime_manager
        self._active_runtime_id: Optional[str] = None
        self._loaded_model_path: Optional[str] = None
        self._loaded_model_id: Optional[str] = None
        self._loaded_n_ctx: Optional[int] = None
        self._loaded_n_gpu_layers: Optional[int] = None
        self._loaded_mmproj_path: Optional[str] = None
        self._loaded_flash_attn: Optional[bool] = None
        self._loaded_model_profile: Optional[Dict[str, Any]] = None
        self._loaded_offload_mode: Optional[str] = None
        self._load_diagnostics: Dict[str, Any] = {}
        self._benchmarks: Dict[str, Dict[str, Any]] = {}
        self._lifecycle_lock = asyncio.Lock()
        self._lifecycle_locks: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Lock
        ] = weakref.WeakKeyDictionary()
        self._interactive_active_count: int = 0
        self._foreground_coding_count: int = 0
        self._active_inferences: int = 0
        logger.info(
            "LocalModelService initialized – models dir: %s, runtime available: %s",
            MODELS_DIR,
            self.is_runtime_available(),
        )

    # ------------------------------------------------------------------
    # Detection & availability
    # ------------------------------------------------------------------

    def _get_lifecycle_lock(self) -> asyncio.Lock:
        """Return a lifecycle lock bound to the current running event loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._lifecycle_lock
        lock = self._lifecycle_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._lifecycle_locks[loop] = lock
        return lock

    @asynccontextmanager
    async def _inference_lease(self) -> AsyncIterator[None]:
        """Track an active in-flight HTTP inference request against the local runtime."""
        self._active_inferences += 1
        try:
            yield
        finally:
            self._active_inferences = max(0, self._active_inferences - 1)

    def begin_interactive(self) -> None:
        """Mark an interactive user chat generation as active so background jobs yield."""
        self._interactive_active_count += 1

    def end_interactive(self) -> None:
        """Release an active interactive chat generation slot."""
        self._interactive_active_count = max(0, self._interactive_active_count - 1)

    def is_interactive_busy(self) -> bool:
        """Return True when at least one foreground user chat turn is actively generating."""
        return self._interactive_active_count > 0

    def begin_foreground_coding(self) -> None:
        """Mark a foreground coding task as active so background automations yield."""
        self._foreground_coding_count += 1

    def end_foreground_coding(self) -> None:
        """Release an active foreground coding slot."""
        self._foreground_coding_count = max(0, self._foreground_coding_count - 1)

    def is_foreground_coding_busy(self) -> bool:
        """Return True when at least one foreground coding task is active."""
        return self._foreground_coding_count > 0

    def is_foreground_busy(self) -> bool:
        """Return True when foreground chat or coding is actively running."""
        return self.is_interactive_busy() or self.is_foreground_coding_busy()

    async def wait_for_foreground_idle(
        self,
        timeout_seconds: float,
        *,
        include_coding: bool = True,
        poll_interval: float = 0.05,
    ) -> bool:
        """Wait until foreground chat (and optionally coding) is idle or timeout expires."""

        def _is_busy() -> bool:
            return (
                self.is_foreground_busy()
                if include_coding
                else self.is_interactive_busy()
            )

        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, float(timeout_seconds))
        while _is_busy():
            remaining = deadline - loop.time()
            if remaining <= 0.0:
                return False
            await asyncio.sleep(min(poll_interval, max(0.0, remaining)))
        return True

    def is_runtime_available(self) -> bool:
        """Return True if at least one managed local runtime binary is available."""
        if _is_runtime_available(self._runtime_manager):
            return True
        if self._runtime_registry is not None:
            for rid, rt in self._runtime_registry.list_runtimes().items():
                if rid != RuntimeKind.LLAMA_SERVER.value and getattr(rt, "is_available", lambda: False)():
                    return True
        return False

    @staticmethod
    def is_local_model(model_config: Dict[str, Any]) -> bool:
        """Check if a model config targets local GGUF inference."""
        provider = (model_config.get("provider") or "").lower()
        metadata = model_config.get("model_metadata", {})
        runtime = (metadata.get("runtime") or "").lower()
        model_id = model_config.get("id") or model_config.get("_id") or ""
        return (
            provider == "local"
            or runtime in ("local", "llama-cpp", "llama-server", "strata")
            or str(model_id).startswith("local-")
            or str(model_id).startswith("local:")
        )

    # ------------------------------------------------------------------
    # Path & config resolution
    # ------------------------------------------------------------------

    def _resolve_model_path(self, model_id: str, model_config: Dict[str, Any] = None) -> str:
        """Determine the .gguf file path for the requested model."""
        metadata = (model_config or {}).get("model_metadata", {})

        # 1. Absolute path from seeder or custom import
        gguf_path = metadata.get("gguf_path")
        if gguf_path and os.path.isfile(gguf_path):
            return gguf_path

        strata_cfg = metadata.get("strata_config_path")
        if strata_cfg and os.path.isfile(strata_cfg):
            return strata_cfg

        # 2. HuggingFace filename from catalog seeder — check MODELS_DIR root
        hf_filename = metadata.get("hf_filename")
        if hf_filename:
            from services.local_model_seeder import _strip_vendor_prefix

            base_hf_filename = os.path.basename(hf_filename.replace("\\", "/"))
            stripped = _strip_vendor_prefix(base_hf_filename)
            for candidate_fn in (hf_filename, base_hf_filename, stripped):
                if not candidate_fn:
                    continue
                path = os.path.join(MODELS_DIR, candidate_fn)
                if os.path.isfile(path):
                    return path

        # 3. Legacy local_model_file — check MODELS_DIR/chat/
        local_file = metadata.get("local_model_file")
        if local_file:
            if os.path.isabs(local_file):
                path = local_file
            else:
                path = os.path.join(MODELS_DIR, "chat", local_file)
            if os.path.isfile(path):
                return path

        # 4. Direct match by model_id or stem in MODELS_DIR
        clean_id = str(model_id or "").lower()
        if clean_id.startswith("local:"):
            clean_id = clean_id[len("local:"):]
        if clean_id.startswith("custom-"):
            clean_id = clean_id[len("custom-"):]

        for search_dir in [MODELS_DIR, os.path.join(MODELS_DIR, "chat")]:
            if os.path.isdir(search_dir):
                for fname in sorted(os.listdir(search_dir)):
                    if not fname.lower().endswith(".gguf") or "mmproj" in fname.lower():
                        continue
                    stem = os.path.splitext(fname)[0].lower()
                    if clean_id and (
                        fname.lower() == clean_id
                        or stem == clean_id
                        or stem.replace(" ", "-") == clean_id
                    ):
                        return os.path.join(search_dir, fname)

        # 5. Fallback — scan both directories for any .gguf file
        for search_dir in [MODELS_DIR, os.path.join(MODELS_DIR, "chat")]:
            if os.path.isdir(search_dir):
                for fname in sorted(os.listdir(search_dir)):
                    if fname.lower().endswith(".gguf") and "mmproj" not in fname.lower():
                        return os.path.join(search_dir, fname)

        raise FileNotFoundError(
            f"No .gguf model files found in {MODELS_DIR}. "
            "Download a model from the Model Hub first."
        )

    @staticmethod
    def _find_mmproj_for_model(
        model_path: str, mmproj_filename: Optional[str] = None
    ) -> Optional[str]:
        """Find a companion mmproj projector strictly via metadata or normalized stem."""
        from services.gguf_inspector import find_matching_mmproj

        return find_matching_mmproj(model_path, mmproj_filename=mmproj_filename)

    @staticmethod
    def _compute_dynamic_n_ctx(file_size_gb: float, model_path: str = "") -> int:
        """Determine dynamic context size via model_fit_engine and LOCAL_MODEL_MAX_CTX (SPEC-15)."""
        env_override = (os.getenv("LOCAL_MODEL_MAX_CTX") or "").strip()
        if env_override:
            try:
                return max(512, int(env_override))
            except ValueError:
                pass

        try:
            from services.gguf_inspector import inspect_gguf_file
            from services.model_fit_engine import classify_model_fit

            fit_entry: Dict[str, Any] = {
                "size_gb": max(0.5, file_size_gb),
                "ram_required_gb": max(1.0, round(file_size_gb * 1.25, 1)),
                "context_window": 32768,
            }
            if model_path and os.path.isfile(model_path):
                try:
                    info = inspect_gguf_file(model_path)
                    if info.get("context_length"):
                        fit_entry["context_window"] = int(info["context_length"])
                    if float(info.get("total_size_gb") or 0.0) > 0.01:
                        fit_entry["size_gb"] = max(0.5, float(info["total_size_gb"]))
                    if float(info.get("resident_size_gb") or 0.0) > 0.01:
                        res_gb = max(0.5, float(info["resident_size_gb"]))
                        fit_entry["resident_size_gb"] = res_gb
                        fit_entry["ram_required_gb"] = max(1.0, round(res_gb * 1.25, 1))
                    if info.get("has_lazy_ple"):
                        fit_entry["has_lazy_ple"] = True
                        fit_entry["lazy_ple_gb"] = float(info.get("lazy_ple_gb") or 0.0)
                    if info.get("architecture"):
                        fit_entry["architecture"] = info["architecture"]
                except Exception:
                    pass

            fit = classify_model_fit(fit_entry)
            return int(fit.get("recommended_n_ctx") or 4096)
        except Exception:
            return 2048 if file_size_gb > 15 else 4096

    @staticmethod
    def _resolve_draft_mtp_options(
        profile: ModelProfile,
        gpu_layers: int,
    ) -> Tuple[Optional[str], Optional[int]]:
        """Decide whether to request ``--spec-type draft-mtp`` and ``--spec-draft-n-max``."""
        if int(gpu_layers) == 0:
            return None, None
        raw_parallel = (os.getenv("VESPER_LLAMA_PARALLEL") or "").strip()
        if raw_parallel:
            try:
                if max(1, int(raw_parallel)) != 1:
                    return None, None
            except ValueError:
                pass

        mode = (os.getenv("VESPER_LLAMA_DRAFT_MTP") or "auto").strip().lower()
        if mode in ("0", "false", "off", "no", "none", "disabled"):
            return None, None
        enabled = True if mode in ("1", "true", "on", "yes", "enabled") else bool(profile.has_mtp)
        if not enabled:
            return None, None

        raw_n_max = (os.getenv("VESPER_LLAMA_SPEC_DRAFT_N_MAX") or "").strip()
        n_max = 2
        if raw_n_max:
            try:
                n_max = max(1, min(8, int(raw_n_max)))
            except ValueError:
                n_max = 2
        return "draft-mtp", n_max

    @staticmethod
    def _find_matching_catalog_entry(model_path: str) -> Optional[Dict[str, Any]]:
        try:
            from services.local_model_seeder import _strip_vendor_prefix
            from services.model_catalog import LOCAL_MODEL_CATALOG

            fname_lower = os.path.basename(model_path).lower()
            stripped_fname = _strip_vendor_prefix(fname_lower)
            for entry in LOCAL_MODEL_CATALOG:
                cat_fn = os.path.basename(str(entry.get("hf_filename") or "").replace("\\", "/")).lower()
                if not cat_fn:
                    continue
                if (
                    cat_fn == fname_lower
                    or _strip_vendor_prefix(cat_fn) == stripped_fname
                    or cat_fn == stripped_fname
                ):
                    return entry
        except Exception:
            pass
        return None

    def get_loaded_n_ctx(self, fallback: int = 8192) -> int:
        """Return the active context window size of the loaded model, or ``fallback``."""
        if self._loaded_n_ctx and self._loaded_n_ctx > 0:
            return int(self._loaded_n_ctx)
        return int(fallback)

    # ------------------------------------------------------------------
    # Integrity check & subprocess lifecycle
    # ------------------------------------------------------------------

    def _verify_model_integrity(
        self, model_path: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Verify GGUF SHA-256 integrity BEFORE unloading or launching llama-server."""
        catalog_entry = self._find_matching_catalog_entry(model_path)
        verification: Optional[Dict[str, Any]] = None
        if os.path.isfile(model_path):
            from services.enterprise_policy import (
                ModelIntegrityError,
                resolve_expected_sha256,
                verify_gguf_sha256,
            )

            model_stem = os.path.splitext(os.path.basename(model_path))[0]
            expected_sha256 = resolve_expected_sha256(
                model_id=(catalog_entry["id"] if catalog_entry else model_stem),
                filename=os.path.basename(model_path),
                catalog_entry=catalog_entry,
            )
            try:
                verification = verify_gguf_sha256(model_path, expected_sha256)
            except ModelIntegrityError as exc:
                try:
                    from models.audit_models import AuditAction, AuditSeverity
                    from services.audit_service import audit_log_sync

                    audit_log_sync(
                        getattr(AuditAction, "MODEL_INTEGRITY_FAILED", "model.integrity_failed"),
                        resource_type="model",
                        resource_id=(catalog_entry["id"] if catalog_entry else model_stem),
                        details={
                            "model_path": model_path,
                            "expected_sha256": expected_sha256,
                            "reason": str(exc),
                        },
                        severity=AuditSeverity.ERROR,
                    )
                except Exception:
                    pass
                raise
        return catalog_entry, verification

    @staticmethod
    def _filter_start_kwargs(start_fn: Any, extra_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Forward only keyword arguments accepted by ``start_fn``."""
        if not extra_kwargs:
            return {}
        try:
            sig = inspect.signature(start_fn)
        except (TypeError, ValueError):
            return {}
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        return {
            k: v
            for k, v in extra_kwargs.items()
            if k in sig.parameters or accepts_var_kw
        }

    def _resolve_target_runtime(
        self,
        model_id: Optional[str],
        profile: ModelProfile,
        requested_runtime_id: Optional[str] = None,
        catalog_entry: Optional[Dict[str, Any]] = None,
        hardware_profile: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Any]:
        if self._runtime_registry is None:
            if requested_runtime_id and requested_runtime_id != RuntimeKind.LLAMA_SERVER.value:
                raise RuntimeError(
                    f"Runtime '{requested_runtime_id}' is unavailable with custom runtime_manager."
                )
            return RuntimeKind.LLAMA_SERVER.value, self._runtime_manager

        rt_id, rt, _compat = self._runtime_registry.resolve_runtime_for_model(
            model_id=model_id or profile.model_id,
            profile=profile,
            requested_runtime_id=requested_runtime_id,
            catalog_entry=catalog_entry,
            hardware_profile=hardware_profile,
        )
        # Honor custom/patched self._runtime_manager when llama-server is selected
        if (
            rt_id == RuntimeKind.LLAMA_SERVER.value
            and self._runtime_manager is not llama_runtime_manager
        ):
            rt = self._runtime_manager
        return rt_id, rt

    async def _stop_all_runtimes_unlocked(self) -> None:
        stopped_ids = set()
        if self._active_runtime is not None and getattr(self._active_runtime, "is_running", False):
            await self._active_runtime.stop()
            stopped_ids.add(id(self._active_runtime))
        if self._runtime_manager is not None and id(self._runtime_manager) not in stopped_ids:
            if getattr(self._runtime_manager, "is_running", False):
                await self._runtime_manager.stop()
                stopped_ids.add(id(self._runtime_manager))
        if self._runtime_registry is not None:
            for rt in self._runtime_registry.list_runtimes().values():
                if id(rt) not in stopped_ids and getattr(rt, "is_running", False):
                    await rt.stop()
                    stopped_ids.add(id(rt))

    def _stop_all_runtimes_sync(self) -> None:
        stopped_ids = set()
        if self._active_runtime is not None:
            self._active_runtime.stop_sync()
            stopped_ids.add(id(self._active_runtime))
        if self._runtime_manager is not None and id(self._runtime_manager) not in stopped_ids:
            self._runtime_manager.stop_sync()
            stopped_ids.add(id(self._runtime_manager))
        if self._runtime_registry is not None:
            for rt in self._runtime_registry.list_runtimes().values():
                if id(rt) not in stopped_ids:
                    rt.stop_sync()
                    stopped_ids.add(id(rt))

    def _get_running_runtime(self) -> Tuple[Optional[str], Any]:
        if self._active_runtime is not None and getattr(self._active_runtime, "is_running", False):
            rt_id = (
                self._active_runtime_id
                or getattr(self._active_runtime, "runtime_id", None)
                or RuntimeKind.LLAMA_SERVER.value
            )
            return rt_id, self._active_runtime
        if self._runtime_registry is not None:
            for rid, rt in self._runtime_registry.list_runtimes().items():
                if getattr(rt, "is_running", False):
                    return rid, rt
        if self._runtime_manager is not None and getattr(self._runtime_manager, "is_running", False):
            rt_id = getattr(self._runtime_manager, "runtime_id", None) or RuntimeKind.LLAMA_SERVER.value
            return rt_id, self._runtime_manager
        return None, self._active_runtime or self._runtime_manager

    async def _ensure_model(
        self,
        model_path: str,
        model_id: Optional[str] = None,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
        *,
        allow_model_switch_while_interactive: bool = True,
    ) -> str:
        """Verify integrity, select runtime, and start or reuse the runtime subprocess."""
        model_path = os.path.normpath(os.path.abspath(model_path))

        # Strictly FIRST: verify SHA-256 BEFORE unloading or launching any runtime
        catalog_entry, verification = await asyncio.to_thread(
            self._verify_model_integrity, model_path
        )

        hw_profile: Dict[str, Any] = {}
        try:
            from services.hardware import get_hardware_profile

            hw_profile = await asyncio.to_thread(get_hardware_profile)
        except Exception:
            hw_profile = {}

        if self._runtime_registry is not None:
            profile = self._runtime_registry.inspect_model_profile(
                model_id=model_id or os.path.splitext(os.path.basename(model_path))[0],
                model_path=model_path,
                catalog_entry=catalog_entry,
                model_config=model_config,
            )
        else:
            file_size_gb_tmp = (
                os.path.getsize(model_path) / (1024 ** 3)
                if os.path.isfile(model_path)
                else 0.0
            )
            fallback_id = model_id or os.path.splitext(os.path.basename(model_path))[0]
            profile = None
            if os.path.isfile(model_path) and model_path.lower().endswith(".gguf"):
                try:
                    from services.gguf_inspector import inspect_gguf_file

                    gguf_info = inspect_gguf_file(model_path)
                    profile = ModelProfile.from_gguf_info(
                        model_id=fallback_id,
                        model_path=model_path,
                        info=gguf_info,
                        size_gb=file_size_gb_tmp,
                    )
                except Exception:
                    profile = None
            if profile is None:
                profile = ModelProfile(
                    model_id=fallback_id,
                    model_path=model_path,
                    size_gb=round(file_size_gb_tmp, 3),
                )

        target_runtime_id, target_runtime = self._resolve_target_runtime(
            model_id=model_id,
            profile=profile,
            requested_runtime_id=runtime_id,
            catalog_entry=catalog_entry,
            hardware_profile=hw_profile or None,
        )

        # Availability check on the chosen runtime
        if target_runtime_id == RuntimeKind.LLAMA_SERVER.value and target_runtime is self._runtime_manager:
            rt_available = _is_runtime_available(self._runtime_manager)
        else:
            rt_available = bool(getattr(target_runtime, "is_available", lambda: False)())

        if not rt_available:
            raise RuntimeError(
                f"{target_runtime_id} runtime is not installed. "
                "Install it from Local Server settings or set VESPER_LLAMA_SERVER_BIN / VESPER_STRATA_BIN."
            )

        # Check if the exact same model on the exact same runtime is already running
        running_id, running_rt = self._get_running_runtime()
        if (
            running_id == target_runtime_id
            and running_rt is target_runtime
            and getattr(target_runtime, "is_running", False)
            and self._loaded_model_path == model_path
        ):
            if model_id:
                self._loaded_model_id = model_id
            return str(target_runtime.base_url)

        # Mutual exclusion: stop any running runtime (llama-server <-> strata) before loading
        if running_id is not None or self._loaded_model_path is not None:
            if not allow_model_switch_while_interactive and (
                self.is_interactive_busy() or self._active_inferences > 0
            ):
                raise RuntimeError(
                    "Interactive chat is actively using the local GPU; refusing to switch local model."
                )
            if allow_model_switch_while_interactive and self._active_inferences > 0:
                loop = asyncio.get_running_loop()
                drain_deadline = loop.time() + 5.0
                while self._active_inferences > 0:
                    remaining = drain_deadline - loop.time()
                    if remaining <= 0.0:
                        break
                    await asyncio.sleep(min(0.05, remaining))
            logger.info(
                "Unloading previous model/runtime: %s (%s)",
                self._loaded_model_path,
                running_id or self._active_runtime_id,
            )
            await self._unload_unlocked()

        logger.info("Loading model via %s from %s …", target_runtime_id, model_path)

        raw_file_gb = (
            os.path.getsize(model_path) / (1024 ** 3)
            if os.path.isfile(model_path)
            else float(profile.size_gb or 0.0)
        )
        total_size_gb = float(profile.size_gb or 0.0) or raw_file_gb
        resident_size_gb = float(profile.resident_size_gb or 0.0) or raw_file_gb
        if resident_size_gb <= 0:
            resident_size_gb = total_size_gb
        file_size_gb = total_size_gb
        n_ctx = self._compute_dynamic_n_ctx(resident_size_gb, model_path)

        cpu_info = hw_profile.get("cpu") or {}
        physical_cores = int(cpu_info.get("physical_cores") or os.cpu_count() or 4)
        logical_cores = int(cpu_info.get("logical_cores") or os.cpu_count() or physical_cores)
        n_threads = max(1, physical_cores)
        n_threads_batch = max(n_threads, logical_cores)

        n_batch = 1024 if resident_size_gb < 10 else 512
        gpu_layers = _resolve_gpu_layers()
        spec_type, spec_draft_n_max = self._resolve_draft_mtp_options(profile, gpu_layers)

        meta = (model_config or {}).get("model_metadata") or {}
        cfg_mmproj = meta.get("mmproj_path") or profile.mmproj_path
        cfg_mmproj_fn = meta.get("mmproj_filename") or (catalog_entry or {}).get("mmproj_filename")
        mmproj_path = (
            cfg_mmproj
            if (cfg_mmproj and os.path.isfile(cfg_mmproj))
            else self._find_mmproj_for_model(model_path, mmproj_filename=cfg_mmproj_fn)
        )

        offload_plan: Dict[str, Any] = {}
        try:
            from services.model_fit_engine import classify_model_fit

            fit_entry: Dict[str, Any] = {
                "size_gb": max(0.01, file_size_gb),
                "resident_size_gb": max(0.01, resident_size_gb),
                "lazy_ple_gb": float(profile.lazy_ple_gb or 0.0),
                "has_lazy_ple": bool(profile.has_lazy_ple),
                "architecture": profile.architecture,
                "context_window": n_ctx,
                "is_moe": bool(profile.is_moe),
                "expert_count": int(profile.expert_count or 0),
                "expert_used_count": int(profile.expert_used_count or 0),
                "block_count": int(profile.block_count or 0),
                "quantization": profile.quantization,
            }
            if catalog_entry:
                if catalog_entry.get("parameter_size"):
                    fit_entry["parameter_size"] = catalog_entry["parameter_size"]
                if catalog_entry.get("ram_required_gb"):
                    fit_entry["ram_required_gb"] = catalog_entry["ram_required_gb"]
            fit = classify_model_fit(fit_entry, hw_profile or None)
            offload_plan = dict(fit.get("offload_plan") or {})
        except Exception:
            offload_plan = {}

        base_url: Optional[str] = None
        first_failure_reason: Optional[str] = None
        last_err: Optional[Exception] = None
        chosen_offload_mode: str = str(offload_plan.get("mode") or ("full_gpu" if gpu_layers != 0 else "cpu"))

        if target_runtime_id == RuntimeKind.STRATA.value:
            launch_cfg = RuntimeLaunchConfig(
                model_path=model_path,
                model_id=model_id,
                n_ctx=n_ctx,
                n_batch=n_batch,
                n_threads=n_threads,
                n_threads_batch=n_threads_batch,
                n_gpu_layers=gpu_layers,
                mmproj_path=mmproj_path,
                strata_config_path=profile.strata_config_path,
            )
            base_url = await target_runtime.start_with_config(launch_cfg)
            self._loaded_n_ctx = n_ctx
            self._loaded_n_gpu_layers = gpu_layers
            self._loaded_flash_attn = True
            chosen_offload_mode = (
                "moe_hybrid_cache"
                if profile.is_moe
                else str(offload_plan.get("mode") or "strata_tiered")
            )
        else:
            block_count = int(profile.block_count or 0)
            plan_mode = str(offload_plan.get("mode") or "")
            raw_gpu_env = os.getenv("LOCAL_MODEL_GPU_LAYERS", "auto").strip().lower()
            explicit_gpu_pin = raw_gpu_env not in ("", "auto")

            # Tuple: (ctx, batch, layers, fa, cpu_moe, moe_cache_mib, moe_cache_cpu_share, offload_mode, spec_type)
            AttemptSpec = Tuple[
                int,
                int,
                int,
                bool,
                bool,
                Optional[int],
                Optional[float],
                str,
                Optional[str],
            ]
            raw_attempts: List[AttemptSpec] = []

            if gpu_layers != 0 and block_count > 0 and plan_mode == "moe_hybrid_cache":
                raw_attempts.append((
                    n_ctx,
                    n_batch,
                    gpu_layers,
                    True,
                    bool(offload_plan.get("recommended_cpu_moe", True)),
                    offload_plan.get("recommended_moe_cache_mib"),
                    offload_plan.get("recommended_moe_cache_cpu_share"),
                    "moe_hybrid_cache",
                    spec_type,
                ))
                if spec_type:
                    raw_attempts.append((
                        n_ctx,
                        n_batch,
                        gpu_layers,
                        True,
                        bool(offload_plan.get("recommended_cpu_moe", True)),
                        offload_plan.get("recommended_moe_cache_mib"),
                        offload_plan.get("recommended_moe_cache_cpu_share"),
                        "moe_hybrid_cache",
                        None,
                    ))
                rec_layers = int(offload_plan.get("recommended_gpu_layers") or 0)
                fallback_layers = rec_layers if rec_layers > 0 else max(1, block_count // 2)
                raw_attempts.append((n_ctx, n_batch, fallback_layers, True, False, None, None, "partial_gpu", None))
            elif gpu_layers != 0 and block_count > 0 and plan_mode == "partial_gpu":
                rec_layers = int(offload_plan.get("recommended_gpu_layers") or 0)
                if explicit_gpu_pin:
                    raw_attempts.append((n_ctx, n_batch, gpu_layers, True, False, None, None, "partial_gpu", spec_type))
                    if spec_type:
                        raw_attempts.append((n_ctx, n_batch, gpu_layers, True, False, None, None, "partial_gpu", None))
                    if 0 < rec_layers and rec_layers != gpu_layers:
                        raw_attempts.append((n_ctx, n_batch, rec_layers, True, False, None, None, "partial_gpu", None))
                elif rec_layers > 0:
                    raw_attempts.append((n_ctx, n_batch, rec_layers, True, False, None, None, "partial_gpu", spec_type))
                    if spec_type:
                        raw_attempts.append((n_ctx, n_batch, rec_layers, True, False, None, None, "partial_gpu", None))
                    if rec_layers > 2:
                        raw_attempts.append((n_ctx, n_batch, max(1, rec_layers // 2), True, False, None, None, "partial_gpu", None))
                else:
                    raw_attempts.append((n_ctx, n_batch, gpu_layers, True, False, None, None, "full_gpu", spec_type))
                    if spec_type:
                        raw_attempts.append((n_ctx, n_batch, gpu_layers, True, False, None, None, "full_gpu", None))
            else:
                # Preserve exact cascade (-1, True) -> (0, n_ctx, False) -> (0, 4096, False) -> (0, 512, False)
                raw_attempts.append((
                    n_ctx,
                    n_batch,
                    gpu_layers,
                    True,
                    False,
                    None,
                    None,
                    "full_gpu" if gpu_layers != 0 else "cpu",
                    spec_type,
                ))
                if spec_type and gpu_layers != 0:
                    raw_attempts.append((
                        n_ctx,
                        n_batch,
                        gpu_layers,
                        True,
                        False,
                        None,
                        None,
                        "full_gpu",
                        None,
                    ))

            if gpu_layers != 0:
                raw_attempts.append((n_ctx, n_batch, 0, False, False, None, None, "cpu", None))
            if n_ctx > 4096:
                raw_attempts.append((4096, 512, 0, False, False, None, None, "cpu", None))
            if n_ctx > 512:
                raw_attempts.append((512, 512, 0, False, False, None, None, "cpu", None))

            attempts: List[AttemptSpec] = []
            for item in raw_attempts:
                if item not in attempts:
                    attempts.append(item)

            for ctx, batch, layers, fa, use_cpu_moe, cache_mib, cpu_share, attempt_mode, use_spec in attempts:
                try:
                    optional_kwargs: Dict[str, Any] = {"n_threads_batch": n_threads_batch}
                    if use_cpu_moe:
                        optional_kwargs["cpu_moe"] = True
                    if cache_mib is not None:
                        optional_kwargs["moe_cache_mib"] = int(cache_mib)
                    if cpu_share is not None:
                        optional_kwargs["moe_cache_cpu_share"] = float(cpu_share)
                    if use_spec:
                        optional_kwargs["spec_type"] = use_spec
                        if spec_draft_n_max is not None:
                            optional_kwargs["spec_draft_n_max"] = int(spec_draft_n_max)

                    filtered_extra = self._filter_start_kwargs(target_runtime.start, optional_kwargs)
                    base_url = await target_runtime.start(
                        model_path=model_path,
                        n_ctx=ctx,
                        n_batch=batch,
                        n_threads=n_threads,
                        n_gpu_layers=layers,
                        mmproj_path=mmproj_path,
                        flash_attn=fa,
                        **filtered_extra,
                    )
                    self._loaded_n_ctx = ctx
                    self._loaded_n_gpu_layers = layers
                    self._loaded_flash_attn = fa
                    chosen_offload_mode = attempt_mode
                    break
                except Exception as exc:
                    stderr_text = "\n".join(target_runtime.get_recent_stderr())
                    combined = f"{exc}\n{stderr_text}".strip()

                    if "unknown model architecture" in combined.lower():
                        arch_match = re.search(
                            r"unknown model architecture:\s*'?([A-Za-z0-9_.-]+)'?",
                            combined,
                            re.IGNORECASE,
                        )
                        arch_name = arch_match.group(1) if arch_match else "unknown"
                        raise RuntimeError(
                            f"This model uses the '{arch_name}' architecture which is not yet "
                            "supported by the installed llama-server runtime. "
                            "Please update the runtime or try a different model."
                        ) from exc

                    if first_failure_reason is None:
                        first_failure_reason = str(exc)
                    last_err = exc
                    logger.warning(
                        "llama-server start attempt failed (n_ctx=%d, n_gpu_layers=%d, flash_attn=%s): %s — trying next config",
                        ctx,
                        layers,
                        fa,
                        combined,
                    )
            else:
                combined = f"{last_err}\n" + "\n".join(target_runtime.get_recent_stderr())
                logger.error("Failed to start llama-server for %s: %s", model_path, combined)
                low = combined.lower()
                if "failed to allocate" in low or "out of memory" in low or "oom" in low:
                    raise RuntimeError(
                        "Not enough memory to load this model. "
                        "Try closing other applications or using a smaller model."
                    ) from last_err
                raise RuntimeError(
                    "Failed to load this model in llama-server. "
                    "It may be corrupted or incompatible. Try re-downloading or using a different model."
                ) from last_err

        self._active_runtime = target_runtime
        self._active_runtime_id = target_runtime_id
        self._loaded_model_path = model_path
        if model_id:
            self._loaded_model_id = model_id
        self._loaded_mmproj_path = mmproj_path
        self._loaded_model_profile = profile.to_dict()
        self._loaded_offload_mode = chosen_offload_mode

        cpu_fallback = bool(gpu_layers != 0 and self._loaded_n_gpu_layers == 0)
        n_ctx_reduced = bool(self._loaded_n_ctx is not None and self._loaded_n_ctx < n_ctx)
        self._load_diagnostics = {
            "requested_n_ctx": n_ctx,
            "n_ctx": self._loaded_n_ctx,
            "requested_n_gpu_layers": gpu_layers,
            "n_gpu_layers": self._loaded_n_gpu_layers,
            "cpu_fallback": cpu_fallback,
            "fallback_reason": first_failure_reason if (cpu_fallback or n_ctx_reduced) else None,
            "n_ctx_reduced": n_ctx_reduced,
        }

        logger.info(
            "Model loaded via %s: %s (%.1f GB, n_ctx=%d, n_gpu_layers=%d, offload_mode=%s, mmproj=%s, url=%s)",
            target_runtime_id,
            model_path,
            file_size_gb,
            self._loaded_n_ctx,
            self._loaded_n_gpu_layers,
            chosen_offload_mode,
            bool(mmproj_path),
            base_url,
        )

        try:
            from models.audit_models import AuditAction, AuditSeverity
            from services.audit_service import audit_log_sync

            audit_log_sync(
                getattr(AuditAction, "MODEL_LOADED", "model.loaded"),
                resource_type="model",
                resource_id=(catalog_entry["id"] if catalog_entry else os.path.basename(model_path)),
                details={
                    "model_path": model_path,
                    "runtime_id": target_runtime_id,
                    "offload_mode": chosen_offload_mode,
                    "n_ctx": self._loaded_n_ctx,
                    "n_gpu_layers": self._loaded_n_gpu_layers,
                    "cpu_fallback": cpu_fallback,
                    "n_ctx_reduced": n_ctx_reduced,
                    "sha256": verification.get("sha256") if verification else None,
                    "verified": bool(verification.get("verified")) if verification else False,
                },
                severity=AuditSeverity.INFO,
            )
        except Exception:
            pass

        return str(base_url)

    async def _unload_unlocked(self) -> None:
        model_path = self._loaded_model_path
        runtime_id = self._active_runtime_id
        await self._stop_all_runtimes_unlocked()
        self._active_runtime = self._runtime_manager
        self._active_runtime_id = None
        self._loaded_model_path = None
        self._loaded_model_id = None
        self._loaded_n_ctx = None
        self._loaded_n_gpu_layers = None
        self._loaded_mmproj_path = None
        self._loaded_flash_attn = None
        self._loaded_model_profile = None
        self._loaded_offload_mode = None
        self._load_diagnostics = {}
        if model_path:
            logger.info("Model unloaded and %s stopped: %s", runtime_id or "runtime", model_path)

    async def unload_model(self) -> None:
        """Stop any running local runtime and release loaded model state."""
        async with self._get_lifecycle_lock():
            await self._unload_unlocked()

    def unload_model_sync(self) -> None:
        """Synchronous helper to stop any running local runtime and clear loaded state."""
        self._stop_all_runtimes_sync()
        self._active_runtime = self._runtime_manager
        self._active_runtime_id = None
        self._loaded_model_path = None
        self._loaded_model_id = None
        self._loaded_n_ctx = None
        self._loaded_n_gpu_layers = None
        self._loaded_mmproj_path = None
        self._loaded_flash_attn = None
        self._loaded_model_profile = None
        self._loaded_offload_mode = None
        self._load_diagnostics = {}

    async def ensure_loaded(
        self,
        model_id: str,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
        *,
        allow_model_switch_while_interactive: bool = True,
    ) -> Dict[str, Any]:
        """Ensure ``model_id`` is loaded in the resolved runtime and return current status."""
        resolved_config = model_config
        if not resolved_config:
            try:
                from services.model_catalog import get_model

                entry = get_model(model_id)
                if entry:
                    resolved_config = {
                        "model_metadata": {
                            "runtime": "llama-server",
                            "hf_filename": entry.get("hf_filename"),
                        }
                    }
            except Exception:
                pass

        model_path = self._resolve_model_path(model_id, resolved_config)
        async with self._get_lifecycle_lock():
            await self._ensure_model(
                model_path,
                model_id=model_id,
                model_config=resolved_config,
                runtime_id=runtime_id,
                allow_model_switch_while_interactive=allow_model_switch_while_interactive,
            )
        return self.get_status()

    # ------------------------------------------------------------------
    # Status / discovery
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Return information about the active runtime and currently loaded model."""
        runtime_available = self.is_runtime_available()
        gpu_supported = _supports_gpu_offload()
        running_rt_id, active_rt = self._get_running_runtime()
        is_loaded = running_rt_id is not None
        rt_for_status = active_rt or self._runtime_manager
        runtime_status = (
            rt_for_status.get_runtime_status()
            if hasattr(rt_for_status, "get_runtime_status")
            else {}
        )

        if not is_loaded:
            return {
                "loaded": False,
                "llama_cpp_available": runtime_available,
                "gpu_offload_supported": gpu_supported,
                "gpu_active": False,
                "supports_vision": False,
                "mmproj_path": None,
                "runtime_backend": runtime_status.get("backend"),
                "runtime_binary": runtime_status.get("binary_path"),
                "active_runtime_id": None,
                "active_runtime_name": None,
                "model_profile": None,
                "offload_mode": None,
                "models_dir": MODELS_DIR,
            }

        active_id = self._active_runtime_id or running_rt_id or RuntimeKind.LLAMA_SERVER.value
        default_rt_name = (
            "Strata (MoE Turbo)"
            if active_id == RuntimeKind.STRATA.value
            else "llama-server (llama.cpp)"
        )
        active_name = getattr(rt_for_status, "display_name", None) or default_rt_name
        gpu_active = (
            bool(self._loaded_n_gpu_layers)
            if self._loaded_n_gpu_layers is not None
            else bool(runtime_status.get("supports_gpu_offload"))
        )

        status: Dict[str, Any] = {
            "loaded": True,
            "model_path": self._loaded_model_path,
            "model_id": self._loaded_model_id,
            "n_ctx": self._loaded_n_ctx,
            "n_gpu_layers": self._loaded_n_gpu_layers,
            "mmproj_path": self._loaded_mmproj_path,
            "supports_vision": bool(self._loaded_mmproj_path),
            "gpu_offload_supported": gpu_supported,
            "gpu_active": gpu_active,
            "llama_cpp_available": runtime_available,
            "runtime_backend": runtime_status.get("backend"),
            "runtime_binary": runtime_status.get("binary_path"),
            "active_runtime_id": active_id,
            "active_runtime_name": active_name,
            "model_profile": self._loaded_model_profile,
            "offload_mode": self._loaded_offload_mode,
            "base_url": getattr(rt_for_status, "base_url", None),
            "models_dir": MODELS_DIR,
            "last_benchmark": self._benchmarks.get(self._loaded_model_id or ""),
        }
        if self._load_diagnostics:
            status.update(self._load_diagnostics)
        return status

    async def preload_model(
        self,
        model_id: str,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Preload ``model_id`` into the managed runtime subprocess (SPEC-09)."""
        t0 = time.monotonic()
        if runtime_id is not None:
            status = await self.ensure_loaded(
                model_id, model_config=model_config, runtime_id=runtime_id
            )
        else:
            status = await self.ensure_loaded(model_id, model_config=model_config)
        status["load_time_ms"] = int((time.monotonic() - t0) * 1000)
        return status

    @staticmethod
    def _classify_speed_label(tps: float) -> str:
        """Map decode tokens/sec to a human-friendly speed tier label."""
        if tps >= 40.0:
            return "Blazing"
        if tps >= 20.0:
            return "Fast"
        if tps >= 10.0:
            return "Comfortable"
        if tps >= 5.0:
            return "Usable"
        return "Slow"

    @staticmethod
    def _read_runtime_rss_mb(runtime: Any) -> Optional[float]:
        """Best-effort RSS memory footprint (MB) of the active runtime subprocess."""
        proc = getattr(runtime, "_proc", None)
        pid = getattr(proc, "pid", None)
        if not pid:
            return None
        status_path = pathlib.Path(f"/proc/{pid}/status")
        try:
            if status_path.is_file():
                for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            return round(int(parts[1]) / 1024.0, 1)
        except Exception:
            pass
        try:
            import psutil

            rss = psutil.Process(int(pid)).memory_info().rss
            return round(rss / (1024.0 * 1024.0), 1)
        except Exception:
            return None

    async def benchmark_model(
        self,
        model_id: str,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run a short 32-token generation benchmark on ``model_id`` and return tok/s (SPEC-15)."""
        if runtime_id is not None:
            status = await self.preload_model(
                model_id, model_config=model_config, runtime_id=runtime_id
            )
        else:
            status = await self.preload_model(model_id, model_config)
        t0 = time.monotonic()
        call_kwargs: Dict[str, Any] = {
            "prompt": "Write a one-sentence summary of local AI privacy.",
            "model_id": model_id,
            "max_tokens": 32,
            "temperature": 0.1,
            "stream": False,
            "model_config": model_config,
        }
        if runtime_id is not None:
            call_kwargs["runtime_id"] = runtime_id
        res = await self.call_model(**call_kwargs)
        elapsed_s = max(0.001, time.monotonic() - t0)
        tokens_used = res.get("tokens_used") or {}
        out_tokens = int(tokens_used.get("output_tokens") or 0)
        if out_tokens <= 0:
            content = res.get("content") or ""
            out_tokens = max(1, len(content.split()))

        timings = res.get("timings") if isinstance(res.get("timings"), dict) else {}
        engine_pred_tps = timings.get("predicted_per_second")
        if isinstance(engine_pred_tps, (int, float)) and engine_pred_tps > 0:
            tps = round(float(engine_pred_tps), 1)
            timings_source = "engine"
        else:
            tps = round(out_tokens / elapsed_s, 1)
            timings_source = "wall_clock"

        prompt_tps: Optional[float] = None
        raw_prompt_tps = timings.get("prompt_per_second")
        if isinstance(raw_prompt_tps, (int, float)) and raw_prompt_tps > 0:
            prompt_tps = round(float(raw_prompt_tps), 1)

        ttft_ms: Optional[int] = None
        raw_prompt_ms = timings.get("prompt_ms")
        if isinstance(raw_prompt_ms, (int, float)) and raw_prompt_ms >= 0:
            ttft_ms = int(round(float(raw_prompt_ms)))

        bench = {
            "model_id": model_id,
            "tokens_generated": out_tokens,
            "elapsed_ms": int(elapsed_s * 1000),
            "tokens_per_second": tps,
            "prompt_tokens_per_second": prompt_tps,
            "ttft_ms": ttft_ms,
            "words_per_second": round(tps * 0.75, 1),
            "speed_label": self._classify_speed_label(tps),
            "load_time_ms": status.get("load_time_ms"),
            "memory_rss_mb": self._read_runtime_rss_mb(self._active_runtime),
            "timings_source": timings_source,
            "n_ctx": status.get("n_ctx"),
            "gpu_active": status.get("gpu_active"),
            "active_runtime_id": status.get("active_runtime_id"),
            "active_runtime_name": status.get("active_runtime_name"),
            "model_profile": status.get("model_profile"),
            "offload_mode": status.get("offload_mode"),
        }
        self._benchmarks[model_id] = bench
        return bench

    def list_downloaded_models(self) -> List[Dict[str, Any]]:
        """Scan ``MODELS_DIR/chat/`` for .gguf files and return metadata."""
        chat_dir = os.path.join(MODELS_DIR, "chat")
        models: List[Dict[str, Any]] = []
        if not os.path.isdir(chat_dir):
            return models

        for fname in sorted(os.listdir(chat_dir)):
            if not fname.lower().endswith(".gguf"):
                continue
            full_path = os.path.join(chat_dir, fname)
            try:
                size_bytes = os.path.getsize(full_path)
            except OSError:
                size_bytes = 0
            models.append(
                {
                    "filename": fname,
                    "path": full_path,
                    "size_bytes": size_bytes,
                    "size_gb": round(size_bytes / (1024**3), 2),
                    "loaded": full_path == self._loaded_model_path,
                }
            )
        return models

    # ------------------------------------------------------------------
    # Message building (mirrors OllamaService)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_messages(
        prompt: Union[str, List[Dict[str, Any]]],
        persona_context: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        image_urls: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []

        if persona_context and persona_context.get("system_prompt"):
            messages.append({"role": "system", "content": persona_context["system_prompt"]})

        if conversation_history:
            for msg in conversation_history:
                role = msg.get("role", msg.get("message_type", "user"))
                if role == "assistant_message":
                    role = "assistant"
                elif role == "user_message":
                    role = "user"
                content = msg.get("content", "")
                if content:
                    messages.append({"role": role, "content": content})

        if image_urls:
            if isinstance(prompt, list):
                user_content: Union[str, List[Dict[str, Any]]] = list(prompt)
            else:
                user_content = [{"type": "text", "text": str(prompt or "")}]
            for url in image_urls:
                if url:
                    user_content.append({"type": "image_url", "image_url": {"url": url}})
        else:
            user_content = prompt

        messages.append({"role": "user", "content": user_content})
        return messages

    # ------------------------------------------------------------------
    # Loopback HTTP inference methods (OpenAI-compatible llama-server)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_chat_payload(
        model_id: str,
        messages: List[Dict[str, Any]],
        *,
        stream: bool,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop: Optional[Any] = None,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        grammar: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if stop is not None:
            payload["stop"] = stop
        if frequency_penalty:
            payload["frequency_penalty"] = frequency_penalty
        if presence_penalty:
            payload["presence_penalty"] = presence_penalty
        if tools is not None:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
            if grammar is not None:
                logger.debug(
                    "Omitting custom grammar because tools is present (llama-server rejects both)."
                )
        else:
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
            if grammar is not None:
                payload["grammar"] = grammar
        if response_format is not None:
            payload["response_format"] = response_format
        return payload

    @staticmethod
    def _assert_loopback_allowed(url: str) -> None:
        try:
            from services.net_guard import assert_egress_allowed

            assert_egress_allowed(url, "local_llama_server")
        except ImportError:
            pass

    async def chat_completion(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 1.0,
        stop: Optional[Any] = None,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        grammar: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a non-streaming ``/v1/chat/completions`` request on the active loopback runtime."""
        if runtime_id is not None:
            status = await self.ensure_loaded(
                model_id, model_config=model_config, runtime_id=runtime_id
            )
        else:
            status = await self.ensure_loaded(model_id, model_config=model_config)
        active_rt = self._active_runtime or self._runtime_manager
        base_url = status.get("base_url") or getattr(active_rt, "base_url", None)
        if not base_url:
            raise RuntimeError("Local inference runtime is not running")

        caps = getattr(active_rt, "capabilities", None)
        effective_grammar = grammar
        if effective_grammar is not None and caps is not None and not getattr(caps, "supports_gbnf_grammar", True):
            logger.debug("Omitting GBNF grammar because active runtime does not support it.")
            effective_grammar = None

        url = f"{base_url}/v1/chat/completions"
        self._assert_loopback_allowed(url)
        payload = self._build_chat_payload(
            model_id,
            messages,
            stream=False,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            tools=tools,
            tool_choice=tool_choice,
            grammar=effective_grammar,
            response_format=response_format,
        )

        async with self._inference_lease():
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0)) as client:
                resp = await client.post(url, json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"Local runtime error {resp.status_code}: {resp.text}")
                return resp.json()

    async def stream_chat_completion(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 1.0,
        stop: Optional[Any] = None,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        grammar: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream SSE chunks from ``/v1/chat/completions`` on the active loopback runtime."""
        if runtime_id is not None:
            status = await self.ensure_loaded(
                model_id, model_config=model_config, runtime_id=runtime_id
            )
        else:
            status = await self.ensure_loaded(model_id, model_config=model_config)
        active_rt = self._active_runtime or self._runtime_manager
        base_url = status.get("base_url") or getattr(active_rt, "base_url", None)
        if not base_url:
            raise RuntimeError("Local inference runtime is not running")

        caps = getattr(active_rt, "capabilities", None)
        effective_grammar = grammar
        if effective_grammar is not None and caps is not None and not getattr(caps, "supports_gbnf_grammar", True):
            logger.debug("Omitting GBNF grammar because active runtime does not support it.")
            effective_grammar = None

        url = f"{base_url}/v1/chat/completions"
        self._assert_loopback_allowed(url)
        payload = self._build_chat_payload(
            model_id,
            messages,
            stream=True,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            tools=tools,
            tool_choice=tool_choice,
            grammar=effective_grammar,
            response_format=response_format,
        )

        async with self._inference_lease():
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0)) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        raise RuntimeError(f"Local runtime error {resp.status_code}: {body}")
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[len("data:"):].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break
                        try:
                            yield json.loads(data_str)
                        except json.JSONDecodeError:
                            logger.debug("Skipping non-JSON SSE line from local runtime: %s", data_str)

    async def text_completion(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 1.0,
        stop: Optional[Any] = None,
        echo: bool = False,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a non-streaming ``/v1/completions`` request on the active loopback runtime."""
        if runtime_id is not None:
            status = await self.ensure_loaded(
                model_id, model_config=model_config, runtime_id=runtime_id
            )
        else:
            status = await self.ensure_loaded(model_id, model_config=model_config)
        active_rt = self._active_runtime or self._runtime_manager
        base_url = status.get("base_url") or getattr(active_rt, "base_url", None)
        if not base_url:
            raise RuntimeError("Local inference runtime is not running")

        url = f"{base_url}/v1/completions"
        self._assert_loopback_allowed(url)
        payload: Dict[str, Any] = {
            "model": model_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "echo": echo,
            "stream": False,
        }
        if stop is not None:
            payload["stop"] = stop

        async with self._inference_lease():
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0)) as client:
                resp = await client.post(url, json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"Local runtime error {resp.status_code}: {resp.text}")
                return resp.json()

    async def stream_text_completion(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 1.0,
        stop: Optional[Any] = None,
        echo: bool = False,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream SSE chunks from ``/v1/completions`` on the active loopback runtime."""
        if runtime_id is not None:
            status = await self.ensure_loaded(
                model_id, model_config=model_config, runtime_id=runtime_id
            )
        else:
            status = await self.ensure_loaded(model_id, model_config=model_config)
        active_rt = self._active_runtime or self._runtime_manager
        base_url = status.get("base_url") or getattr(active_rt, "base_url", None)
        if not base_url:
            raise RuntimeError("Local inference runtime is not running")

        url = f"{base_url}/v1/completions"
        self._assert_loopback_allowed(url)
        payload: Dict[str, Any] = {
            "model": model_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "echo": echo,
            "stream": True,
        }
        if stop is not None:
            payload["stop"] = stop

        async with self._inference_lease():
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0)) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        raise RuntimeError(f"Local runtime error {resp.status_code}: {body}")
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[len("data:"):].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break
                        try:
                            yield json.loads(data_str)
                        except json.JSONDecodeError:
                            logger.debug("Skipping non-JSON SSE line from local runtime: %s", data_str)

    async def tokenize(self, text: str) -> Optional[int]:
        """Count tokens for ``text`` via ``POST /tokenize`` if a local runtime is running."""
        _rt_id, active_rt = self._get_running_runtime()
        if _rt_id is None or not getattr(active_rt, "is_running", False):
            return None
        base_url = getattr(active_rt, "base_url", None)
        if not base_url:
            return None
        url = f"{base_url}/tokenize"
        self._assert_loopback_allowed(url)
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                resp = await client.post(url, json={"content": text})
                if resp.status_code == 200:
                    data = resp.json()
                    tokens = data.get("tokens")
                    if isinstance(tokens, list):
                        return len(tokens)
        except Exception as exc:
            logger.debug("Tokenize request failed: %s", exc)
        return None

    # ------------------------------------------------------------------
    # High-level chat adapter (mirrors OllamaService.call_model)
    # ------------------------------------------------------------------

    async def call_model(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        model_id: str,
        persona_context: Dict[str, Any] = None,
        conversation_history: List[Dict[str, Any]] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        stream: bool = False,
        model_config: Dict[str, Any] = None,
        runtime_id: Optional[str] = None,
        **kwargs,
    ) -> Union[Dict[str, Any], AsyncGenerator[Dict[str, Any], None]]:
        """Run inference on a local GGUF model.

        Signature and return shapes intentionally match ``OllamaService.call_model``.
        """
        image_urls = kwargs.get("image_urls")
        messages = self._build_messages(
            prompt, persona_context, conversation_history, image_urls=image_urls
        )

        tools = kwargs.get("tools")
        tool_choice = kwargs.get("tool_choice")
        grammar = kwargs.get("grammar")
        response_format = kwargs.get("response_format")
        stop = kwargs.get("stop")
        top_p = float(kwargs.get("top_p", 1.0))

        logger.info(
            "Local model request: model_id=%s, stream=%s, messages=%d, tools=%s, runtime_id=%s",
            model_id,
            stream,
            len(messages),
            bool(tools),
            runtime_id,
        )

        if stream:
            return self._stream_call_model(
                model_id=model_id,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                tools=tools,
                tool_choice=tool_choice,
                grammar=grammar,
                response_format=response_format,
                model_config=model_config,
                runtime_id=runtime_id,
            )

        chat_kwargs: Dict[str, Any] = {
            "model_id": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": stop,
            "tools": tools,
            "tool_choice": tool_choice,
            "grammar": grammar,
            "response_format": response_format,
            "model_config": model_config,
        }
        if runtime_id is not None:
            chat_kwargs["runtime_id"] = runtime_id
        response = await self.chat_completion(**chat_kwargs)

        choice = response["choices"][0] if response.get("choices") else {}
        message = choice.get("message", {})
        content = message.get("content") or ""
        usage = response.get("usage", {})

        parsed = parse_think_tags(content)
        reasoning = parsed.reasoning or message.get("reasoning_content") or ""

        result: Dict[str, Any] = {
            "content": parsed.content,
            "model_id": model_id,
            "tokens_used": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
            "stop_reason": "end_turn",
        }

        if reasoning:
            result["reasoning"] = reasoning

        tool_calls = message.get("tool_calls")
        if tool_calls:
            result["tool_calls"] = tool_calls

        if isinstance(response.get("timings"), dict):
            result["timings"] = response["timings"]

        return result

    async def _stream_call_model(
        self,
        *,
        model_id: str,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        stop: Optional[Any] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        grammar: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        model_config: Optional[Dict[str, Any]] = None,
        runtime_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream SSE chunks from the active runtime with ``<think>`` tag parsing."""
        think_parser = StreamingThinkParser()
        last_timings: Optional[Dict[str, Any]] = None
        last_usage: Optional[Dict[str, Any]] = None

        stream_kwargs: Dict[str, Any] = {
            "model_id": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": stop,
            "tools": tools,
            "tool_choice": tool_choice,
            "grammar": grammar,
            "response_format": response_format,
            "model_config": model_config,
        }
        if runtime_id is not None:
            stream_kwargs["runtime_id"] = runtime_id

        async for chunk in self.stream_chat_completion(**stream_kwargs):
            if isinstance(chunk.get("timings"), dict):
                last_timings = chunk["timings"]
            if isinstance(chunk.get("usage"), dict):
                last_usage = chunk["usage"]

            choices = chunk.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            reasoning_delta = delta.get("reasoning_content") or ""
            if reasoning_delta:
                yield {
                    "chunk": "",
                    "thinking": reasoning_delta,
                    "model_id": model_id,
                    "is_final": False,
                    "status": "streaming",
                }

            text = delta.get("content") or ""
            if text:
                for kind, segment_text in think_parser.feed(text):
                    if segment_text:
                        yield {
                            "chunk": segment_text if kind == "content" else "",
                            "thinking": segment_text if kind == "thinking" else "",
                            "model_id": model_id,
                            "is_final": False,
                            "status": "streaming",
                        }

        for kind, segment_text in think_parser.finish():
            if segment_text:
                yield {
                    "chunk": segment_text if kind == "content" else "",
                    "thinking": segment_text if kind == "thinking" else "",
                    "model_id": model_id,
                    "is_final": False,
                    "status": "streaming",
                }

        final_chunk: Dict[str, Any] = {
            "chunk": "",
            "model_id": model_id,
            "is_final": True,
            "status": "complete",
        }
        if last_timings is not None:
            final_chunk["timings"] = last_timings
        if last_usage is not None:
            final_chunk["tokens_used"] = {
                "input_tokens": last_usage.get("prompt_tokens", 0),
                "output_tokens": last_usage.get("completion_tokens", 0),
                "total_tokens": last_usage.get("total_tokens", 0),
            }
        yield final_chunk

    async def generate(self, model_id: str, prompt: str, max_tokens: int = 2048) -> str:
        """Simple text generation helper for workspace/crew agents."""
        model_config = None
        try:
            from database import get_database

            db = await get_database()
            model_config = await db["models"].find_one({"_id": f"local:{model_id}"})
            if not model_config:
                model_config = await db["models"].find_one({"_id": model_id})
        except Exception:
            pass

        result = await self.call_model(
            prompt=prompt,
            model_id=model_id,
            max_tokens=max_tokens,
            temperature=0.3,
            stream=False,
            model_config=model_config,
        )
        return result.get("content", "")


# Singleton
local_model_service = LocalModelService()
