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
import json
import logging
import os
import pathlib
import re
import time
from typing import Any, AsyncGenerator, AsyncIterator, Dict, List, Optional, Tuple, Union

import httpx

from services.llama_runtime_manager import LlamaRuntimeManager, llama_runtime_manager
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
    """Service for running GGUF models locally via managed ``llama-server``."""

    def __init__(self, runtime_manager: Optional[LlamaRuntimeManager] = None) -> None:
        self._runtime_manager: LlamaRuntimeManager = runtime_manager or llama_runtime_manager
        self._loaded_model_path: Optional[str] = None
        self._loaded_model_id: Optional[str] = None
        self._loaded_n_ctx: Optional[int] = None
        self._loaded_n_gpu_layers: Optional[int] = None
        self._loaded_mmproj_path: Optional[str] = None
        self._loaded_flash_attn: Optional[bool] = None
        self._load_diagnostics: Dict[str, Any] = {}
        self._benchmarks: Dict[str, Dict[str, Any]] = {}
        self._lifecycle_lock = asyncio.Lock()
        logger.info(
            "LocalModelService initialized – models dir: %s, runtime available: %s",
            MODELS_DIR,
            self.is_runtime_available(),
        )

    # ------------------------------------------------------------------
    # Detection & availability
    # ------------------------------------------------------------------

    def is_runtime_available(self) -> bool:
        """Return True if a ``llama-server`` binary is available."""
        return _is_runtime_available(self._runtime_manager)

    @staticmethod
    def is_local_model(model_config: Dict[str, Any]) -> bool:
        """Check if a model config targets local GGUF inference."""
        provider = (model_config.get("provider") or "").lower()
        metadata = model_config.get("model_metadata", {})
        runtime = (metadata.get("runtime") or "").lower()
        model_id = model_config.get("id") or model_config.get("_id") or ""
        return (
            provider == "local"
            or runtime in ("local", "llama-cpp", "llama-server")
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

            max_ctx = 32768
            if model_path and os.path.isfile(model_path):
                try:
                    info = inspect_gguf_file(model_path)
                    if info.get("context_length"):
                        max_ctx = int(info["context_length"])
                except Exception:
                    pass

            fit = classify_model_fit({
                "size_gb": max(0.5, file_size_gb),
                "ram_required_gb": max(1.0, round(file_size_gb * 1.25, 1)),
                "context_window": max_ctx,
            })
            return int(fit.get("recommended_n_ctx") or 4096)
        except Exception:
            return 2048 if file_size_gb > 15 else 4096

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

    async def _ensure_model(
        self,
        model_path: str,
        model_id: Optional[str] = None,
        model_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Verify integrity, then start or reuse the ``llama-server`` subprocess."""
        model_path = os.path.normpath(os.path.abspath(model_path))

        # Strictly FIRST: verify SHA-256 BEFORE unloading or spawning llama-server
        catalog_entry, verification = self._verify_model_integrity(model_path)

        if not self.is_runtime_available():
            raise RuntimeError(
                "llama-server runtime is not installed. "
                "Install it from Local Server settings or set VESPER_LLAMA_SERVER_BIN."
            )

        if self._runtime_manager.is_running and self._loaded_model_path == model_path:
            if model_id:
                self._loaded_model_id = model_id
            return str(self._runtime_manager.base_url)

        if self._runtime_manager.is_running or self._loaded_model_path is not None:
            logger.info("Unloading previous model: %s", self._loaded_model_path)
            await self._unload_unlocked()

        logger.info("Loading GGUF model via llama-server from %s …", model_path)

        file_size_gb = os.path.getsize(model_path) / (1024 ** 3)
        n_ctx = self._compute_dynamic_n_ctx(file_size_gb, model_path)
        n_threads = os.cpu_count() or 4
        n_batch = 1024 if file_size_gb < 10 else 512
        gpu_layers = _resolve_gpu_layers()

        meta = (model_config or {}).get("model_metadata") or {}
        cfg_mmproj = meta.get("mmproj_path")
        cfg_mmproj_fn = meta.get("mmproj_filename") or (catalog_entry or {}).get("mmproj_filename")
        mmproj_path = (
            cfg_mmproj
            if (cfg_mmproj and os.path.isfile(cfg_mmproj))
            else self._find_mmproj_for_model(model_path, mmproj_filename=cfg_mmproj_fn)
        )

        # Retry cascade: GPU+FA -> CPU -> 4096 CPU -> 512 CPU
        raw_attempts: List[Tuple[int, int, int, bool]] = [
            (n_ctx, n_batch, gpu_layers, True)
        ]
        if gpu_layers != 0:
            raw_attempts.append((n_ctx, n_batch, 0, False))
        if n_ctx > 4096:
            raw_attempts.append((4096, 512, 0, False))
        if n_ctx > 512:
            raw_attempts.append((512, 512, 0, False))

        attempts: List[Tuple[int, int, int, bool]] = []
        for item in raw_attempts:
            if item not in attempts:
                attempts.append(item)

        last_err: Optional[Exception] = None
        first_failure_reason: Optional[str] = None
        base_url: Optional[str] = None

        for ctx, batch, layers, fa in attempts:
            try:
                base_url = await self._runtime_manager.start(
                    model_path=model_path,
                    n_ctx=ctx,
                    n_batch=batch,
                    n_threads=n_threads,
                    n_gpu_layers=layers,
                    mmproj_path=mmproj_path,
                    flash_attn=fa,
                )
                self._loaded_n_ctx = ctx
                self._loaded_n_gpu_layers = layers
                self._loaded_flash_attn = fa
                break
            except Exception as exc:
                stderr_text = "\n".join(self._runtime_manager.get_recent_stderr())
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
            combined = f"{last_err}\n" + "\n".join(self._runtime_manager.get_recent_stderr())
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

        self._loaded_model_path = model_path
        if model_id:
            self._loaded_model_id = model_id
        self._loaded_mmproj_path = mmproj_path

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
            "Model loaded via llama-server: %s (%.1f GB, n_ctx=%d, n_gpu_layers=%d, mmproj=%s, url=%s)",
            model_path,
            file_size_gb,
            self._loaded_n_ctx,
            self._loaded_n_gpu_layers,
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
        await self._runtime_manager.stop()
        self._loaded_model_path = None
        self._loaded_model_id = None
        self._loaded_n_ctx = None
        self._loaded_n_gpu_layers = None
        self._loaded_mmproj_path = None
        self._loaded_flash_attn = None
        self._load_diagnostics = {}
        if model_path:
            logger.info("Model unloaded and llama-server stopped: %s", model_path)

    async def unload_model(self) -> None:
        """Stop ``llama-server`` and release loaded model state."""
        async with self._lifecycle_lock:
            await self._unload_unlocked()

    def unload_model_sync(self) -> None:
        """Synchronous helper to stop ``llama-server`` and clear loaded state."""
        self._runtime_manager.stop_sync()
        self._loaded_model_path = None
        self._loaded_model_id = None
        self._loaded_n_ctx = None
        self._loaded_n_gpu_layers = None
        self._loaded_mmproj_path = None
        self._loaded_flash_attn = None
        self._load_diagnostics = {}

    async def ensure_loaded(
        self, model_id: str, model_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Ensure ``model_id`` is loaded in ``llama-server`` and return current status."""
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
        async with self._lifecycle_lock:
            await self._ensure_model(
                model_path, model_id=model_id, model_config=resolved_config
            )
        return self.get_status()

    # ------------------------------------------------------------------
    # Status / discovery
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Return information about the runtime and currently loaded model."""
        runtime_available = self.is_runtime_available()
        gpu_supported = _supports_gpu_offload()
        runtime_status = self._runtime_manager.get_runtime_status()
        is_loaded = self._runtime_manager.is_running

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
                "models_dir": MODELS_DIR,
            }

        status: Dict[str, Any] = {
            "loaded": True,
            "model_path": self._loaded_model_path,
            "model_id": self._loaded_model_id,
            "n_ctx": self._loaded_n_ctx,
            "n_gpu_layers": self._loaded_n_gpu_layers,
            "mmproj_path": self._loaded_mmproj_path,
            "supports_vision": bool(self._loaded_mmproj_path),
            "gpu_offload_supported": gpu_supported,
            "gpu_active": bool(self._loaded_n_gpu_layers),
            "llama_cpp_available": runtime_available,
            "runtime_backend": runtime_status.get("backend"),
            "runtime_binary": runtime_status.get("binary_path"),
            "base_url": self._runtime_manager.base_url,
            "models_dir": MODELS_DIR,
            "last_benchmark": self._benchmarks.get(self._loaded_model_id or ""),
        }
        if self._load_diagnostics:
            status.update(self._load_diagnostics)
        return status

    async def preload_model(
        self, model_id: str, model_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Preload ``model_id`` into the managed ``llama-server`` subprocess (SPEC-09)."""
        t0 = time.monotonic()
        status = await self.ensure_loaded(model_id, model_config=model_config)
        status["load_time_ms"] = int((time.monotonic() - t0) * 1000)
        return status

    async def benchmark_model(
        self, model_id: str, model_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Run a short 32-token generation benchmark on ``model_id`` and return tok/s (SPEC-15)."""
        status = await self.preload_model(model_id, model_config)
        t0 = time.monotonic()
        res = await self.call_model(
            prompt="Write a one-sentence summary of local AI privacy.",
            model_id=model_id,
            max_tokens=32,
            temperature=0.1,
            stream=False,
            model_config=model_config,
        )
        elapsed_s = max(0.001, time.monotonic() - t0)
        tokens_used = res.get("tokens_used") or {}
        out_tokens = int(tokens_used.get("output_tokens") or 0)
        if out_tokens <= 0:
            content = res.get("content") or ""
            out_tokens = max(1, len(content.split()))
        tps = round(out_tokens / elapsed_s, 1)
        bench = {
            "model_id": model_id,
            "tokens_generated": out_tokens,
            "elapsed_ms": int(elapsed_s * 1000),
            "tokens_per_second": tps,
            "n_ctx": status.get("n_ctx"),
            "gpu_active": status.get("gpu_active"),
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
    ) -> Dict[str, Any]:
        """Execute a non-streaming ``/v1/chat/completions`` request on loopback ``llama-server``."""
        status = await self.ensure_loaded(model_id, model_config=model_config)
        base_url = status.get("base_url") or self._runtime_manager.base_url
        if not base_url:
            raise RuntimeError("llama-server is not running")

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
            grammar=grammar,
            response_format=response_format,
        )

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0)) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"llama-server error {resp.status_code}: {resp.text}")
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
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream SSE chunks from ``/v1/chat/completions`` on loopback ``llama-server``."""
        status = await self.ensure_loaded(model_id, model_config=model_config)
        base_url = status.get("base_url") or self._runtime_manager.base_url
        if not base_url:
            raise RuntimeError("llama-server is not running")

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
            grammar=grammar,
            response_format=response_format,
        )

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0)) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"llama-server error {resp.status_code}: {body}")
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
                        logger.debug("Skipping non-JSON SSE line from llama-server: %s", data_str)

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
    ) -> Dict[str, Any]:
        """Execute a non-streaming ``/v1/completions`` request on loopback ``llama-server``."""
        status = await self.ensure_loaded(model_id, model_config=model_config)
        base_url = status.get("base_url") or self._runtime_manager.base_url
        if not base_url:
            raise RuntimeError("llama-server is not running")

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

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0)) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"llama-server error {resp.status_code}: {resp.text}")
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
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream SSE chunks from ``/v1/completions`` on loopback ``llama-server``."""
        status = await self.ensure_loaded(model_id, model_config=model_config)
        base_url = status.get("base_url") or self._runtime_manager.base_url
        if not base_url:
            raise RuntimeError("llama-server is not running")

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

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0)) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"llama-server error {resp.status_code}: {body}")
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
                        logger.debug("Skipping non-JSON SSE line from llama-server: %s", data_str)

    async def tokenize(self, text: str) -> Optional[int]:
        """Count tokens for ``text`` via ``POST /tokenize`` if ``llama-server`` is running."""
        if not self._runtime_manager.is_running:
            return None
        base_url = self._runtime_manager.base_url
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
            "Local model request: model_id=%s, stream=%s, messages=%d, tools=%s",
            model_id,
            stream,
            len(messages),
            bool(tools),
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
            )

        response = await self.chat_completion(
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
        )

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
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream SSE chunks from ``llama-server`` with ``<think>`` tag parsing."""
        think_parser = StreamingThinkParser()
        last_timings: Optional[Dict[str, Any]] = None
        last_usage: Optional[Dict[str, Any]] = None

        async for chunk in self.stream_chat_completion(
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
        ):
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
