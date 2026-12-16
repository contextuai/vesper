"""
Dual-Runtime Registry & Routing Engine (SPEC-35).

Manages ``llama-server`` and ``strata`` runtime instances, persists user
runtime preferences (``default_runtime`` and ``model_runtime_overrides``) in
``developer_settings.json``, inspects model profiles defensively, checks
per-runtime compatibility, and resolves which runtime should execute a model.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from services.llama_runtime_manager import llama_runtime_manager
from services.runtime_base import (
    InferenceRuntime,
    ModelProfile,
    RuntimeCapabilities,
    RuntimeCompatibility,
    RuntimeCompatibilityError,
    RuntimeKind,
)
from services.strata_runtime_manager import strata_runtime_manager

logger = logging.getLogger(__name__)

VALID_DEFAULT_RUNTIMES = frozenset({"auto", RuntimeKind.LLAMA_SERVER.value, RuntimeKind.STRATA.value})
_MOE_PARAM_RE = re.compile(r"-A(\d+(?:\.\d+)?)B", re.IGNORECASE)

_DEFAULT_LLAMA_CAPABILITIES = RuntimeCapabilities(
    supports_arbitrary_gguf=True,
    supports_vision_mmproj=True,
    supports_gbnf_grammar=True,
    supports_openai_tools=True,
    supports_fim_completions=True,
    supports_moe_expert_cache=True,
    supports_slot_kv_cache=True,
)


def _developer_settings_path(override_path: Optional[Path] = None) -> Path:
    if override_path is not None:
        return override_path
    override = (os.environ.get("VESPER_DEVELOPER_SETTINGS_PATH") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".contextuai-solo" / "data" / "developer_settings.json"


def _normalize_model_key(model_id: str) -> str:
    raw = str(model_id or "").strip()
    if raw.lower().startswith("local:"):
        return raw[len("local:"):]
    return raw


class RuntimeRegistry:
    """Registry and compatibility-aware router for local inference runtimes."""

    def __init__(
        self,
        runtimes: Optional[Dict[str, Any]] = None,
        settings_path: Optional[Path] = None,
    ) -> None:
        self._runtimes: Dict[str, Any] = (
            dict(runtimes)
            if runtimes is not None
            else {
                RuntimeKind.LLAMA_SERVER.value: llama_runtime_manager,
                RuntimeKind.STRATA.value: strata_runtime_manager,
            }
        )
        self._settings_path = settings_path

    # ------------------------------------------------------------------
    # Settings persistence
    # ------------------------------------------------------------------

    def _read_settings(self) -> Dict[str, Any]:
        path = _developer_settings_path(self._settings_path)
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception as exc:
            logger.warning("Failed to read developer settings from %s: %s", path, exc)
        return {}

    def _write_settings(self, payload: Dict[str, Any]) -> None:
        path = _developer_settings_path(self._settings_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_default_runtime(self) -> str:
        data = self._read_settings()
        val = str(data.get("default_runtime") or "auto").strip().lower()
        return val if val in VALID_DEFAULT_RUNTIMES else "auto"

    def set_default_runtime(self, runtime_id: str) -> str:
        norm = str(runtime_id or "").strip().lower()
        if norm not in VALID_DEFAULT_RUNTIMES:
            raise ValueError(
                f"Invalid default_runtime {runtime_id!r}. "
                f"Expected one of: {', '.join(sorted(VALID_DEFAULT_RUNTIMES))}."
            )
        payload = self._read_settings()
        payload["default_runtime"] = norm
        self._write_settings(payload)
        return norm

    def get_model_runtime_overrides(self) -> Dict[str, str]:
        data = self._read_settings()
        raw = data.get("model_runtime_overrides")
        if not isinstance(raw, dict):
            return {}
        out: Dict[str, str] = {}
        for k, v in raw.items():
            key = str(k).strip()
            val = str(v).strip().lower()
            if key and val in self._runtimes:
                out[key] = val
        return out

    def get_model_runtime_override(self, model_id: str) -> Optional[str]:
        overrides = self.get_model_runtime_overrides()
        if model_id in overrides:
            return overrides[model_id]
        norm = _normalize_model_key(model_id)
        if norm in overrides:
            return overrides[norm]
        prefixed = f"local:{norm}"
        if prefixed in overrides:
            return overrides[prefixed]
        return None

    def set_model_runtime_override(
        self,
        model_id: str,
        runtime_id: Optional[str],
        profile: Optional[ModelProfile] = None,
        catalog_entry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        clean_id = str(model_id or "").strip()
        if not clean_id:
            raise ValueError("model_id must not be empty")

        payload = self._read_settings()
        raw_overrides = payload.get("model_runtime_overrides")
        overrides: Dict[str, str] = (
            {str(k): str(v) for k, v in raw_overrides.items()}
            if isinstance(raw_overrides, dict)
            else {}
        )

        norm_rt = str(runtime_id or "").strip().lower()
        if not norm_rt or norm_rt == "auto":
            overrides.pop(clean_id, None)
            overrides.pop(_normalize_model_key(clean_id), None)
            overrides.pop(f"local:{_normalize_model_key(clean_id)}", None)
            payload["model_runtime_overrides"] = overrides
            self._write_settings(payload)
            return self.get_model_runtime_overrides()

        if norm_rt not in self._runtimes:
            raise ValueError(
                f"Unknown runtime {runtime_id!r}. Available: {', '.join(self._runtimes.keys())}."
            )

        if profile is not None:
            compat = self._check_compat(norm_rt, self._runtimes[norm_rt], profile, catalog_entry)
            if not compat.compatible:
                suggested = (
                    RuntimeKind.LLAMA_SERVER.value
                    if norm_rt != RuntimeKind.LLAMA_SERVER.value
                    else RuntimeKind.STRATA.value
                )
                raise RuntimeCompatibilityError(
                    runtime_id=norm_rt,
                    model_id=clean_id,
                    reason=compat.reason,
                    suggested_runtime=suggested,
                )

        overrides[clean_id] = norm_rt
        payload["model_runtime_overrides"] = overrides
        self._write_settings(payload)
        return self.get_model_runtime_overrides()

    # ------------------------------------------------------------------
    # Runtime lookup & status
    # ------------------------------------------------------------------

    def get_runtime(self, runtime_id: str) -> Any:
        if runtime_id not in self._runtimes:
            raise KeyError(f"Unknown runtime: {runtime_id}")
        return self._runtimes[runtime_id]

    def list_runtimes(self) -> Dict[str, Any]:
        return dict(self._runtimes)

    def get_active_runtime_id(self) -> Optional[str]:
        for rid, rt in self._runtimes.items():
            if getattr(rt, "is_running", False):
                return rid
        return None

    def get_all_runtimes_status(
        self,
        active_runtime_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        runtimes_list = []
        for rid, rt in self._runtimes.items():
            raw_status: Dict[str, Any] = {}
            try:
                raw_status = dict(rt.get_runtime_status() or {})
            except Exception as exc:
                logger.debug("get_runtime_status failed for %s: %s", rid, exc)

            caps = getattr(rt, "capabilities", None)
            if caps is None and rid == RuntimeKind.LLAMA_SERVER.value:
                caps = _DEFAULT_LLAMA_CAPABILITIES
            caps_dict = (
                caps.to_dict()
                if hasattr(caps, "to_dict")
                else (dict(caps) if isinstance(caps, dict) else {})
            )

            default_name = (
                "Strata (MoE Turbo)"
                if rid == RuntimeKind.STRATA.value
                else "llama-server (llama.cpp)"
            )
            entry = {
                "runtime_id": rid,
                "display_name": getattr(rt, "display_name", None) or default_name,
                "license": getattr(rt, "license_name", None) or "MIT",
                "capabilities": caps_dict,
                "installable": True,
                **raw_status,
            }
            runtimes_list.append(entry)

        return {
            "runtimes": runtimes_list,
            "default_runtime": self.get_default_runtime(),
            "model_runtime_overrides": self.get_model_runtime_overrides(),
            "active_runtime_id": active_runtime_id or self.get_active_runtime_id(),
        }

    # ------------------------------------------------------------------
    # Profile inspection & compatibility
    # ------------------------------------------------------------------

    @staticmethod
    def _find_strata_config(
        model_path: Optional[str],
        model_id: str,
        model_config: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        meta = (model_config or {}).get("model_metadata") or {}
        explicit_cfg = meta.get("strata_config_path")
        if explicit_cfg and Path(str(explicit_cfg)).is_file():
            return str(explicit_cfg)

        if not model_path:
            return None

        p = Path(model_path)
        if p.is_file() and p.name.lower().startswith("strata-") and p.suffix.lower() == ".json":
            return str(p)

        if p.is_dir():
            for cand in sorted(p.glob("strata*.json")):
                if cand.is_file():
                    return str(cand)
            return None

        parent = p.parent
        if parent.is_dir():
            stem_low = p.stem.lower()
            norm_id = _normalize_model_key(model_id).lower()
            for cand in sorted(parent.glob("strata-*.json")):
                if not cand.is_file():
                    continue
                cname = cand.stem.lower()
                if (
                    parent.name.lower() not in ("models", "chat")
                    or (stem_low and stem_low in cname)
                    or (norm_id and norm_id in cname)
                ):
                    return str(cand)
        return None

    @staticmethod
    def _infer_arch_from_catalog(catalog_entry: Dict[str, Any], is_moe: bool) -> str:
        explicit = str(catalog_entry.get("architecture") or "").strip()
        if explicit:
            return explicit
        family = str(catalog_entry.get("family") or "").strip().lower()
        ident = " ".join(
            str(catalog_entry.get(k) or "").lower()
            for k in ("id", "name", "hf_filename", "hf_repo")
        )
        if is_moe:
            if family in ("qwen4", "qwen4_moe", "qwen4moe", "qwen4exp") or "qwen4" in ident:
                return "qwen4exp"
            if family in ("qwen3", "qwen3_moe", "qwen3moe"):
                return "qwen3moe"
            if family in ("deepseek", "deepseek2"):
                return "deepseek2"
            if family in ("hunyuan", "hunyuan_moe"):
                return "hunyuan_moe"
        return family or "unknown"

    @staticmethod
    def _infer_is_moe_from_catalog(catalog_entry: Dict[str, Any]) -> bool:
        if catalog_entry.get("is_moe") is not None:
            return bool(catalog_entry.get("is_moe"))
        if int(catalog_entry.get("expert_count") or 0) > 1:
            return True
        if catalog_entry.get("active_parameter_count"):
            return True
        param_size = str(catalog_entry.get("parameter_size") or "")
        name = str(catalog_entry.get("name") or "")
        if _MOE_PARAM_RE.search(param_size) or _MOE_PARAM_RE.search(name):
            return True
        if "(moe)" in name.lower() or "active)" in param_size.lower():
            return True
        return False

    def inspect_model_profile(
        self,
        model_id: str,
        model_path: Optional[str] = None,
        catalog_entry: Optional[Dict[str, Any]] = None,
        model_config: Optional[Dict[str, Any]] = None,
    ) -> ModelProfile:
        """Build a normalized ``ModelProfile`` from GGUF headers, Strata pack, or catalog metadata."""
        meta = (model_config or {}).get("model_metadata") or {}
        strata_cfg = self._find_strata_config(model_path, model_id, model_config=model_config)
        mmproj_fn = meta.get("mmproj_filename") or (catalog_entry or {}).get("mmproj_filename")

        gguf_info: Dict[str, Any] = {}
        size_gb = 0.0
        resolved_path = str(model_path or "")

        if model_path and os.path.isfile(model_path):
            try:
                size_gb = os.path.getsize(model_path) / (1024 ** 3)
            except OSError:
                size_gb = 0.0
            if model_path.lower().endswith(".gguf"):
                try:
                    from services.gguf_inspector import inspect_gguf_file

                    gguf_info = inspect_gguf_file(model_path, mmproj_filename=mmproj_fn)
                except Exception as exc:
                    logger.debug("GGUF header inspection skipped for %s: %s", model_path, exc)
                    try:
                        from services.gguf_inspector import infer_quantization_from_filename

                        gguf_info["quantization"] = infer_quantization_from_filename(
                            os.path.basename(model_path)
                        )
                    except Exception:
                        pass

        if not size_gb and catalog_entry:
            size_gb = float(catalog_entry.get("size_gb") or 0.0)

        if gguf_info:
            # Enrich missing MoE/arch hints from catalog if the GGUF header didn't carry them
            if catalog_entry and not gguf_info.get("is_moe") and int(gguf_info.get("expert_count") or 0) <= 1:
                if self._infer_is_moe_from_catalog(catalog_entry):
                    gguf_info = dict(gguf_info)
                    gguf_info["is_moe"] = True
            return ModelProfile.from_gguf_info(
                model_id=model_id,
                model_path=resolved_path,
                info=gguf_info,
                size_gb=size_gb,
                strata_config_path=strata_cfg,
            )

        cat = catalog_entry or {}
        if not resolved_path and cat.get("hf_filename"):
            resolved_path = str(cat["hf_filename"])
        is_moe = self._infer_is_moe_from_catalog(cat)
        arch = self._infer_arch_from_catalog(cat, is_moe=is_moe)
        quant = str(cat.get("quantization") or "Unknown")
        ctx_len = int(cat.get("context_window") or 4096)
        block_count = int(cat.get("block_count") or 0)
        expert_count = int(cat.get("expert_count") or 0)
        expert_used_count = int(cat.get("expert_used_count") or 0)
        has_mmproj = bool(cat.get("supports_vision") or meta.get("mmproj_path"))
        mmproj_path = meta.get("mmproj_path")

        return ModelProfile(
            model_id=model_id,
            model_path=resolved_path,
            architecture=arch,
            quantization=quant,
            size_gb=round(float(size_gb or 0.0), 3),
            context_length=ctx_len,
            block_count=block_count,
            expert_count=expert_count,
            expert_used_count=expert_used_count,
            is_moe=is_moe,
            has_mmproj=has_mmproj,
            mmproj_path=mmproj_path,
            strata_pack_dir=str(Path(strata_cfg).parent) if strata_cfg else None,
            strata_config_path=strata_cfg,
        )

    @staticmethod
    def _check_compat(
        runtime_id: str,
        runtime: Any,
        profile: ModelProfile,
        catalog_entry: Optional[Dict[str, Any]] = None,
    ) -> RuntimeCompatibility:
        if hasattr(runtime, "check_model_compatibility"):
            return runtime.check_model_compatibility(profile, catalog_entry=catalog_entry)

        # Defensive fallback if a mock/older LlamaRuntimeManager lacks check_model_compatibility
        if runtime_id == RuntimeKind.LLAMA_SERVER.value:
            if profile.strata_config_path and not str(profile.model_path).lower().endswith(".gguf"):
                return RuntimeCompatibility(
                    runtime_id=runtime_id,
                    compatible=False,
                    recommended=False,
                    reason="Strata-only pack requires Strata runtime.",
                    requires_repack=False,
                )
            return RuntimeCompatibility(
                runtime_id=runtime_id,
                compatible=True,
                recommended=not bool(profile.strata_config_path),
                reason="Universal GGUF runtime (llama.cpp).",
                requires_repack=False,
            )
        return RuntimeCompatibility(
            runtime_id=runtime_id,
            compatible=False,
            recommended=False,
            reason=f"Runtime '{runtime_id}' does not expose compatibility checks.",
        )

    def get_model_compatibility(
        self,
        profile: ModelProfile,
        catalog_entry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, RuntimeCompatibility]:
        return {
            rid: self._check_compat(rid, rt, profile, catalog_entry=catalog_entry)
            for rid, rt in self._runtimes.items()
        }

    def resolve_runtime_for_model(
        self,
        model_id: str,
        profile: ModelProfile,
        requested_runtime_id: Optional[str] = None,
        catalog_entry: Optional[Dict[str, Any]] = None,
        hardware_profile: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Any, RuntimeCompatibility]:
        """Select the runtime to execute ``model_id`` and validate compatibility/availability."""
        compat_map = self.get_model_compatibility(profile, catalog_entry=catalog_entry)

        req_id = (requested_runtime_id or "").strip().lower() or None
        if req_id == "auto":
            req_id = None

        pinned_id = self.get_model_runtime_override(model_id)
        explicit_id = req_id or pinned_id

        if explicit_id:
            if explicit_id not in self._runtimes:
                raise ValueError(f"Unknown runtime {explicit_id!r}")
            rt = self._runtimes[explicit_id]
            compat = compat_map[explicit_id]
            if not compat.compatible:
                suggested = (
                    RuntimeKind.LLAMA_SERVER.value
                    if explicit_id != RuntimeKind.LLAMA_SERVER.value
                    else RuntimeKind.STRATA.value
                )
                raise RuntimeCompatibilityError(
                    runtime_id=explicit_id,
                    model_id=model_id,
                    reason=compat.reason,
                    suggested_runtime=suggested,
                )
            if not rt.is_available():
                raise RuntimeError(
                    f"Runtime '{explicit_id}' is not installed. "
                    "Install it from Local Server settings or POST /api/v1/local-models/runtime/install."
                )
            return explicit_id, rt, compat

        default_rt = self.get_default_runtime()
        llama_id = RuntimeKind.LLAMA_SERVER.value
        strata_id = RuntimeKind.STRATA.value
        llama_rt = self._runtimes.get(llama_id)
        strata_rt = self._runtimes.get(strata_id)

        if default_rt == llama_id and llama_rt is not None:
            llama_compat = compat_map[llama_id]
            if not llama_compat.compatible:
                raise RuntimeCompatibilityError(
                    runtime_id=llama_id,
                    model_id=model_id,
                    reason=llama_compat.reason,
                    suggested_runtime=strata_id,
                )
            return llama_id, llama_rt, llama_compat

        if default_rt == strata_id and strata_rt is not None:
            strata_compat = compat_map[strata_id]
            if strata_compat.compatible:
                if not strata_rt.is_available():
                    raise RuntimeError(
                        "Runtime 'strata' is selected as default for compatible models, "
                        "but Strata is not installed. Install it from Local Server settings or "
                        "POST /api/v1/local-models/runtime/install with runtime_id='strata'."
                    )
                return strata_id, strata_rt, strata_compat
            # "Strata (when compatible)" falls back cleanly to llama-server for dense models
            if llama_rt is not None:
                return llama_id, llama_rt, compat_map[llama_id]

        # "auto" mode:
        # 1. Strata Pack with strata-*.json -> Strata when installed
        # 2. Compatible oversized MoE (size_gb > gpu_vram_gb) when Strata is installed
        # 3. Otherwise llama-server
        if strata_rt is not None:
            strata_compat = compat_map[strata_id]
            if strata_compat.compatible and strata_rt.is_available():
                if profile.strata_config_path:
                    return strata_id, strata_rt, strata_compat

                hw = hardware_profile
                if hw is None:
                    try:
                        from services.hardware import get_hardware_profile

                        hw = get_hardware_profile()
                    except Exception:
                        hw = {}
                gpu_vram_gb = float((hw or {}).get("gpu_vram_gb") or 0.0)
                effective_size_gb = float(profile.resident_size_gb or profile.size_gb)
                if profile.is_moe and effective_size_gb > gpu_vram_gb:
                    return strata_id, strata_rt, strata_compat

        if llama_rt is not None:
            return llama_id, llama_rt, compat_map[llama_id]

        # Fallback if custom registry only had one runtime
        first_id, first_rt = next(iter(self._runtimes.items()))
        return first_id, first_rt, compat_map[first_id]


runtime_registry = RuntimeRegistry()
