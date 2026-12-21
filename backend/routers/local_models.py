"""
Local Models Router

REST API for the Model Hub: browse catalog, detect hardware, download/delete
GGUF models, import local GGUF files, search HuggingFace Hub, preload/benchmark
models, and manage installed models. Desktop-only (protected by sidecar token
middleware when configured).
"""

import hmac
import json
import logging
import os
import secrets
from pathlib import Path
from typing import Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from database import get_database
from services.hardware import get_hardware_profile
from services.hf_hub_discovery import (
    list_hf_repo_gguf_files,
    refresh_ota_catalog,
    search_hf_gguf_models,
)
from services.local_model_seeder import sync_local_models_to_db
from services.model_catalog import (
    LOCAL_MODEL_CATALOG,
    get_all_categories,
    get_catalog,
    get_model,
    get_recommended,
)
from services.model_fit_engine import classify_model_fit, select_best_model_for_machine
from services.model_manager import model_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/local-models", tags=["local-models"])


# ── Request / Response models ──────────────────────────────────────────────

class DownloadRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_id: str


class CustomDownloadRequest(BaseModel):
    hf_repo: str
    hf_filename: str
    mmproj_filename: Optional[str] = None


class CancelRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_id: str


class ImportGGUFRequest(BaseModel):
    source_path: str
    copy_file: bool = False


class CatalogRefreshRequest(BaseModel):
    remote_url: Optional[str] = None
    cache_path: Optional[str] = None


class ServerConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    require_auth: Optional[bool] = None


class RuntimeInstallRequest(BaseModel):
    backend: Optional[str] = None
    runtime_id: Optional[str] = None


class RuntimeConfigRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    default_runtime: Optional[str] = None
    model_id: Optional[str] = None
    runtime_id: Optional[str] = None


class ModelRuntimeActionRequest(BaseModel):
    runtime_id: Optional[str] = None


def _resolve_model_entry_and_path(model_id: str):
    """Locate catalog entry and/or installed file path for ``model_id`` without blind fallback."""
    clean_id = str(model_id or "").strip()
    if clean_id.lower().startswith("local:"):
        clean_id = clean_id[len("local:"):]

    catalog_entry = get_model(clean_id) or get_model(model_id)
    model_path = model_manager.get_model_path(clean_id)
    if not model_path:
        clean_low = clean_id.lower()
        for inst in model_manager.list_installed():
            inst_id = str(inst.get("id") or "").lower()
            inst_fn = str(inst.get("filename") or "").lower()
            inst_stem = Path(inst_fn).stem.lower() if inst_fn else ""
            if clean_low in (inst_id, inst_fn, inst_stem, f"custom-{inst_stem}"):
                model_path = inst.get("path")
                if not catalog_entry and inst_id:
                    catalog_entry = get_model(inst_id)
                break
    return clean_id, catalog_entry, model_path


def _resolve_selected_runtime_safe(
    model_id: str,
    profile,
    catalog_entry: Optional[Dict],
    hw: Dict,
) -> str:
    from services.runtime_base import RuntimeCompatibilityError
    from services.runtime_registry import runtime_registry

    try:
        selected_rt, _, _ = runtime_registry.resolve_runtime_for_model(
            model_id=model_id,
            profile=profile,
            catalog_entry=catalog_entry,
            hardware_profile=hw,
        )
        return selected_rt
    except RuntimeError:
        pinned = runtime_registry.get_model_runtime_override(model_id)
        selected = pinned or runtime_registry.get_default_runtime()
        return "llama-server" if selected == "auto" else selected
    except RuntimeCompatibilityError:
        return "llama-server"


def _enrich_model_runtime_fields(
    item: Dict,
    hw: Dict,
    model_path: Optional[str] = None,
    catalog_entry: Optional[Dict] = None,
) -> Dict:
    from services.runtime_registry import runtime_registry

    model_id = str(item.get("id") or "")
    effective_catalog = catalog_entry if catalog_entry is not None else item
    profile = runtime_registry.inspect_model_profile(
        model_id=model_id,
        model_path=model_path,
        catalog_entry=effective_catalog,
    )
    compat_map = runtime_registry.get_model_compatibility(
        profile, catalog_entry=effective_catalog
    )
    supported = [rid for rid, c in compat_map.items() if c.compatible]
    selected_rt = _resolve_selected_runtime_safe(model_id, profile, effective_catalog, hw)

    item["is_moe"] = bool(profile.is_moe)
    item["supported_runtimes"] = supported
    item["selected_runtime"] = selected_rt
    item["runtime_compatibilities"] = [c.to_dict() for c in compat_map.values()]
    return item


_DEFAULT_V1_ENDPOINT_BASE = "http://127.0.0.1:18741/v1"


def _developer_settings_path() -> Path:
    override = (os.environ.get("VESPER_DEVELOPER_SETTINGS_PATH") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".contextuai-solo" / "data" / "developer_settings.json"


def _read_developer_settings() -> Dict[str, object]:
    path = _developer_settings_path()
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception as exc:
        logger.warning("Failed to read developer settings from %s: %s", path, exc)
    return {}


def _write_developer_settings(payload: Dict[str, object]) -> None:
    path = _developer_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _mask_api_key(api_key: Optional[str]) -> Optional[str]:
    if not api_key:
        return None
    if len(api_key) <= 12:
        return "***"
    return f"{api_key[:8]}...{api_key[-4:]}"


def is_local_server_enabled() -> bool:
    """Return whether the OpenAI-compatible /v1 local server is enabled (default True)."""
    data = _read_developer_settings()
    if "local_server_enabled" in data:
        return bool(data["local_server_enabled"])
    return True


def set_local_server_enabled(enabled: bool) -> bool:
    """Persist the local_server_enabled toggle to developer_settings.json."""
    payload = _read_developer_settings()
    payload["local_server_enabled"] = bool(enabled)
    _write_developer_settings(payload)
    return bool(enabled)


def get_v1_auth_config() -> Dict[str, object]:
    """Return optional Bearer auth configuration for ``/v1/*`` endpoints."""
    data = _read_developer_settings()
    raw_key = data.get("v1_api_key")
    api_key = str(raw_key).strip() if isinstance(raw_key, str) and raw_key.strip() else None
    return {
        "require_auth": bool(data.get("v1_require_auth", False)),
        "api_key": api_key,
    }


def set_v1_auth_config(
    require_auth: Optional[bool] = None,
    api_key: Optional[str] = None,
) -> Dict[str, object]:
    """Persist optional ``/v1/*`` Bearer auth settings to developer_settings.json."""
    payload = _read_developer_settings()
    if require_auth is not None:
        payload["v1_require_auth"] = bool(require_auth)
        if bool(require_auth) and not payload.get("v1_api_key") and api_key is None:
            payload["v1_api_key"] = f"vsp_{secrets.token_hex(16)}"
    if api_key is not None:
        payload["v1_api_key"] = api_key
    _write_developer_settings(payload)
    return get_v1_auth_config()


def rotate_v1_api_key() -> str:
    """Generate and persist a fresh ``vsp_<32 hex>`` Bearer token for ``/v1/*``."""
    new_key = f"vsp_{secrets.token_hex(16)}"
    payload = _read_developer_settings()
    payload["v1_api_key"] = new_key
    _write_developer_settings(payload)
    return new_key


def verify_v1_bearer_token(auth_header: Optional[str]) -> bool:
    """Verify an Authorization Bearer header against the configured /v1 key."""
    cfg = get_v1_auth_config()
    if not cfg.get("require_auth"):
        return True
    expected = cfg.get("api_key")
    if not expected or not isinstance(expected, str):
        return True
    header = (auth_header or "").strip()
    if not header.lower().startswith("bearer "):
        return False
    provided = header[7:].strip()
    if not provided:
        return False
    return hmac.compare_digest(provided, expected)


async def _resolve_hf_token() -> Optional[str]:
    """Fetch stored HuggingFace token from CloudProviderService if configured (SPEC-08)."""
    try:
        from services.cloud_provider_service import CloudProviderService
        db = await get_database()
        if db is not None:
            creds = await CloudProviderService(db).get_credentials("huggingface")
            if creds and creds.get("api_key"):
                return str(creds["api_key"]).strip()
    except Exception:
        pass
    return None


# ── Endpoints ──────────────────────────────────────────────────────────────

@router.get("/system-info")
async def get_system_info():
    """Detect system RAM and GPU for model recommendations."""
    info = model_manager.get_system_info()
    return info


@router.get("/hardware")
async def get_hardware_xray(rescan: bool = Query(False, description="Force fresh hardware scan")):
    """Return full Hardware X-Ray profile (CPU, RAM, GPU, VRAM, backend, tier) (SPEC-27)."""
    return get_hardware_profile(rescan=rescan)


@router.get("/catalog")
async def get_model_catalog(
    category: Optional[str] = Query(None, description="Filter by category"),
    max_ram_gb: Optional[int] = Query(None, description="Max RAM budget in GB"),
    sort: str = Query("recent", description="Sort order: recent | best_fit | size_asc | size_desc | params_desc | name"),
):
    """
    Get the curated local model catalog enriched with Hardware X-Ray fit badges
    and the single best model recommendation for this machine (SPEC-27).
    """
    from services.model_catalog import sort_catalog_models
    from services.model_logos import resolve_local_logo_url

    raw_models = get_catalog(max_ram_gb=max_ram_gb, category=category)
    hw = get_hardware_profile()

    recommended = get_recommended(int(hw["total_ram_gb"]), limit=5)
    rec_ids = {r["id"] for r in recommended}

    models = []
    for m in raw_models:
        item = dict(m)
        resolved_logo = resolve_local_logo_url(item)
        if resolved_logo:
            item["logo_url"] = resolved_logo
        item["installed"] = model_manager.is_installed(item["id"])
        item["is_recommended"] = item["id"] in rec_ids
        item["fit"] = classify_model_fit(item, hw)
        _enrich_model_runtime_fields(item, hw)
        models.append(item)

    models = sort_catalog_models(models, sort_by=sort)

    best_for_machine = select_best_model_for_machine(models, hw, category=category)
    if best_for_machine:
        best_for_machine = dict(best_for_machine)
        best_for_machine["installed"] = model_manager.is_installed(best_for_machine["id"])

    return {
        "models": models,
        "total": len(models),
        "system_ram_gb": hw["total_ram_gb"],
        "max_recommended_params": hw["max_recommended_params"],
        "hardware": hw,
        "best_for_machine": best_for_machine,
        "recommended_model_id": best_for_machine["id"] if best_for_machine else None,
        "categories": get_all_categories(),
    }


@router.get("/catalog/{model_id}")
async def get_catalog_model(model_id: str):
    """Get details for a single catalog model."""
    entry = get_model(model_id)
    if not entry:
        return {"error": f"Model '{model_id}' not found in catalog"}
    out = dict(entry)
    out["installed"] = model_manager.is_installed(model_id)
    out["fit"] = classify_model_fit(out, get_hardware_profile())
    return out


@router.post("/catalog/refresh")
async def refresh_catalog_endpoint(request: Optional[CatalogRefreshRequest] = None):
    """Refresh the curated catalog from OTA cache or remote manifest (SPEC-34)."""
    req = request or CatalogRefreshRequest()
    try:
        return await refresh_ota_catalog(
            remote_url=req.remote_url,
            cache_path=req.cache_path,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/hf-search")
async def hf_search_endpoint(
    query: str = Query("", description="Search query"),
    sort: str = Query("trending", description="Sort order: trending | downloads | likes | recent"),
    limit: int = Query(20, ge=1, le=50),
    verified_only: bool = Query(True, description="Filter to verified GGUF quantizers"),
):
    """Search HuggingFace Hub live for GGUF models (SPEC-34)."""
    hf_token = await _resolve_hf_token()
    try:
        return await search_hf_gguf_models(
            query=query,
            sort=sort,
            limit=limit,
            verified_only=verified_only,
            hf_token=hf_token,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/hf-repo-files")
async def hf_repo_files_endpoint(
    repo_id: str = Query(..., description="HuggingFace repo id (e.g. unsloth/Qwen3-8B-GGUF)"),
):
    """List .gguf files in a HuggingFace repo with per-quant hardware fit badges (SPEC-34)."""
    hf_token = await _resolve_hf_token()
    try:
        return await list_hf_repo_gguf_files(
            repo_id=repo_id,
            hardware_profile=get_hardware_profile(),
            hf_token=hf_token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/installed")
async def list_installed_models():
    """List all locally downloaded GGUF models."""
    models = model_manager.list_installed()
    hw = get_hardware_profile()
    for item in models:
        cat_entry = get_model(item.get("id") or "")
        _enrich_model_runtime_fields(
            item,
            hw,
            model_path=item.get("path"),
            catalog_entry=cat_entry,
        )
    disk = model_manager.get_disk_usage()
    return {
        "models": models,
        "count": len(models),
        "disk_usage": disk,
    }


@router.get("/recommended")
async def get_recommended_models(limit: int = Query(3, ge=1, le=10)):
    """Get top recommended models for this system's hardware."""
    system_info = model_manager.get_system_info()
    models = get_recommended(system_info["total_ram_gb"], limit=limit)
    for m in models:
        m["installed"] = model_manager.is_installed(m["id"])
    return {
        "models": models,
        "system_ram_gb": system_info["total_ram_gb"],
        "max_recommended_params": system_info["max_recommended_params"],
    }


@router.post("/import")
async def import_local_gguf_endpoint(request: ImportGGUFRequest):
    """Import an existing .gguf file from disk and sync it into the database (SPEC-08)."""
    try:
        result = model_manager.import_local_gguf(
            source_path=request.source_path,
            copy_file=request.copy_file,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    try:
        db = await get_database()
        if db is not None:
            await sync_local_models_to_db(db)
    except Exception as exc:
        logger.warning("Failed to sync imported model to DB: %s", exc)

    return result


@router.post("/download")
async def download_model(request: DownloadRequest):
    """
    Download a model from HuggingFace.

    Returns an SSE stream with progress updates.
    After download completes, auto-registers the model in the database
    so it appears in /api/v1/models/ for Chat, Workspace, and Crews.
    """
    hf_token = await _resolve_hf_token()

    async def event_stream():
        async for progress in model_manager.download_model(request.model_id, hf_token=hf_token):
            yield f"data: {json.dumps(progress)}\n\n"
            if progress.get("status") in ("done", "error"):
                try:
                    db = await get_database()
                    await sync_local_models_to_db(db)
                except Exception as e:
                    logger.warning("Failed to sync model to DB after download: %s", e)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/download/custom")
async def download_custom_model(request: CustomDownloadRequest):
    """Download any GGUF model by HuggingFace repo + filename."""
    hf_token = await _resolve_hf_token()

    async def event_stream():
        async for progress in model_manager.download_custom(
            request.hf_repo,
            request.hf_filename,
            hf_token=hf_token,
            mmproj_filename=request.mmproj_filename,
        ):
            yield f"data: {json.dumps(progress)}\n\n"
            if progress.get("status") in ("done", "error"):
                try:
                    db = await get_database()
                    await sync_local_models_to_db(db)
                except Exception as e:
                    logger.warning("Failed to sync custom model to DB after download: %s", e)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/download/cancel")
async def cancel_download(request: CancelRequest):
    """Cancel an in-progress download."""
    cancelled = model_manager.cancel_download(request.model_id)
    return {
        "status": "cancelled" if cancelled else "not_found",
        "model_id": request.model_id,
    }


@router.get("/downloads/active")
async def get_active_downloads():
    """Return live progress snapshots for all active model downloads."""
    return {"downloads": model_manager.get_active_downloads()}


@router.get("/{model_id}/compatibility")
async def get_model_runtime_compatibility(model_id: str):
    """Inspect model profile, per-runtime compatibility, selected runtime, and offload_plan."""
    from services.runtime_registry import runtime_registry

    clean_id, catalog_entry, model_path = _resolve_model_entry_and_path(model_id)
    if not catalog_entry and not model_path:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    hw = get_hardware_profile()
    profile = runtime_registry.inspect_model_profile(
        model_id=clean_id,
        model_path=model_path,
        catalog_entry=catalog_entry,
    )
    compat_map = runtime_registry.get_model_compatibility(profile, catalog_entry=catalog_entry)
    fit_input: Dict = dict(catalog_entry or {})
    fit_input.update({
        "size_gb": profile.size_gb or fit_input.get("size_gb") or 0.0,
        "resident_size_gb": profile.resident_size_gb or profile.size_gb or fit_input.get("resident_size_gb") or fit_input.get("size_gb") or 0.0,
        "lazy_ple_gb": float(profile.lazy_ple_gb or fit_input.get("lazy_ple_gb") or 0.0),
        "has_lazy_ple": bool(profile.has_lazy_ple or fit_input.get("has_lazy_ple")),
        "architecture": profile.architecture,
        "context_window": profile.context_length or fit_input.get("context_window") or 32768,
        "is_moe": profile.is_moe,
        "expert_count": profile.expert_count,
        "expert_used_count": profile.expert_used_count,
        "block_count": profile.block_count,
        "quantization": profile.quantization,
    })
    fit = classify_model_fit(fit_input, hw)
    selected_rt = _resolve_selected_runtime_safe(clean_id, profile, catalog_entry, hw)

    return {
        "model_id": clean_id,
        "is_moe": bool(profile.is_moe),
        "profile": profile.to_dict(),
        "compatibilities": [c.to_dict() for c in compat_map.values()],
        "supported_runtimes": [rid for rid, c in compat_map.items() if c.compatible],
        "selected_runtime": selected_rt,
        "offload_plan": fit.get("offload_plan"),
        "fit": fit,
    }


@router.post("/{model_id}/preload")
async def preload_local_model(
    model_id: str,
    request: Optional[ModelRuntimeActionRequest] = None,
):
    """Preload a local model into memory (SPEC-09 / SPEC-35)."""
    from services.local_model_service import local_model_service
    from services.runtime_base import RuntimeCompatibilityError

    try:
        if request and request.runtime_id:
            return await local_model_service.preload_model(
                model_id, runtime_id=request.runtime_id
            )
        return await local_model_service.preload_model(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeCompatibilityError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/{model_id}/benchmark")
async def benchmark_local_model(
    model_id: str,
    request: Optional[ModelRuntimeActionRequest] = None,
):
    """Run a quick speed benchmark on a local model and return tok/s (SPEC-15 / SPEC-35)."""
    from services.local_model_service import local_model_service
    from services.runtime_base import RuntimeCompatibilityError

    try:
        if request and request.runtime_id:
            return await local_model_service.benchmark_model(
                model_id, runtime_id=request.runtime_id
            )
        return await local_model_service.benchmark_model(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeCompatibilityError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/server-stats")
async def get_local_server_stats():
    """Return live /v1 request log and loaded model status for the /server control panel."""
    from routers.openai_compat import get_recent_v1_requests
    from services.local_model_service import local_model_service

    return {
        "loaded_model": local_model_service.get_status(),
        "recent_requests": get_recent_v1_requests(),
    }


def _build_server_config_payload() -> Dict[str, object]:
    enabled = is_local_server_enabled()
    auth_cfg = get_v1_auth_config()
    api_key = auth_cfg.get("api_key")
    api_key_str = str(api_key) if isinstance(api_key, str) else None
    return {
        "enabled": enabled,
        "server_enabled": enabled,
        "endpoint_base": _DEFAULT_V1_ENDPOINT_BASE,
        "require_auth": bool(auth_cfg.get("require_auth", False)),
        "has_api_key": bool(api_key_str),
        "api_key_masked": _mask_api_key(api_key_str),
    }


@router.get("/server-config")
async def get_local_server_config():
    """Return local OpenAI /v1 server configuration (enabled state + masked auth info)."""
    return _build_server_config_payload()


@router.post("/server-config")
async def update_local_server_config(request: ServerConfigRequest):
    """Enable/disable the local OpenAI /v1 server or toggle optional Bearer auth."""
    if request.enabled is not None:
        set_local_server_enabled(request.enabled)
    if request.require_auth is not None:
        set_v1_auth_config(require_auth=request.require_auth)
    return _build_server_config_payload()


@router.get("/server-config/key")
async def get_local_server_api_key():
    """Return the full local /v1 Bearer key (protected by sidecar auth on /api/v1/*)."""
    auth_cfg = get_v1_auth_config()
    api_key = auth_cfg.get("api_key")
    api_key_str = str(api_key) if isinstance(api_key, str) else None
    return {
        "api_key": api_key_str,
        "has_api_key": bool(api_key_str),
        "api_key_masked": _mask_api_key(api_key_str),
        "require_auth": bool(auth_cfg.get("require_auth", False)),
    }


@router.post("/server-config/rotate-key")
async def rotate_local_server_api_key():
    """Generate and persist a new ``vsp_<32 hex>`` Bearer token for ``/v1/*``."""
    new_key = rotate_v1_api_key()
    auth_cfg = get_v1_auth_config()
    return {
        "api_key": new_key,
        "has_api_key": True,
        "api_key_masked": _mask_api_key(new_key),
        "require_auth": bool(auth_cfg.get("require_auth", False)),
    }


@router.delete("/{model_id}")
async def delete_model(model_id: str):
    """Delete a downloaded model and remove it from the model registry."""
    result = model_manager.delete_model(model_id)
    if result.get("status") == "deleted":
        try:
            db = await get_database()
            await sync_local_models_to_db(db)
        except Exception as e:
            logger.warning("Failed to sync DB after model delete: %s", e)
    return result


@router.post("/sync")
async def sync_models():
    """Sync installed GGUF models into the models DB collection."""
    db = await get_database()
    synced = await sync_local_models_to_db(db)
    return {"synced": synced}


@router.get("/disk-usage")
async def get_disk_usage():
    """Get disk space usage for downloaded models."""
    return model_manager.get_disk_usage()


@router.get("/loaded")
async def get_loaded_model():
    """Check which model is currently loaded in memory."""
    from services.local_model_service import local_model_service
    status = local_model_service.get_status()
    return status or {"loaded": False}


@router.post("/unload")
async def unload_local_model():
    """Unload the active local model and stop the managed llama-server subprocess."""
    from services.local_model_service import local_model_service

    await local_model_service.unload_model()
    return {"status": "unloaded", **local_model_service.get_status()}


@router.get("/runtimes")
async def get_all_runtimes():
    """Return status of all managed runtimes, default_runtime, overrides, and active_runtime_id."""
    from services.local_model_service import local_model_service
    from services.runtime_registry import runtime_registry

    active_id = local_model_service.get_status().get("active_runtime_id")
    return runtime_registry.get_all_runtimes_status(active_runtime_id=active_id)


@router.post("/runtimes/config")
async def update_runtimes_config(request: RuntimeConfigRequest):
    """Persist ``default_runtime`` and/or per-model ``runtime_id`` override (SPEC-35)."""
    from services.local_model_service import local_model_service
    from services.runtime_base import RuntimeCompatibilityError
    from services.runtime_registry import runtime_registry

    try:
        if request.default_runtime is not None:
            runtime_registry.set_default_runtime(request.default_runtime)

        if request.model_id is not None:
            clean_id, catalog_entry, model_path = _resolve_model_entry_and_path(
                request.model_id
            )
            profile = runtime_registry.inspect_model_profile(
                model_id=clean_id,
                model_path=model_path,
                catalog_entry=catalog_entry,
            )
            runtime_registry.set_model_runtime_override(
                model_id=clean_id,
                runtime_id=request.runtime_id,
                profile=profile,
                catalog_entry=catalog_entry,
            )
    except RuntimeCompatibilityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    active_id = local_model_service.get_status().get("active_runtime_id")
    return runtime_registry.get_all_runtimes_status(active_runtime_id=active_id)


@router.get("/runtime/status")
async def get_runtime_status():
    """Return status of the managed llama-server runtime binary and hardware backend."""
    from services.llama_runtime_manager import llama_runtime_manager

    return llama_runtime_manager.get_runtime_status()


@router.post("/runtime/install")
async def install_runtime(request: Optional[RuntimeInstallRequest] = None):
    """Download and extract the hardware-selected runtime (llama-server or strata) via SSE."""
    import services.local_model_service as lms
    from services.llama_runtime_manager import llama_runtime_manager
    from services.strata_runtime_manager import strata_runtime_manager

    req = request or RuntimeInstallRequest()
    target_runtime_id = (req.runtime_id or "llama-server").strip().lower()
    if target_runtime_id == "llama-server":
        manager = llama_runtime_manager
    elif target_runtime_id == "strata":
        manager = strata_runtime_manager
    else:
        raise HTTPException(status_code=400, detail=f"Unknown runtime_id: {req.runtime_id}")

    async def event_stream():
        async for progress in manager.install_runtime(backend=req.backend):
            if progress.get("status") == "done" and target_runtime_id == "llama-server":
                lms.LLAMA_CPP_AVAILABLE = llama_runtime_manager.is_available()
            yield f"data: {json.dumps(progress)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
