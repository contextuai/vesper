"""
OpenAI-Compatible API Router

Exposes ``/v1/chat/completions``, ``/v1/completions``, and ``/v1/models``
so external tools (Aider, Continue.dev, Cursor, Cody, Tabby, any OpenAI SDK
client) can use Solo's local GGUF models as a drop-in replacement — or any
cloud provider by prefixing the model name.

Dispatching by model-id prefix:
    anthropic:<model>  →  AnthropicDirectService.stream_chat()
    google:<model>     →  GoogleDirectService.stream_chat()
    openai:<model>     →  OpenAIDirectService.stream_chat()
    bedrock:<model>    →  UniversalModelAdapter.stream_chat()
    ollama:<model>     →  OllamaDirectService.stream_chat()
    <bare name>        →  local llama-cpp (existing path)

Chat completions:
    curl http://localhost:18741/v1/chat/completions \
      -d '{"model":"qwen2.5-7b","messages":[{"role":"user","content":"hello"}]}'
    curl http://localhost:18741/v1/chat/completions \
      -d '{"model":"anthropic:claude-sonnet-4-20250514","messages":[...]}'

Text / FIM completions (inline autocomplete):
    curl http://localhost:18741/v1/completions \
      -d '{"model":"qwen2.5-7b","prompt":"def fib(n):\\n    ","suffix":"\\n    return result","max_tokens":128}'
"""

import json
import logging
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Union

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from collections import deque
from pathlib import Path

from database import get_database
from services.local_model_service import local_model_service
from services.model_catalog import LOCAL_MODEL_CATALOG
from services.think_tag_parser import parse_think_tags, StreamingThinkParser
from services.tool_call_guard import (
    _extract_tool_name,
    parse_and_repair_tool_calls,
    schema_to_gbnf,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["openai-compat"])

# Recent /v1 requests ring buffer for the Local Server (/server) live inspector
_RECENT_V1_REQUESTS: deque = deque(maxlen=100)


def record_v1_request(
    endpoint: str,
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: int = 0,
    status: str = "ok",
    dlp_redactions: int = 0,
    provider: str = "local",
) -> None:
    tps = (
        round(completion_tokens / max(latency_ms / 1000.0, 0.001), 1)
        if completion_tokens > 0 and latency_ms > 0
        else 0.0
    )
    _RECENT_V1_REQUESTS.appendleft({
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "endpoint": endpoint,
        "model": model,
        "provider": provider,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tps": tps,
        "tokens_per_second": tps,
        "latency_ms": latency_ms,
        "status": status,
        "dlp_redactions": dlp_redactions,
    })


def _emit_v1_audit(
    endpoint: str,
    model_id: str,
    provider: str,
    *,
    stream: bool,
    dlp_redactions: int = 0,
    client_name: str = "external",
) -> None:
    try:
        from models.audit_models import AuditAction, AuditSeverity
        from services.audit_service import audit_log_sync

        audit_log_sync(
            getattr(AuditAction, "V1_COMPLETION_SERVED", "v1.completion.served"),
            resource_type="v1_proxy",
            resource_id=model_id,
            severity=AuditSeverity.INFO,
            details={
                "endpoint": endpoint,
                "provider": provider,
                "stream": stream,
                "dlp_redactions": dlp_redactions,
                "client": client_name,
            },
        )
    except Exception:
        pass


def _emit_v1_dlp_audit(
    provider: str,
    model_id: str,
    summary: Dict[str, Any],
) -> None:
    """Fire-and-forget audit event for /v1 DLP redactions (never stores raw secrets)."""
    try:
        from models.audit_models import AuditAction, AuditSeverity
        from services.audit_service import audit_log_sync

        audit_log_sync(
            getattr(AuditAction, "DLP_REDACTED", "dlp.redacted"),
            resource_type="v1_proxy",
            resource_id=model_id,
            severity=AuditSeverity.INFO,
            details={
                "provider": provider,
                "total_redactions": summary.get("total_redactions", 0),
                "categories": summary.get("categories", []),
                "counts_by_category": summary.get("counts_by_category", {}),
            },
        )
    except Exception:
        pass


def _build_context_warning_header(http_request: Request) -> Optional[str]:
    """Return warning header value when client requests more context than loaded n_ctx."""
    raw_min = (http_request.headers.get("X-Vesper-Min-Context") or "").strip()
    if not raw_min:
        return None
    try:
        req_min = int(raw_min)
    except ValueError:
        return None
    if req_min <= 0:
        return None
    try:
        loaded_n_ctx = local_model_service.get_loaded_n_ctx()
    except Exception:
        loaded_n_ctx = None
    if isinstance(loaded_n_ctx, int) and 0 < loaded_n_ctx < req_min:
        return f"loaded_n_ctx={loaded_n_ctx};requested_min={req_min}"
    return None


def get_recent_v1_requests() -> List[Dict[str, Any]]:
    return list(_RECENT_V1_REQUESTS)

# ── Cloud provider model catalogs (short curated lists) ─────────────────────
# Mirrors the frontend settings.tsx provider model lists.

_CLOUD_MODELS: Dict[str, List[str]] = {
    "anthropic": [
        "claude-sonnet-4-20250514",
        "claude-opus-4-20250514",
        "claude-3-5-haiku-20241022",
    ],
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "o1-preview"],
    "google": ["gemini-2.0-flash", "gemini-2.0-pro", "gemini-1.5-flash"],
    "bedrock": [
        "anthropic.claude-3-sonnet",
        "anthropic.claude-3-haiku",
        "amazon.titan-text-express",
    ],
    # Ollama models are discovered dynamically via list_models().
}

_KNOWN_PREFIXES = ("anthropic", "google", "openai_compat", "openai", "bedrock", "ollama")


# ── Request / Response models ────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None

class ChatCompletionRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2048
    top_p: Optional[float] = 1.0
    stream: Optional[bool] = False
    stop: Optional[Any] = None
    frequency_penalty: Optional[float] = 0.0
    presence_penalty: Optional[float] = 0.0
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    parallel_tool_calls: Optional[bool] = None
    grammar: Optional[str] = None
    response_format: Optional[Dict[str, Any]] = None
    stream_options: Optional[Dict[str, Any]] = None


class CompletionRequest(BaseModel):
    """OpenAI-compatible /v1/completions request.

    Supports Fill-in-the-Middle (FIM) via the ``suffix`` parameter.
    IDE extensions (Continue.dev, Tabby, Cody, etc.) send a ``prompt``
    containing code before the cursor and ``suffix`` with code after it.
    """
    model_config = {"protected_namespaces": ()}

    model: str
    prompt: str = ""
    suffix: Optional[str] = None
    max_tokens: Optional[int] = 128
    temperature: Optional[float] = 0.2
    top_p: Optional[float] = 0.95
    stream: Optional[bool] = False
    stop: Optional[Any] = None
    echo: Optional[bool] = False
    n: Optional[int] = 1


# ── Model resolution ────────────────────────────────────────────────────────

def _resolve_model(model_name: str) -> Optional[Dict]:
    """Find a catalog entry or installed custom GGUF by id, stem, or filename."""
    name_lower = model_name.lower().strip()
    if name_lower.startswith("local:"):
        name_lower = name_lower[len("local:"):].strip()

    # Direct id match in catalog
    for entry in LOCAL_MODEL_CATALOG:
        if entry["id"] == name_lower:
            return entry

    # Check installed models (including custom non-catalog GGUF files) before
    # fuzzy/substring catalog matching so exact custom IDs/filenames win.
    try:
        from services.model_manager import model_manager
        installed_list = model_manager.list_installed()
    except Exception:
        installed_list = []

    stripped_custom = (
        name_lower[len("custom-"):] if name_lower.startswith("custom-") else name_lower
    )
    for inst in installed_list:
        inst_id = (inst.get("id") or "").lower()
        inst_fn = (inst.get("filename") or "").lower()
        inst_stem = Path(inst_fn).stem.lower() if inst_fn else ""
        inst_slug = inst_stem.replace(" ", "-")
        candidates = {
            inst_id,
            inst_fn,
            inst_stem,
            inst_slug,
            f"custom-{inst_slug}",
            f"custom-{inst_id}",
        }
        if name_lower in candidates or stripped_custom in candidates:
            # If it's a catalog model, return the full catalog entry
            for entry in LOCAL_MODEL_CATALOG:
                if entry["id"] == inst_id:
                    return entry
            return {
                "id": inst_id or inst_slug,
                "name": inst.get("name") or inst_stem or model_name,
                "family": inst.get("family", "custom"),
                "provider": inst.get("provider", "Custom"),
                "hf_filename": inst.get("filename"),
                "gguf_path": inst.get("path"),
                "is_custom": True,
            }

    # Fuzzy: match against catalog id with/without dots, dashes
    normalized = name_lower.replace("-", "").replace(".", "").replace(" ", "")
    for entry in LOCAL_MODEL_CATALOG:
        entry_norm = entry["id"].replace("-", "").replace(".", "").replace(" ", "")
        if entry_norm == normalized:
            return entry

    # Substring match (e.g. "qwen3.5" matches first qwen3.5 entry)
    for entry in LOCAL_MODEL_CATALOG:
        if name_lower in entry["id"] or name_lower in entry["name"].lower():
            return entry

    return None


def _generate_id(prefix: str = "chatcmpl") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


# ── Provider dispatch helpers ────────────────────────────────────────────────

def _parse_provider(model_name: str) -> Tuple[str, str]:
    """Return (provider, clean_model_id).

    Provider is one of: anthropic | google | openai | bedrock | ollama | local.
    """
    for prefix in _KNOWN_PREFIXES:
        if model_name.startswith(f"{prefix}:"):
            return prefix, model_name[len(prefix) + 1:]
    return "local", model_name


def _require_v1_access(http_request: Request) -> None:
    """Allow /v1 access for authenticated internal clients or when the local server is enabled."""
    if getattr(http_request.state, "vesper_internal_client", False) is True:
        return
    from routers.local_models import is_local_server_enabled

    if not is_local_server_enabled():
        raise HTTPException(
            status_code=503,
            detail="Local OpenAI /v1 server is disabled in Settings -> Developer.",
        )


def _redact_messages_including_tools(
    messages: List[Dict[str, Any]],
    dlp_service: Any,
    policy: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Redact message content and string assistant tool_call arguments without mutating input."""
    redacted_messages, dlp_summary = dlp_service.redact_messages(messages, policy=policy)
    counts_by_category: Dict[str, int] = dict(dlp_summary.get("counts_by_category") or {})

    for msg in redacted_messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if not isinstance(args, str) or not args:
                continue
            res = dlp_service.scan_and_redact(args, policy=policy)
            if res.total_redactions > 0:
                fn["arguments"] = res.redacted_text
                for cat, cnt in res.counts_by_category.items():
                    counts_by_category[cat] = counts_by_category.get(cat, 0) + cnt

    total = sum(counts_by_category.values())
    combined_summary: Dict[str, Any] = {
        "total_redactions": total,
        "total": total,
        "categories": sorted(counts_by_category.keys()),
        "counts_by_category": counts_by_category,
    }
    return redacted_messages, combined_summary


def _emit_openai_chunk(
    completion_id: str,
    model_id: str,
    created: int,
    content: str = "",
    finish_reason: Optional[str] = None,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Serialize a single OpenAI SSE chat.completion.chunk to ``data: {...}\\n\\n``."""
    delta: Dict[str, Any] = {}
    if content:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    chunk: Dict[str, Any] = {
        "id": completion_id,
        "created": created,
        "model": model_id,
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
    return f"data: {json.dumps(chunk)}\n\n"


# ── FIM (Fill-in-the-Middle) helpers ─────────────────────────────────────────

# FIM token formats by model family.  When a model supports FIM natively we
# wrap the prompt/suffix with the model's own special tokens.  For models
# without native FIM we fall back to an instruction-style prompt.
_FIM_TOKENS = {
    "qwen":   {"prefix": "<|fim_prefix|>", "suffix": "<|fim_suffix|>", "middle": "<|fim_middle|>"},
    "deepseek": {"prefix": "<|fim▁begin|>", "suffix": "<|fim▁hole|>", "middle": "<|fim▁end|>"},
    "starcoder": {"prefix": "<fim_prefix>", "suffix": "<fim_suffix>", "middle": "<fim_middle>"},
    "codellama": {"prefix": "<PRE>", "suffix": " <SUF>", "middle": " <MID>"},
}


def _build_fim_prompt(prompt: str, suffix: str, model_family: str) -> str:
    """Build a Fill-in-the-Middle prompt using model-specific tokens.

    If the model family has known FIM tokens, use them.
    Otherwise fall back to a plain instruction format that still
    produces reasonable completions.
    """
    family_lower = (model_family or "").lower()
    for key, tokens in _FIM_TOKENS.items():
        if key in family_lower:
            return (
                f"{tokens['prefix']}{prompt}"
                f"{tokens['suffix']}{suffix}"
                f"{tokens['middle']}"
            )

    # Fallback: no special tokens — just concatenate with a hint
    return f"{prompt}"


async def _resolve_model_and_load(
    model_name: str,
    *,
    allow_model_switch_while_interactive: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve a model name to catalog/custom entry and ensure llama-server is loaded.

    Returns ``(catalog_entry, model_config)`` or raises ``HTTPException``.
    """
    catalog_entry = _resolve_model(model_name)
    if not catalog_entry:
        raise HTTPException(404, f"Model '{model_name}' not found in catalog or installed models")

    from services.model_manager import model_manager
    is_custom = bool(catalog_entry.get("is_custom"))
    gguf_path = catalog_entry.get("gguf_path")

    if is_custom and gguf_path and Path(gguf_path).is_file():
        pass
    elif not model_manager.is_installed(catalog_entry["id"]):
        raise HTTPException(
            404,
            f"Model '{catalog_entry['id']}' is in the catalog but not downloaded. "
            "Download it from the Model Hub first.",
        )

    if not local_model_service.is_runtime_available():
        raise HTTPException(503, "llama-server runtime is not installed")

    model_config = {
        "model_metadata": {
            "runtime": "llama-server",
            "hf_filename": catalog_entry.get("hf_filename"),
            "gguf_path": gguf_path,
        }
    }
    try:
        await local_model_service.ensure_loaded(
            catalog_entry["id"],
            model_config=model_config,
            allow_model_switch_while_interactive=allow_model_switch_while_interactive,
        )
    except RuntimeError as exc:
        if "interactive chat" in str(exc).lower():
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                headers={"Retry-After": "5"},
            ) from exc
        raise
    return catalog_entry, model_config


# ── GET /v1/models ───────────────────────────────────────────────────────────

@router.get("/v1/models")
async def list_models(http_request: Request, db=Depends(get_database)):
    """List all available models in OpenAI format.

    Includes:
    - Installed local GGUF models (from catalog + manually added)
    - Cloud provider models for each saved provider key
    - Ollama models discovered from a running local Ollama server
    """
    _require_v1_access(http_request)

    from services.model_manager import model_manager
    from services.cloud_provider_service import CloudProviderService

    models: List[Dict[str, Any]] = []
    seen_ids: set = set()

    # ── Local catalog models ─────────────────────────────────────────────────
    for entry in LOCAL_MODEL_CATALOG:
        if model_manager.is_installed(entry["id"]):
            seen_ids.add(entry["id"])
            models.append({
                "id": entry["id"],
                "object": "model",
                "created": 0,
                "owned_by": entry.get("provider", "local"),
                "permission": [],
                "root": entry["id"],
                "parent": None,
            })

    # Manually-added models (not in catalog)
    for installed in model_manager.list_installed():
        mid = installed["id"]
        if mid not in seen_ids:
            models.append({
                "id": mid,
                "object": "model",
                "created": 0,
                "owned_by": installed.get("provider", "Custom"),
                "permission": [],
                "root": mid,
                "parent": None,
            })

    # ── Cloud provider models ────────────────────────────────────────────────
    svc = CloudProviderService(db)
    for provider, model_list in _CLOUD_MODELS.items():
        try:
            creds = await svc.get_credentials(provider)
            if not creds:
                continue
            # At least one real credential must be present.
            has_cred = bool(
                creds.get("api_key")
                or creds.get("aws_access_key_id")
                or creds.get("base_url")
            )
            if not has_cred:
                continue
            for m in model_list:
                full_id = f"{provider}:{m}"
                if full_id not in seen_ids:
                    seen_ids.add(full_id)
                    models.append({
                        "id": full_id,
                        "object": "model",
                        "created": 0,
                        "owned_by": provider,
                        "permission": [],
                        "root": full_id,
                        "parent": None,
                    })
        except Exception:
            logger.debug("Could not fetch %s credentials for /v1/models", provider)

    # ── Ollama models (dynamic) ──────────────────────────────────────────────
    try:
        from services.cloud_provider_service import CloudProviderService as _CPS
        ollama_creds = await svc.get_credentials("ollama")
        ollama_base = (ollama_creds or {}).get("base_url")

        from services.ollama_direct_service import OllamaDirectService
        ollama_svc = OllamaDirectService()
        ollama_models = await ollama_svc.list_models(base_url=ollama_base)
        for m in ollama_models:
            name = m.get("name") or m.get("model") or ""
            if not name:
                continue
            full_id = f"ollama:{name}"
            if full_id not in seen_ids:
                seen_ids.add(full_id)
                models.append({
                    "id": full_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "ollama",
                    "permission": [],
                    "root": full_id,
                    "parent": None,
                })
    except Exception:
        # Ollama not running or not configured — non-fatal.
        pass

    return {"object": "list", "data": models}


# ── POST /v1/chat/completions ────────────────────────────────────────────────

@router.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
    response: Response,
    db=Depends(get_database),
):
    """OpenAI-compatible chat completions endpoint.

    Routes by model-id prefix to the appropriate provider.
    Bare model names use the local llama-cpp path.
    """
    _require_v1_access(http_request)

    include_thinking = http_request.query_params.get("include_thinking", "").lower() in ("true", "1", "yes")
    client_name = (http_request.headers.get("X-Vesper-Client") or "external").strip() or "external"

    provider, clean_model = _parse_provider(request.model)
    messages: List[Dict[str, Any]] = []
    for m in request.messages:
        msg_dict: Dict[str, Any] = {"role": m.role, "content": m.content}
        if m.name is not None:
            msg_dict["name"] = m.name
        if m.tool_call_id is not None:
            msg_dict["tool_call_id"] = m.tool_call_id
        if m.tool_calls is not None:
            msg_dict["tool_calls"] = m.tool_calls
        messages.append(msg_dict)
    completion_id = _generate_id()
    created = int(time.time())

    # ── Cloud provider path ──────────────────────────────────────────────────
    if provider != "local":
        from services.cloud_provider_service import CloudProviderService
        from services.model_dispatcher import _resolve_target_url
        from services import dlp_service, net_guard

        svc = CloudProviderService(db)
        creds = await svc.get_credentials(provider)
        if not creds:
            raise HTTPException(
                status_code=401,
                detail=f"No saved credentials for provider '{provider}'. "
                       "Add a key in Settings → AI Providers.",
            )

        dlp_redactions = 0
        target_url = _resolve_target_url(provider, creds)
        if target_url:
            try:
                net_guard.assert_egress_allowed(target_url, purpose=f"v1_proxy:{provider}")
            except net_guard.EgressBlockedError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc

            if not net_guard.is_loopback_url(target_url):
                dlp_settings = dlp_service.get_dlp_settings()
                if dlp_settings.get("enabled", True):
                    messages, dlp_summary = _redact_messages_including_tools(
                        messages, dlp_service, dlp_settings
                    )
                    dlp_redactions = int(dlp_summary.get("total_redactions", 0))
                    if dlp_redactions > 0:
                        _emit_v1_dlp_audit(provider, request.model, dlp_summary)

        # Build the adapter's stream iterator
        try:
            stream_iter = await _cloud_stream_iter(
                provider=provider,
                clean_model=clean_model,
                creds=creds,
                messages=messages,
                request=request,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(502, f"Provider error: {exc}") from exc

        if request.stream:
            return StreamingResponse(
                _stream_cloud_chat(
                    stream_iter,
                    completion_id,
                    request.model,
                    created,
                    provider=provider,
                    dlp_redactions=dlp_redactions,
                    client_name=client_name,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Vesper-DLP-Redactions": str(dlp_redactions),
                },
            )
        else:
            response.headers["X-Vesper-DLP-Redactions"] = str(dlp_redactions)
            return await _sync_cloud_chat(
                stream_iter,
                completion_id,
                request.model,
                created,
                provider=provider,
                dlp_redactions=dlp_redactions,
                client_name=client_name,
            )

    # ── Local llama-server path ──────────────────────────────────────────────
    is_bg = http_request.headers.get("X-Vesper-Background") == "1"
    catalog_entry, model_config = await _resolve_model_and_load(
        request.model,
        allow_model_switch_while_interactive=(not is_bg),
    )
    ctx_warning = _build_context_warning_header(http_request)

    if request.stream:
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if ctx_warning:
            headers["X-Vesper-Context-Warning"] = ctx_warning
        return StreamingResponse(
            _stream_chat(
                messages, request, completion_id, created, catalog_entry["id"],
                include_thinking, model_config, client_name=client_name,
            ),
            media_type="text/event-stream",
            headers=headers,
        )
    else:
        if ctx_warning:
            response.headers["X-Vesper-Context-Warning"] = ctx_warning
        return await _sync_chat(
            messages, request, completion_id, created, catalog_entry["id"],
            include_thinking, model_config, client_name=client_name,
        )


async def _cloud_stream_iter(
    *,
    provider: str,
    clean_model: str,
    creds: Dict[str, Any],
    messages: List[Dict[str, Any]],
    request: ChatCompletionRequest,
) -> AsyncIterator[Dict[str, Any]]:
    """Build and return the provider-specific normalized stream iterator."""
    stop = request.stop
    if isinstance(stop, str):
        stop = [stop]

    kwargs: Dict[str, Any] = dict(
        model_id=clean_model,
        max_tokens=request.max_tokens or 2048,
        temperature=request.temperature or 0.7,
        top_p=request.top_p or 1.0,
        stop=stop or None,
    )

    tool_kwargs: Dict[str, Any] = {}
    if request.tools is not None:
        tool_kwargs["tools"] = request.tools
    if request.tool_choice is not None:
        tool_kwargs["tool_choice"] = request.tool_choice

    if provider == "anthropic":
        api_key = creds.get("api_key") or ""
        if not api_key:
            raise HTTPException(401, "Anthropic API key not configured")
        from services.anthropic_direct_service import AnthropicDirectService
        svc = AnthropicDirectService()
        return svc.stream_chat(messages, api_key=api_key, **kwargs, **tool_kwargs)

    if provider == "openai":
        api_key = creds.get("api_key") or ""
        if not api_key:
            raise HTTPException(401, "OpenAI API key not configured")
        from services.openai_direct_service import OpenAIDirectService
        svc = OpenAIDirectService()
        return svc.stream_chat(messages, api_key=api_key, **kwargs, **tool_kwargs)

    if provider == "google":
        api_key = creds.get("api_key") or ""
        if not api_key:
            raise HTTPException(401, "Google API key not configured")
        from services.google_direct_service import GoogleDirectService
        svc = GoogleDirectService()
        return svc.stream_chat(messages, api_key=api_key, **kwargs, **tool_kwargs)

    if provider == "bedrock":
        aws_key = creds.get("aws_access_key_id") or ""
        aws_secret = creds.get("aws_secret_access_key") or ""
        if not (aws_key and aws_secret):
            raise HTTPException(401, "AWS Bedrock credentials not configured")
        from services.universal_model_adapter import UniversalModelAdapter
        adapter = UniversalModelAdapter(bedrock_credentials=creds)
        return adapter.stream_chat(messages, model_id=clean_model, **{
            k: v for k, v in kwargs.items() if k != "model_id"
        })

    if provider == "ollama":
        base_url = creds.get("base_url")
        from services.ollama_direct_service import OllamaDirectService
        svc = OllamaDirectService()
        return svc.stream_chat(messages, base_url=base_url, **kwargs)

    if provider == "openai_compat":
        base_url = creds.get("base_url")
        if not base_url:
            raise HTTPException(401, "OpenAI-compatible base_url not configured")
        api_key = creds.get("api_key") or None  # optional for keyless servers
        from services.openai_direct_service import OpenAIDirectService
        svc = OpenAIDirectService()
        return svc.stream_chat(messages, api_key=api_key, base_url=base_url, **kwargs, **tool_kwargs)

    raise HTTPException(400, f"Unknown provider: {provider!r}")


async def _stream_cloud_chat(
    stream_iter: AsyncIterator[Dict[str, Any]],
    completion_id: str,
    model_id: str,
    created: int,
    *,
    provider: str = "cloud",
    dlp_redactions: int = 0,
    client_name: str = "external",
):
    """Convert normalized provider events to OpenAI SSE chunks."""
    t0 = time.monotonic()
    out_tokens = 0
    prompt_tokens = 0
    async for event in stream_iter:
        if event["type"] == "delta":
            out_tokens += 1
            yield _emit_openai_chunk(completion_id, model_id, created, content=event["content"])
        elif event["type"] == "tool_calls":
            yield _emit_openai_chunk(
                completion_id,
                model_id,
                created,
                tool_calls=event["tool_calls"],
            )
        elif event["type"] == "done":
            usage = event.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            if usage.get("completion_tokens"):
                out_tokens = int(usage["completion_tokens"])
            yield _emit_openai_chunk(
                completion_id, model_id, created,
                finish_reason=event.get("finish_reason", "stop"),
            )
    record_v1_request(
        endpoint="/v1/chat/completions",
        model=model_id,
        prompt_tokens=prompt_tokens,
        completion_tokens=out_tokens,
        latency_ms=int((time.monotonic() - t0) * 1000),
        dlp_redactions=dlp_redactions,
        provider=provider,
    )
    _emit_v1_audit(
        "/v1/chat/completions",
        model_id,
        provider,
        stream=True,
        dlp_redactions=dlp_redactions,
        client_name=client_name,
    )
    yield "data: [DONE]\n\n"


async def _sync_cloud_chat(
    stream_iter: AsyncIterator[Dict[str, Any]],
    completion_id: str,
    model_id: str,
    created: int,
    *,
    provider: str = "cloud",
    dlp_redactions: int = 0,
    client_name: str = "external",
) -> Dict[str, Any]:
    """Accumulate the normalized stream and return a single chat.completion."""
    t0 = time.monotonic()
    content_parts: List[str] = []
    accumulated_tool_calls: Dict[int, Dict[str, Any]] = {}
    finish_reason = "stop"
    usage: Dict[str, int] = {}

    async for event in stream_iter:
        if event["type"] == "delta":
            content_parts.append(event["content"])
        elif event["type"] == "tool_calls":
            for tc_delta in event.get("tool_calls") or []:
                if not isinstance(tc_delta, dict):
                    continue
                idx = int(tc_delta.get("index", 0) or 0)
                entry = accumulated_tool_calls.setdefault(
                    idx,
                    {"id": "", "type": "", "function": {"name": "", "arguments": ""}},
                )
                if tc_delta.get("id"):
                    entry["id"] += str(tc_delta["id"])
                if tc_delta.get("type"):
                    entry["type"] += str(tc_delta["type"])
                fn_delta = tc_delta.get("function")
                if isinstance(fn_delta, dict):
                    if fn_delta.get("name"):
                        entry["function"]["name"] += str(fn_delta["name"])
                    if fn_delta.get("arguments"):
                        entry["function"]["arguments"] += str(fn_delta["arguments"])
        elif event["type"] == "done":
            finish_reason = event.get("finish_reason", "stop")
            usage = event.get("usage", {})

    record_v1_request(
        endpoint="/v1/chat/completions",
        model=model_id,
        prompt_tokens=int((usage or {}).get("prompt_tokens", 0) or 0),
        completion_tokens=int((usage or {}).get("completion_tokens", 0) or 0),
        latency_ms=int((time.monotonic() - t0) * 1000),
        dlp_redactions=dlp_redactions,
        provider=provider,
    )
    _emit_v1_audit(
        "/v1/chat/completions",
        model_id,
        provider,
        stream=False,
        dlp_redactions=dlp_redactions,
        client_name=client_name,
    )

    full_content = "".join(content_parts)
    if accumulated_tool_calls:
        tool_calls_list: List[Dict[str, Any]] = []
        for idx in sorted(accumulated_tool_calls.keys()):
            tc = accumulated_tool_calls[idx]
            if not tc["type"]:
                tc["type"] = "function"
            if not tc["id"]:
                tc["id"] = f"call_{uuid.uuid4().hex[:24]}"
            tool_calls_list.append(tc)
        message: Dict[str, Any] = {
            "role": "assistant",
            "content": full_content or None,
            "tool_calls": tool_calls_list,
        }
        finish_reason = "tool_calls"
    else:
        message = {"role": "assistant", "content": full_content}

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": usage,
    }


def _is_forced_tool_choice(tool_choice: Optional[Any]) -> bool:
    if tool_choice == "required" or isinstance(tool_choice, dict):
        return True
    if isinstance(tool_choice, str) and tool_choice.strip() not in ("", "auto", "none"):
        return True
    return False


def _resolve_local_tool_params(
    req: ChatCompletionRequest,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Any], Optional[str]]:
    """Resolve tools, tool_choice, and optional custom grammar for llama-server.

    Note: ``llama-server --jinja`` generates its own internal grammar from ``tools`` +
    ``tool_choice`` and rejects requests containing both ``tools`` and ``grammar``.
    """
    if not req.tools or req.tool_choice == "none":
        return (None, "none" if req.tool_choice == "none" else None, req.grammar)

    if req.grammar is not None:
        return (None, None, req.grammar)

    return (req.tools, req.tool_choice, None)


def _parsed_calls_to_openai(parsed_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert normalized ``{"tool", "arguments"}`` dicts into OpenAI ``tool_calls`` objects."""
    return [
        {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": tc["tool"],
                "arguments": json.dumps(tc.get("arguments") or {}),
            },
        }
        for tc in parsed_calls
    ]


def _maybe_tool_call_prefix(text: str) -> bool:
    """Return True if buffered text looks like it is or could become a JSON/<tool_call> block."""
    stripped = text.lstrip()
    if not stripped:
        return True
    if stripped.startswith("{") or stripped.startswith("["):
        return True
    lower = stripped.lower()
    tag = "<tool_call>"
    if len(lower) < len(tag):
        return tag.startswith(lower)
    return lower.startswith("<tool_call")


async def _sync_chat(
    messages: List[Dict],
    req: ChatCompletionRequest,
    completion_id: str,
    created: int,
    model_id: str,
    include_thinking: bool = False,
    model_config: Optional[Dict[str, Any]] = None,
    *,
    client_name: str = "external",
) -> Dict[str, Any]:
    """Non-streaming chat completion via managed llama-server."""
    t0 = time.monotonic()
    eff_tools, eff_tool_choice, eff_grammar = _resolve_local_tool_params(req)

    response = await local_model_service.chat_completion(
        model_id=model_id,
        messages=messages,
        max_tokens=req.max_tokens or 2048,
        temperature=req.temperature if req.temperature is not None else 0.7,
        top_p=req.top_p if req.top_p is not None else 1.0,
        stop=req.stop,
        frequency_penalty=req.frequency_penalty or 0.0,
        presence_penalty=req.presence_penalty or 0.0,
        tools=eff_tools,
        tool_choice=eff_tool_choice,
        grammar=eff_grammar,
        response_format=req.response_format,
        model_config=model_config,
    )

    response["id"] = completion_id
    response["created"] = created
    response["model"] = model_id
    response["object"] = "chat.completion"

    allowed_names = (
        [_extract_tool_name(t) for t in eff_tools if _extract_tool_name(t)]
        if eff_tools
        else None
    )

    # Strip <think> tags and apply fallback tool_call repair when small models emit text tool calls
    for choice in response.get("choices", []):
        msg = choice.get("message", {})
        raw_content = msg.get("content") or ""
        if raw_content and "<think>" in raw_content:
            parsed = parse_think_tags(raw_content)
            msg["content"] = parsed.content
            if include_thinking and parsed.reasoning:
                msg["reasoning"] = parsed.reasoning
        elif include_thinking and msg.get("reasoning_content") and not msg.get("reasoning"):
            msg["reasoning"] = msg["reasoning_content"]

        if msg.get("tool_calls"):
            if choice.get("finish_reason") in (None, "stop"):
                choice["finish_reason"] = "tool_calls"
        elif eff_tools:
            repaired = (
                parse_and_repair_tool_calls(
                    msg["content"],
                    allowed_tools=allowed_names or None,
                )
                if msg.get("content")
                else []
            )
            if not repaired and _is_forced_tool_choice(eff_tool_choice):
                # Grammar-locked fallback retry when --jinja failed to emit a required tool call
                gbnf = schema_to_gbnf(eff_tools, allow_text=False, tool_choice=eff_tool_choice)
                retry_resp = await local_model_service.chat_completion(
                    model_id=model_id,
                    messages=messages,
                    max_tokens=req.max_tokens or 2048,
                    temperature=min(req.temperature if req.temperature is not None else 0.7, 0.2),
                    top_p=req.top_p if req.top_p is not None else 1.0,
                    stop=req.stop,
                    grammar=gbnf,
                    model_config=model_config,
                )
                retry_msg = ((retry_resp.get("choices") or [{}])[0]).get("message") or {}
                retry_content = parse_think_tags(retry_msg.get("content") or "").content
                if retry_content:
                    repaired = parse_and_repair_tool_calls(
                        retry_content,
                        allowed_tools=allowed_names or None,
                    )
            if repaired:
                msg["tool_calls"] = _parsed_calls_to_openai(repaired)
                msg["content"] = None
                choice["finish_reason"] = "tool_calls"

    usage = response.get("usage") or {}
    record_v1_request(
        endpoint="/v1/chat/completions",
        model=model_id,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        latency_ms=int((time.monotonic() - t0) * 1000),
        provider="local",
    )
    _emit_v1_audit(
        "/v1/chat/completions",
        model_id,
        "local",
        stream=False,
        dlp_redactions=0,
        client_name=client_name,
    )
    return response


async def _stream_chat(
    messages: List[Dict],
    req: ChatCompletionRequest,
    completion_id: str,
    created: int,
    model_id: str,
    include_thinking: bool = False,
    model_config: Optional[Dict[str, Any]] = None,
    *,
    client_name: str = "external",
):
    """Streaming chat completion as SSE via managed llama-server."""
    t0 = time.monotonic()
    out_tokens = 0
    think_parser = StreamingThinkParser()
    eff_tools, eff_tool_choice, eff_grammar = _resolve_local_tool_params(req)
    allowed_names = (
        [_extract_tool_name(t) for t in eff_tools if _extract_tool_name(t)]
        if eff_tools
        else None
    )

    def _make_chunk(content: str = "", finish_reason=None, delta_extra: Optional[Dict[str, Any]] = None):
        delta: Dict[str, Any] = {}
        if content:
            delta["content"] = content
        if delta_extra:
            delta.update(delta_extra)
        return {
            "id": completion_id,
            "created": created,
            "model": model_id,
            "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }],
        }

    emitted_finish = False
    saw_native_tool_calls = False
    buffering_for_fallback = bool(eff_tools)
    fallback_buffer: List[str] = []
    last_finish_reason: Optional[str] = None

    def _flush_fallback_text() -> str:
        nonlocal buffering_for_fallback
        buffering_for_fallback = False
        joined = "".join(fallback_buffer)
        fallback_buffer.clear()
        return joined

    async for chunk in local_model_service.stream_chat_completion(
        model_id=model_id,
        messages=messages,
        max_tokens=req.max_tokens or 2048,
        temperature=req.temperature if req.temperature is not None else 0.7,
        top_p=req.top_p if req.top_p is not None else 1.0,
        stop=req.stop,
        frequency_penalty=req.frequency_penalty or 0.0,
        presence_penalty=req.presence_penalty or 0.0,
        tools=eff_tools,
        tool_choice=eff_tool_choice,
        grammar=eff_grammar,
        response_format=req.response_format,
        model_config=model_config,
    ):
        choice = (chunk.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        text = delta.get("content") or ""
        finish_reason = choice.get("finish_reason")
        if finish_reason:
            last_finish_reason = finish_reason

        if delta.get("tool_calls"):
            saw_native_tool_calls = True
            buffering_for_fallback = False
            yield f"data: {json.dumps(_make_chunk(delta_extra={'tool_calls': delta['tool_calls']}))}\n\n"

        if include_thinking and delta.get("reasoning_content"):
            out_tokens += 1
            yield f"data: {json.dumps(_make_chunk(delta['reasoning_content']))}\n\n"

        if text:
            out_tokens += 1
            for kind, seg in think_parser.feed(text):
                if kind == "content" and seg:
                    if buffering_for_fallback and not saw_native_tool_calls:
                        fallback_buffer.append(seg)
                        combined = "".join(fallback_buffer)
                        if not _maybe_tool_call_prefix(combined):
                            flushed = _flush_fallback_text()
                            if flushed:
                                yield f"data: {json.dumps(_make_chunk(flushed))}\n\n"
                    else:
                        yield f"data: {json.dumps(_make_chunk(seg))}\n\n"
                elif kind == "thinking" and seg and include_thinking:
                    yield f"data: {json.dumps(_make_chunk(seg))}\n\n"

        if finish_reason:
            for kind, seg in think_parser.finish():
                if kind == "content" and seg:
                    if buffering_for_fallback and not saw_native_tool_calls:
                        fallback_buffer.append(seg)
                    else:
                        yield f"data: {json.dumps(_make_chunk(seg))}\n\n"
                elif kind == "thinking" and seg and include_thinking:
                    yield f"data: {json.dumps(_make_chunk(seg))}\n\n"

            if buffering_for_fallback and fallback_buffer and not saw_native_tool_calls:
                buffered_text = _flush_fallback_text()
                repaired = parse_and_repair_tool_calls(
                    buffered_text,
                    allowed_tools=allowed_names or None,
                )
                if repaired:
                    openai_calls = _parsed_calls_to_openai(repaired)
                    for idx, tc in enumerate(openai_calls):
                        tc_delta = {"index": idx, **tc}
                        yield f"data: {json.dumps(_make_chunk(delta_extra={'tool_calls': [tc_delta]}))}\n\n"
                    finish_reason = "tool_calls"
                elif buffered_text:
                    yield f"data: {json.dumps(_make_chunk(buffered_text))}\n\n"
            elif saw_native_tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"

            yield f"data: {json.dumps(_make_chunk(finish_reason=finish_reason))}\n\n"
            emitted_finish = True
            break

    if not emitted_finish:
        for kind, seg in think_parser.finish():
            if kind == "content" and seg:
                if buffering_for_fallback and not saw_native_tool_calls:
                    fallback_buffer.append(seg)
                else:
                    yield f"data: {json.dumps(_make_chunk(seg))}\n\n"
            elif kind == "thinking" and seg and include_thinking:
                yield f"data: {json.dumps(_make_chunk(seg))}\n\n"

        if buffering_for_fallback and fallback_buffer and not saw_native_tool_calls:
            buffered_text = _flush_fallback_text()
            repaired = parse_and_repair_tool_calls(
                buffered_text,
                allowed_tools=allowed_names or None,
            )
            if repaired:
                openai_calls = _parsed_calls_to_openai(repaired)
                for idx, tc in enumerate(openai_calls):
                    tc_delta = {"index": idx, **tc}
                    yield f"data: {json.dumps(_make_chunk(delta_extra={'tool_calls': [tc_delta]}))}\n\n"
                yield f"data: {json.dumps(_make_chunk(finish_reason='tool_calls'))}\n\n"
                emitted_finish = True
            elif buffered_text:
                yield f"data: {json.dumps(_make_chunk(buffered_text))}\n\n"

    if not emitted_finish and saw_native_tool_calls:
        yield f"data: {json.dumps(_make_chunk(finish_reason=last_finish_reason or 'tool_calls'))}\n\n"

    record_v1_request(
        endpoint="/v1/chat/completions",
        model=model_id,
        completion_tokens=out_tokens,
        latency_ms=int((time.monotonic() - t0) * 1000),
        provider="local",
    )
    _emit_v1_audit(
        "/v1/chat/completions",
        model_id,
        "local",
        stream=True,
        dlp_redactions=0,
        client_name=client_name,
    )
    yield "data: [DONE]\n\n"


# ── POST /v1/completions ────────────────────────────────────────────────────
# Text / FIM completions for inline autocomplete (Copilot-style plugins)

@router.post("/v1/completions")
async def completions(request: CompletionRequest, http_request: Request):
    """OpenAI-compatible text completions endpoint with FIM support.

    Used by IDE extensions for inline code autocomplete:
    - ``prompt``: Code before the cursor
    - ``suffix``: Code after the cursor (triggers FIM mode)
    - Response contains the generated text to insert at the cursor position

    Compatible with: Continue.dev, Tabby, Cody, llama.cpp server clients.
    """
    _require_v1_access(http_request)

    is_bg = http_request.headers.get("X-Vesper-Background") == "1"
    catalog_entry, model_config = await _resolve_model_and_load(
        request.model,
        allow_model_switch_while_interactive=(not is_bg),
    )

    # Build the effective prompt (FIM or plain)
    if request.suffix:
        effective_prompt = _build_fim_prompt(
            request.prompt, request.suffix, catalog_entry.get("family", "")
        )
        # Add FIM middle token as a stop sequence so the model stops filling
        family_lower = (catalog_entry.get("family", "") or "").lower()
        fim_stop = None
        for key, tokens in _FIM_TOKENS.items():
            if key in family_lower:
                # Stop at end-of-text or common terminators
                fim_stop = [tokens.get("suffix", ""), "\n\n\n"]
                break
    else:
        effective_prompt = request.prompt
        fim_stop = None

    # Merge stop sequences
    stop = request.stop or []
    if isinstance(stop, str):
        stop = [stop]
    if fim_stop:
        stop = list(set(stop + fim_stop))
    stop = stop or None

    completion_id = _generate_id("cmpl")
    created = int(time.time())
    model_id = catalog_entry["id"]

    if request.stream:
        return StreamingResponse(
            _stream_completion(
                effective_prompt, request, completion_id, created, model_id, stop, model_config
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    else:
        return await _sync_completion(
            effective_prompt, request, completion_id, created, model_id, stop, model_config
        )


async def _sync_completion(
    prompt: str,
    req: CompletionRequest,
    completion_id: str,
    created: int,
    model_id: str,
    stop: Optional[List[str]],
    model_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Non-streaming text completion via managed llama-server."""
    t0 = time.monotonic()
    response = await local_model_service.text_completion(
        model_id=model_id,
        prompt=prompt,
        max_tokens=req.max_tokens or 128,
        temperature=req.temperature if req.temperature is not None else 0.2,
        top_p=req.top_p if req.top_p is not None else 0.95,
        stop=stop,
        echo=bool(req.echo),
        model_config=model_config,
    )

    text = ""
    if "choices" in response and response["choices"]:
        text = response["choices"][0].get("text", "")

    usage = response.get("usage", {})
    record_v1_request(
        endpoint="/v1/completions",
        model=model_id,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        latency_ms=int((time.monotonic() - t0) * 1000),
        provider="local",
    )
    _emit_v1_audit(
        "/v1/completions",
        model_id,
        "local",
        stream=False,
        dlp_redactions=0,
        client_name="external",
    )

    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "text": text,
                "index": 0,
                "logprobs": None,
                "finish_reason": response.get("choices", [{}])[0].get("finish_reason", "stop"),
            }
        ],
        "usage": usage,
    }


async def _stream_completion(
    prompt: str,
    req: CompletionRequest,
    completion_id: str,
    created: int,
    model_id: str,
    stop: Optional[List[str]],
    model_config: Optional[Dict[str, Any]] = None,
):
    """Streaming text completion as SSE via managed llama-server."""
    t0 = time.monotonic()
    out_tokens = 0

    async for chunk in local_model_service.stream_text_completion(
        model_id=model_id,
        prompt=prompt,
        max_tokens=req.max_tokens or 128,
        temperature=req.temperature if req.temperature is not None else 0.2,
        top_p=req.top_p if req.top_p is not None else 0.95,
        stop=stop,
        echo=bool(req.echo),
        model_config=model_config,
    ):
        choice = (chunk.get("choices") or [{}])[0]
        text = choice.get("text", "")
        finish_reason = choice.get("finish_reason")
        if text:
            out_tokens += 1

        data = {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "text": text,
                    "index": 0,
                    "finish_reason": finish_reason,
                }
            ],
        }
        yield f"data: {json.dumps(data)}\n\n"

        if finish_reason:
            break

    record_v1_request(
        endpoint="/v1/completions",
        model=model_id,
        completion_tokens=out_tokens,
        latency_ms=int((time.monotonic() - t0) * 1000),
        provider="local",
    )
    _emit_v1_audit(
        "/v1/completions",
        model_id,
        "local",
        stream=True,
        dlp_redactions=0,
        client_name="external",
    )
    yield "data: [DONE]\n\n"
