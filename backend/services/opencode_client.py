"""
OpenCode Isolated Config Builder & Async HTTP/SSE Client.

All model traffic from the managed OpenCode sidecar is routed strictly through
Vesper's authenticated loopback ``/v1`` endpoint using a single ``"vesper"``
OpenAI-compatible provider so Airplane Lock, DLP, enterprise policy, and audit
logging apply uniformly across local and cloud models.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from services.coding_engine_base import CodingEngineAdapter

_DEFAULT_ROLE_PROMPTS: Dict[str, str] = {
    "coder": (
        "You are a focused software engineer. Implement clean, minimal, well-typed "
        "changes strictly inside the workspace repository."
    ),
    "tester": (
        "You are a QA and testing engineer. Write and run focused automated tests "
        "verifying behavior, edge cases, and regressions."
    ),
    "reviewer": (
        "You are a read-only senior code reviewer. Inspect changes for correctness, "
        "security issues, missing edge cases, and adherence to repository conventions. "
        "Do not modify files or execute shell commands."
    ),
    "researcher": (
        "You are a read-only codebase researcher. Analyze architecture, dependencies, "
        "and relevant files and report concise findings. Do not modify files or execute "
        "shell commands."
    ),
}


def _strip_vesper_prefix(model_id: str) -> str:
    raw = str(model_id or "").strip()
    if raw.startswith("vesper/"):
        return raw[len("vesper/"):]
    return raw


def _slugify_agent_id(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip()).strip("-").lower()
    return cleaned or fallback


def build_isolated_opencode_config(
    team: Dict[str, Any],
    *,
    v1_base_url: str,
    internal_token: str,
    policy: Dict[str, Any],
    airplane_lock: bool,
    model_catalog_ids: Optional[List[str]] = None,
    unattended: bool = False,
    unattended_allow_shell: bool = False,
    background: bool = False,
) -> Dict[str, Any]:
    """Build a strict, single-provider OpenCode JSON configuration.

    Routes all inference exclusively through the ``"vesper"`` provider pointing
    at ``v1_base_url`` with ``internal_token`` and enforces policy + role-based
    permission lists for both the primary orchestrator and every sub-agent.
    """
    orch_model = _strip_vesper_prefix(
        str(team.get("orchestrator_model_id") or "").strip() or "__DEFAULT__"
    )
    sub_agents = list(team.get("sub_agents") or [])

    allow_shell_policy = bool(policy.get("code_agent_allow_shell", True))
    require_approval = bool(policy.get("require_code_approval", True))
    lock_active = bool(airplane_lock)

    # Collect unique models exposed under the sole "vesper" provider.
    model_ids: List[str] = []

    def _register_model(mid: Optional[str]) -> str:
        clean = _strip_vesper_prefix(str(mid or "").strip()) or orch_model
        if clean not in model_ids:
            model_ids.append(clean)
        return clean

    _register_model(orch_model)
    for sub in sub_agents:
        if isinstance(sub, dict):
            _register_model(sub.get("model_id") or orch_model)
    for extra in model_catalog_ids or []:
        if extra and str(extra).strip():
            _register_model(str(extra))

    models_map: Dict[str, Dict[str, Any]] = {
        mid: {"name": mid, "tools": True} for mid in model_ids
    }

    if unattended:
        orch_edit = "allow"
        orch_bash = "allow" if (allow_shell_policy and unattended_allow_shell) else "deny"
        orch_webfetch = "deny"
    else:
        orch_edit = "ask" if require_approval else "allow"
        orch_bash = (
            "deny"
            if not allow_shell_policy
            else ("ask" if require_approval else "allow")
        )
        orch_webfetch = "deny" if lock_active else "ask"

    agents: Dict[str, Dict[str, Any]] = {
        "orchestrator": {
            "mode": "primary",
            "model": f"vesper/{orch_model}",
            "description": (
                "Primary Vesper orchestrator that plans, edits, and delegates "
                "work across configured sub-agents."
            ),
            "permissions": [
                {"permission": "subagent", "action": "allow", "pattern": "*"},
                {"permission": "edit", "action": orch_edit, "pattern": "*"},
                {"permission": "bash", "action": orch_bash, "pattern": "*"},
                {"permission": "webfetch", "action": orch_webfetch, "pattern": "*"},
                {"permission": "external_directory", "action": "deny", "pattern": "*"},
            ],
        }
    }

    for idx, sub in enumerate(sub_agents):
        if not isinstance(sub, dict):
            continue
        role = str(sub.get("role") or "coder").strip().lower()
        name = str(sub.get("name") or role.title()).strip()
        raw_id = str(sub.get("id") or "").strip()
        agent_key = raw_id or _slugify_agent_id(name, f"{role}-{idx}")
        if agent_key == "orchestrator":
            agent_key = f"sub-{agent_key}-{idx}"

        sub_model = _register_model(sub.get("model_id") or orch_model)
        read_only_role = role in ("reviewer", "researcher")
        can_edit = (not read_only_role) and bool(sub.get("allow_edit", True))
        can_shell = (
            (not read_only_role)
            and bool(sub.get("allow_shell", True))
            and allow_shell_policy
        )

        if unattended:
            sub_edit = "deny" if not can_edit else "allow"
            sub_bash = "allow" if (can_shell and unattended_allow_shell) else "deny"
            sub_webfetch = "deny"
        else:
            sub_edit = "deny" if not can_edit else ("ask" if require_approval else "allow")
            sub_bash = "deny" if not can_shell else ("ask" if require_approval else "allow")
            sub_webfetch = "deny" if lock_active else "ask"

        agents[agent_key] = {
            "mode": "subagent",
            "model": f"vesper/{sub_model}",
            "description": (
                str(sub.get("description") or "").strip()
                or f"{role.title()} sub-agent ({name})"
            ),
            "system": (
                str(sub.get("system_prompt") or "").strip()
                or _DEFAULT_ROLE_PROMPTS.get(role, _DEFAULT_ROLE_PROMPTS["coder"])
            ),
            "permissions": [
                {"permission": "edit", "action": sub_edit, "pattern": "*"},
                {"permission": "bash", "action": sub_bash, "pattern": "*"},
                {"permission": "webfetch", "action": sub_webfetch, "pattern": "*"},
                {"permission": "external_directory", "action": "deny", "pattern": "*"},
            ],
        }

    default_permission = {
        "edit": orch_edit,
        "bash": orch_bash,
        "webfetch": orch_webfetch,
        "external_directory": "deny",
    }

    provider_headers: Dict[str, str] = {
        "X-Vesper-Client": "opencode",
        "X-Vesper-Min-Context": "32768",
    }
    if background:
        provider_headers["X-Vesper-Background"] = "1"

    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"vesper/{orch_model}",
        "permission": default_permission,
        "provider": {
            "vesper": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Vesper Governed Gateway",
                "options": {
                    "baseURL": v1_base_url.rstrip("/"),
                    "apiKey": internal_token,
                    "headers": provider_headers,
                },
                "models": models_map,
            }
        },
        "agents": agents,
    }


def _raise_for_opencode_status(resp: httpx.Response, context: str) -> None:
    if 200 <= resp.status_code < 300:
        return
    snippet = ""
    try:
        snippet = resp.text[:300].strip()
    except Exception:
        snippet = ""
    raise RuntimeError(
        f"OpenCode {context} failed (HTTP {resp.status_code})"
        + (f": {snippet}" if snippet else "")
    )


class OpenCodeClient(CodingEngineAdapter):
    """Async HTTP + SSE client talking to a managed OpenCode server process."""

    engine_id: str = "opencode"

    def __init__(
        self,
        base_url: str,
        *,
        password: Optional[str] = None,
        username: str = "opencode",
        timeout_seconds: float = 120.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.base_url = base_url.rstrip("/")
        headers: Dict[str, str] = {"Accept": "application/json"}
        auth: Optional[httpx.BasicAuth] = None
        if password:
            auth = httpx.BasicAuth(username, password)
            raw_creds = f"{username}:{password}".encode("utf-8")
            encoded = base64.b64encode(raw_creds).decode("ascii")
            headers["Authorization"] = f"Basic {encoded}"

        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            auth=auth,
            headers=headers,
            timeout=httpx.Timeout(timeout_seconds, connect=10.0),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> Dict[str, Any]:
        resp = await self._client.get("/global/health")
        _raise_for_opencode_status(resp, "GET /global/health")
        data = resp.json() if resp.content else {}
        return data if isinstance(data, dict) else {"status": "ok", "raw": data}

    async def create_session(self, title: str) -> Dict[str, Any]:
        resp = await self._client.post("/session", json={"title": title})
        _raise_for_opencode_status(resp, "POST /session")
        data = resp.json() if resp.content else {}
        return data if isinstance(data, dict) else {"raw": data}

    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        agent: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "parts": [{"type": "text", "text": prompt}],
        }
        if agent:
            body["agent"] = agent
        if model:
            body["model"] = {
                "providerID": "vesper",
                "modelID": _strip_vesper_prefix(model),
            }
        resp = await self._client.post(f"/session/{session_id}/message", json=body)
        _raise_for_opencode_status(resp, f"POST /session/{session_id}/message")
        data = resp.json() if resp.content else {}
        return data if isinstance(data, dict) else {"raw": data}

    async def stream_events(self) -> AsyncIterator[Dict[str, Any]]:
        event_name: Optional[str] = None
        data_lines: List[str] = []

        async with self._client.stream(
            "GET",
            "/global/event",
            headers={"Accept": "text/event-stream"},
            timeout=None,
        ) as resp:
            _raise_for_opencode_status(resp, "GET /global/event")
            async for raw_line in resp.aiter_lines():
                line = raw_line.rstrip("\r")
                if line == "":
                    if data_lines:
                        raw_data = "\n".join(data_lines)
                        data_lines.clear()
                        try:
                            parsed = json.loads(raw_data)
                            if isinstance(parsed, dict):
                                if event_name and "type" not in parsed:
                                    parsed = {**parsed, "type": event_name}
                                yield parsed
                            else:
                                yield {
                                    "type": event_name or "message",
                                    "data": parsed,
                                }
                        except json.JSONDecodeError:
                            yield {
                                "type": event_name or "message",
                                "raw": raw_data,
                            }
                    event_name = None
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:"):].lstrip(" "))

            if data_lines:
                raw_data = "\n".join(data_lines)
                try:
                    parsed = json.loads(raw_data)
                    if isinstance(parsed, dict):
                        if event_name and "type" not in parsed:
                            parsed = {**parsed, "type": event_name}
                        yield parsed
                    else:
                        yield {"type": event_name or "message", "data": parsed}
                except json.JSONDecodeError:
                    yield {"type": event_name or "message", "raw": raw_data}

    async def respond_permission(
        self,
        session_id: str,
        permission_id: str,
        *,
        decision: str,
    ) -> Dict[str, Any]:
        norm = str(decision or "").strip().lower()
        response_val = {"allow": "once", "deny": "reject"}.get(norm, norm)
        resp = await self._client.post(
            f"/session/{session_id}/permissions/{permission_id}",
            json={"response": response_val},
        )
        _raise_for_opencode_status(
            resp, f"POST /session/{session_id}/permissions/{permission_id}"
        )
        data = resp.json() if resp.content else {"ok": True}
        return data if isinstance(data, dict) else {"raw": data}

    async def get_diff(self, session_id: str) -> Dict[str, Any]:
        resp = await self._client.get(f"/session/{session_id}/diff")
        _raise_for_opencode_status(resp, f"GET /session/{session_id}/diff")
        data = resp.json() if resp.content else {}
        if isinstance(data, dict):
            return data
        return {"diffs": data if isinstance(data, list) else []}

    async def abort_session(self, session_id: str) -> Dict[str, Any]:
        resp = await self._client.post(f"/session/{session_id}/abort")
        _raise_for_opencode_status(resp, f"POST /session/{session_id}/abort")
        data = resp.json() if resp.content else {"aborted": True}
        return data if isinstance(data, dict) else {"raw": data}
