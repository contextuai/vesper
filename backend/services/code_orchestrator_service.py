"""
Multi-Model Governed Code Orchestrator Service.

Coordinates isolated git worktrees, single-provider OpenCode sidecar configs,
permission gates, SSE live streaming, Mode A (delegated) execution, Mode B
(decomposed plan -> parallel cloud / serialized local execution -> merge ->
optional reviewer pass), coding model readiness discovery, and promotion to
governed background automations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
import weakref
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from models.coding_models import (
    CodePromoteAutomationRequest,
    CodeSubtaskSpec,
    CodeTaskCreate,
)
from repositories.coding_repository import CodingTaskRepository
from services.coding_engine_base import CodingEngineAdapter
from services.git_worktree_service import (
    apply_worktree_to_repo,
    commit_worktree_changes,
    create_worktree,
    discard_worktree,
    get_head_commit,
    get_worktree_diff,
    list_repo_tree_summary,
    merge_branch_into_worktree,
    validate_workspace_root,
)
from services.model_dispatcher import (
    DEFAULT_SENTINEL,
    ProviderUnavailable,
    _parse_provider,
    resolve_default_model,
    stream_chat,
)
from services.opencode_client import OpenCodeClient, build_isolated_opencode_config

logger = logging.getLogger(__name__)

_OPENCODE_CONFIG_FILENAME = ".vesper-opencode.json"
_MAX_REVIEW_DIFF_CHARS = 16000
_CLOUD_PROVIDERS = ("anthropic", "openai", "google", "bedrock", "openai_compat")
_KNOWN_REMOTE_PREFIXES = _CLOUD_PROVIDERS + ("ollama",)

# Module-level GPU serialization lock and live task registries so separate
# FastAPI requests constructing CodeOrchestratorService(db) share live state.
_LOCAL_CODING_LOCK = asyncio.Lock()
_LOCAL_CODING_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = (
    weakref.WeakKeyDictionary()
)
_SUBSCRIBERS: Dict[str, List[asyncio.Queue]] = {}
_ACTIVE_ADAPTERS: Dict[str, CodingEngineAdapter] = {}
_ACTIVE_CHILD_ADAPTERS: Dict[str, Dict[str, Tuple[CodingEngineAdapter, Optional[str]]]] = {}
_ACTIVE_TASKS: Dict[str, asyncio.Task] = {}
_SESSION_REMEMBERED_PERMS: Dict[str, set[str]] = {}
_CRITICAL_EVENTS = frozenset({
    "permission_asked",
    "permission_resolved",
    "plan_ready",
    "task_completed",
    "task_failed",
    "task_aborted",
    "task_applied",
    "task_discarded",
})


def _get_local_coding_lock() -> asyncio.Lock:
    """Return the per-event-loop GPU serialization lock for local coding calls."""
    loop = asyncio.get_running_loop()
    lock = _LOCAL_CODING_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _LOCAL_CODING_LOCKS[loop] = lock
    return lock

CODING_TEAM_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "all-local-sovereign",
        "name": "All-Local Sovereign Team",
        "description": (
            "Zero-egress coding team running entirely on local GGUF models with "
            "delegated Coder, Tester, and read-only Reviewer roles."
        ),
        "team": {
            "orchestrator_model_id": DEFAULT_SENTINEL,
            "orchestration_mode": "delegated",
            "auto_approve_plan": False,
            "run_reviewer_pass": True,
            "sub_agents": [
                {
                    "id": "coder",
                    "name": "Local Coder",
                    "role": "coder",
                    "model_id": DEFAULT_SENTINEL,
                    "description": "Implements focused code changes inside the worktree.",
                    "system_prompt": "",
                    "allow_edit": True,
                    "allow_shell": True,
                },
                {
                    "id": "tester",
                    "name": "Local Tester",
                    "role": "tester",
                    "model_id": DEFAULT_SENTINEL,
                    "description": "Writes and runs targeted verification tests.",
                    "system_prompt": "",
                    "allow_edit": True,
                    "allow_shell": True,
                },
                {
                    "id": "reviewer",
                    "name": "Local Reviewer",
                    "role": "reviewer",
                    "model_id": DEFAULT_SENTINEL,
                    "description": "Read-only code review for correctness and safety.",
                    "system_prompt": "",
                    "allow_edit": False,
                    "allow_shell": False,
                },
            ],
        },
    },
    {
        "id": "hybrid-cloud-local",
        "name": "Hybrid Cloud Architect + Local Coders",
        "description": (
            "Decomposed Mode B workflow: orchestrator plans and reviews changes "
            "while specialized Coder, Tester, and Researcher sub-agents execute in "
            "isolated child worktrees."
        ),
        "team": {
            "orchestrator_model_id": DEFAULT_SENTINEL,
            "orchestration_mode": "decomposed",
            "auto_approve_plan": False,
            "run_reviewer_pass": True,
            "sub_agents": [
                {
                    "id": "coder",
                    "name": "Coder",
                    "role": "coder",
                    "model_id": DEFAULT_SENTINEL,
                    "description": "Implements assigned feature or bugfix subtasks.",
                    "system_prompt": "",
                    "allow_edit": True,
                    "allow_shell": True,
                },
                {
                    "id": "tester",
                    "name": "Tester",
                    "role": "tester",
                    "model_id": DEFAULT_SENTINEL,
                    "description": "Adds and verifies automated tests for subtasks.",
                    "system_prompt": "",
                    "allow_edit": True,
                    "allow_shell": True,
                },
                {
                    "id": "researcher",
                    "name": "Researcher",
                    "role": "researcher",
                    "model_id": DEFAULT_SENTINEL,
                    "description": "Read-only codebase exploration and architecture notes.",
                    "system_prompt": "",
                    "allow_edit": False,
                    "allow_shell": False,
                },
                {
                    "id": "reviewer",
                    "name": "Reviewer",
                    "role": "reviewer",
                    "model_id": DEFAULT_SENTINEL,
                    "description": "Read-only final diff review before apply.",
                    "system_prompt": "",
                    "allow_edit": False,
                    "allow_shell": False,
                },
            ],
        },
    },
    {
        "id": "fast-single-coder",
        "name": "Fast Single-Model Coder",
        "description": (
            "Minimal low-latency setup with one delegated coder agent and no "
            "separate reviewer pass."
        ),
        "team": {
            "orchestrator_model_id": DEFAULT_SENTINEL,
            "orchestration_mode": "delegated",
            "auto_approve_plan": True,
            "run_reviewer_pass": False,
            "sub_agents": [
                {
                    "id": "coder",
                    "name": "Coder",
                    "role": "coder",
                    "model_id": DEFAULT_SENTINEL,
                    "description": "Direct single-agent implementation and verification.",
                    "system_prompt": "",
                    "allow_edit": True,
                    "allow_shell": True,
                },
            ],
        },
    },
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_internal_v1_url() -> str:
    env_url = (os.getenv("VESPER_INTERNAL_V1_URL") or "").strip()
    if env_url:
        return env_url.rstrip("/")
    port = (os.getenv("VESPER_PORT") or os.getenv("PORT") or "18741").strip()
    return f"http://127.0.0.1:{port}/v1"


def _get_internal_token() -> str:
    try:
        from services.internal_v1_auth import get_internal_v1_token

        return get_internal_v1_token()
    except Exception as exc:
        logger.debug("internal_v1_auth unavailable: %s", exc)
        return ""


def _is_code_agent_allowed() -> bool:
    from services.enterprise_policy import is_code_agent_allowed

    return bool(is_code_agent_allowed())


def _get_code_agent_policy() -> Dict[str, Any]:
    from services.enterprise_policy import get_code_agent_policy

    return dict(get_code_agent_policy() or {})


def _is_airplane_lock() -> bool:
    try:
        from services import net_guard

        return bool(net_guard.is_airplane_lock_enabled())
    except Exception:
        return False


def _is_local_model_id(model_id: str) -> bool:
    provider, _ = _parse_provider(model_id or DEFAULT_SENTINEL)
    return provider == "local"


def _summarize_diff(diff: Dict[str, Any]) -> Dict[str, Any]:
    files = list(diff.get("files") or [])
    return {
        "files": files,
        "file_count": len(files),
        "has_changes": bool(diff.get("has_changes") or files),
        "additions": sum(int(f.get("additions") or 0) for f in files),
        "deletions": sum(int(f.get("deletions") or 0) for f in files),
    }


def _emit_audit(
    action_name: str,
    resource_id: str,
    *,
    details: Optional[Dict[str, Any]] = None,
    error: bool = False,
) -> None:
    try:
        from models.audit_models import AuditAction, AuditSeverity
        from services.audit_service import audit_log_sync

        action = getattr(AuditAction, action_name, action_name.lower())
        audit_log_sync(
            action,
            resource_type="code_task",
            resource_id=resource_id,
            severity=AuditSeverity.WARNING if error else AuditSeverity.INFO,
            details=details or {},
        )
    except Exception:
        pass


async def _emit_audit_async(
    action_name: str,
    resource_id: str,
    *,
    details: Optional[Dict[str, Any]] = None,
    error: bool = False,
) -> None:
    """Offload synchronous audit logging so async endpoints/loops never block."""
    await asyncio.to_thread(
        _emit_audit,
        action_name,
        resource_id,
        details=details,
        error=error,
    )


def subscribe(task_id: str) -> asyncio.Queue:
    """Subscribe to live SSE events for ``task_id``."""
    q: asyncio.Queue = asyncio.Queue(maxsize=200)
    _SUBSCRIBERS.setdefault(task_id, []).append(q)
    return q


def unsubscribe(task_id: str, queue: asyncio.Queue) -> None:
    """Remove a subscriber queue for ``task_id``."""
    queues = _SUBSCRIBERS.get(task_id)
    if not queues:
        return
    try:
        queues.remove(queue)
    except ValueError:
        pass
    if not queues:
        _SUBSCRIBERS.pop(task_id, None)


def _publish(task_id: str, event: Dict[str, Any]) -> None:
    """Fan out an event dict to all live queues subscribed to ``task_id``."""
    payload = dict(event)
    payload.setdefault("task_id", task_id)
    payload.setdefault("timestamp", _utc_now_iso())
    is_critical = payload.get("type") in _CRITICAL_EVENTS
    for q in list(_SUBSCRIBERS.get(task_id) or []):
        if q.full():
            drained: List[Dict[str, Any]] = []
            while True:
                try:
                    drained.append(q.get_nowait())
                except asyncio.QueueEmpty:
                    break
            drop_idx = next(
                (
                    i
                    for i, item in enumerate(drained)
                    if not (
                        isinstance(item, dict)
                        and item.get("type") in _CRITICAL_EVENTS
                    )
                ),
                None,
            )
            if drop_idx is not None:
                drained.pop(drop_idx)
            elif not is_critical:
                for item in drained:
                    try:
                        q.put_nowait(item)
                    except asyncio.QueueFull:
                        break
                continue
            elif drained:
                drained.pop(0)
            for item in drained:
                try:
                    q.put_nowait(item)
                except asyncio.QueueFull:
                    break
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass


async def shutdown_active_tasks(timeout: float = 5.0) -> None:
    """Cancel all live background coding tasks and clear active registries."""
    current = asyncio.current_task()
    tasks = [
        t for t in list(_ACTIVE_TASKS.values()) if t is not current and not t.done()
    ]
    for task in tasks:
        task.cancel()
    if tasks:
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True), timeout=timeout
            )
        except asyncio.TimeoutError:
            pass
    _ACTIVE_TASKS.clear()
    _ACTIVE_ADAPTERS.clear()
    _ACTIVE_CHILD_ADAPTERS.clear()


async def _resolve_model(db: Any, model_id: Optional[str]) -> str:
    cleaned = str(model_id or "").strip()
    if cleaned and cleaned != DEFAULT_SENTINEL:
        return cleaned
    try:
        return await resolve_default_model(db)
    except (ProviderUnavailable, Exception) as exc:
        logger.debug("Falling back from default model resolution: %s", exc)
        return "local:default"


async def _yield_for_interactive_chat(
    model_id: str,
    max_wait_s: float = 30.0,
    *,
    include_coding: bool = False,
) -> bool:
    if not _is_local_model_id(model_id):
        return True
    if max_wait_s <= 0:
        return True
    try:
        from services.local_model_service import local_model_service
    except Exception:
        return True
    return await local_model_service.wait_for_foreground_idle(
        max_wait_s, include_coding=include_coding
    )


@contextmanager
def _foreground_coding_guard(model_id: str, *, background: bool):
    """Mark local foreground coding busy only for non-background local model calls."""
    engaged = False
    svc = None
    if not background and _is_local_model_id(model_id):
        try:
            from services.local_model_service import local_model_service

            svc = local_model_service
            svc.begin_foreground_coding()
            engaged = True
        except Exception:
            svc = None
    try:
        yield
    finally:
        if engaged and svc is not None:
            try:
                svc.end_foreground_coding()
            except Exception:
                pass


def _write_opencode_config(worktree_path: Path, config: Dict[str, Any]) -> Path:
    cfg_path = worktree_path / _OPENCODE_CONFIG_FILENAME
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    try:
        os.chmod(cfg_path, 0o600)
    except OSError:
        pass
    return cfg_path


def _remove_opencode_config(cfg_path: Optional[Path]) -> None:
    if cfg_path is None:
        return
    try:
        if cfg_path.exists():
            cfg_path.unlink()
    except OSError:
        pass


def _extract_json_subtasks(raw_text: str) -> Optional[List[Dict[str, Any]]]:
    """Parse a JSON subtask array from LLM output (raw, fenced, or wrapped)."""
    text = (raw_text or "").strip()
    if not text:
        return None

    candidates: List[str] = [text]
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates.extend(c.strip() for c in fenced if c.strip())

    # Try locating first JSON array or object snippet as fallback.
    arr_match = re.search(r"(\[[\s\S]*\])", text)
    if arr_match:
        candidates.append(arr_match.group(1))
    obj_match = re.search(r"(\{[\s\S]*\})", text)
    if obj_match:
        candidates.append(obj_match.group(1))

    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except Exception:
            continue
        if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
            return parsed
        if isinstance(parsed, dict) and isinstance(parsed.get("subtasks"), list):
            items = parsed["subtasks"]
            if all(isinstance(item, dict) for item in items):
                return items
    return None


def _extract_prompt_summary(response: Any) -> str:
    """Extract a human-readable summary string from an engine send_prompt result."""
    if not isinstance(response, dict):
        return str(response or "")[:1000]
    for key in ("summary", "text", "content", "output"):
        val = response.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:2000]
    parts = response.get("parts")
    if isinstance(parts, list):
        texts = [
            str(p.get("text") or "").strip()
            for p in parts
            if isinstance(p, dict) and p.get("type") in (None, "text") and p.get("text")
        ]
        if texts:
            return "\n".join(texts)[:2000]
    return ""


class CodeOrchestratorService:
    """Orchestrates governed single- and multi-model coding tasks."""

    def __init__(self, db: Any, engine_factory: Optional[Any] = None):
        self.db = db
        self.repo = CodingTaskRepository(db)
        self._engine_factory = engine_factory

    def subscribe(self, task_id: str) -> asyncio.Queue:
        return subscribe(task_id)

    def unsubscribe(self, task_id: str, queue: asyncio.Queue) -> None:
        unsubscribe(task_id, queue)

    def _publish(self, task_id: str, event: Dict[str, Any]) -> None:
        _publish(task_id, event)

    async def _record_and_publish(self, task_id: str, event: Dict[str, Any]) -> None:
        stamped = {**event, "timestamp": event.get("timestamp") or _utc_now_iso()}
        try:
            await self.repo.append_event(task_id, stamped)
        except Exception:
            pass
        _publish(task_id, stamped)

    async def _open_engine(
        self,
        task_id: str,
        worktree_path: Path,
        config_path: Path,
        task_doc: Dict[str, Any],
    ) -> Tuple[CodingEngineAdapter, Any]:
        if self._engine_factory is not None:
            produced = self._engine_factory(task_id, worktree_path, config_path, task_doc)
            if hasattr(produced, "__aenter__") and hasattr(produced, "__aexit__"):
                adapter = await produced.__aenter__()

                async def _stop_cm() -> None:
                    try:
                        await produced.__aexit__(None, None, None)
                    except Exception:
                        pass

                return adapter, _stop_cm

            if asyncio.iscoroutine(produced):
                produced = await produced
            if hasattr(produced, "__aenter__") and hasattr(produced, "__aexit__"):
                adapter = await produced.__aenter__()

                async def _stop_awaited_cm() -> None:
                    try:
                        await produced.__aexit__(None, None, None)
                    except Exception:
                        pass

                return adapter, _stop_awaited_cm

            adapter = produced

            async def _stop_adapter() -> None:
                try:
                    await adapter.close()
                except Exception:
                    pass

            return adapter, _stop_adapter

        from services.opencode_runtime_manager import opencode_runtime_manager

        server_info = await opencode_runtime_manager.start_server(
            task_id,
            str(worktree_path),
            Path(config_path),
        )
        timeout_s = float(task_doc.get("timeout_seconds") or 600.0)
        adapter = OpenCodeClient(
            server_info["base_url"],
            password=server_info.get("password"),
            timeout_seconds=timeout_s,
        )

        async def _stop_real() -> None:
            try:
                await adapter.close()
            except Exception:
                pass
            try:
                await opencode_runtime_manager.stop_server(task_id)
            except Exception:
                pass

        return adapter, _stop_real

    async def _collect_model_catalog_ids(self) -> List[str]:
        ids: List[str] = []
        try:
            from services.model_manager import model_manager

            for inst in model_manager.list_installed():
                mid = inst.get("id")
                if mid and mid not in ids:
                    ids.append(str(mid))
        except Exception:
            pass
        try:
            cursor = self.db["models"].find({})
            async for doc in cursor:
                mid = str(doc.get("_id") or doc.get("id") or "")
                if mid and mid not in ids:
                    ids.append(mid)
        except Exception:
            pass
        return ids

    async def _stream_bridge(
        self,
        task_id: str,
        adapter: CodingEngineAdapter,
        session_id_ref: Dict[str, Optional[str]],
        *,
        unattended: bool = False,
        child_key: Optional[str] = None,
    ) -> None:
        """Consume engine SSE events, persisting & forwarding permission asks."""
        try:
            async for event in adapter.stream_events():
                if not isinstance(event, dict):
                    continue
                etype = str(event.get("type") or "engine_event")
                props = event.get("properties") if isinstance(event.get("properties"), dict) else {}

                if etype in ("permission.asked", "permission_asked", "permission"):
                    perm_id = str(
                        event.get("id")
                        or event.get("permission_id")
                        or props.get("id")
                        or props.get("permission_id")
                        or uuid.uuid4().hex[:12]
                    )
                    perm_name = str(
                        event.get("permission")
                        or props.get("permission")
                        or event.get("action")
                        or "action"
                    )
                    sess_id = str(
                        event.get("sessionID")
                        or event.get("session_id")
                        or props.get("sessionID")
                        or props.get("session_id")
                        or session_id_ref.get("id")
                        or ""
                    )
                    if unattended:
                        await self._record_and_publish(
                            task_id,
                            {
                                "type": "permission_auto_denied_unattended",
                                "permission_id": perm_id,
                                "permission": perm_name,
                            },
                        )
                        if sess_id:
                            try:
                                await adapter.respond_permission(
                                    sess_id, perm_id, decision="deny"
                                )
                            except Exception as exc:
                                logger.warning(
                                    "Unattended auto-deny permission failed: %s", exc
                                )
                        continue
                    remembered = _SESSION_REMEMBERED_PERMS.get(task_id, set())
                    if perm_name in remembered and sess_id:
                        try:
                            await adapter.respond_permission(
                                sess_id, perm_id, decision="allow"
                            )
                            await self._record_and_publish(
                                task_id,
                                {
                                    "type": "permission_auto_allowed",
                                    "permission_id": perm_id,
                                    "permission": perm_name,
                                },
                            )
                            continue
                        except Exception as exc:
                            logger.warning("Auto-allow permission failed: %s", exc)

                    perm_entry = {
                        "id": perm_id,
                        "permission_id": perm_id,
                        "session_id": sess_id,
                        "permission": perm_name,
                        "patterns": event.get("patterns") or props.get("patterns") or [],
                        "metadata": event.get("metadata") or props.get("metadata") or {},
                        "title": event.get("title") or props.get("title") or perm_name,
                    }
                    if child_key:
                        perm_entry["child_key"] = child_key
                    await self.repo.upsert_permission(task_id, perm_entry)
                    await self.repo.update_task(
                        task_id, {"status": "awaiting_permission"}
                    )
                    await self._record_and_publish(
                        task_id,
                        {
                            "type": "permission_asked",
                            "permission": perm_entry,
                            "status": "awaiting_permission",
                        },
                    )
                else:
                    await self._record_and_publish(
                        task_id,
                        {
                            "type": etype,
                            "data": event,
                        },
                    )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.debug("Engine event stream ended for task %s: %s", task_id, exc)

    # ------------------------------------------------------------------
    # CRUD & creation
    # ------------------------------------------------------------------

    async def list_tasks(self, limit: int = 100) -> List[Dict[str, Any]]:
        return await self.repo.list_tasks(limit=limit)

    async def get_task(self, task_id: str) -> Dict[str, Any]:
        doc = await self.repo.get_by_id(task_id)
        if not doc:
            raise LookupError(f"Code task '{task_id}' not found")
        return doc

    async def create_task(
        self,
        payload: CodeTaskCreate | Dict[str, Any],
        *,
        auto_start: bool = True,
    ) -> Dict[str, Any]:
        if not _is_code_agent_allowed():
            await _emit_audit_async(
                "CODE_TASK_FAILED",
                "policy",
                error=True,
                details={"reason": "blocked_policy"},
            )
            raise PermissionError("Code Agent is disabled by enterprise policy.")

        if isinstance(payload, CodeTaskCreate):
            data = payload.model_dump()
        else:
            data = CodeTaskCreate.model_validate(payload).model_dump()

        policy = _get_code_agent_policy()
        repo_root = await validate_workspace_root(
            data["workspace_root"],
            allowed_roots=policy.get("code_agent_allowed_roots"),
        )

        base_branch = (data.get("base_branch") or "").strip() or None
        base_commit = await get_head_commit(repo_root, base_branch or "HEAD")

        team = dict(data.get("team") or {})
        team["orchestrator_model_id"] = await _resolve_model(
            self.db, team.get("orchestrator_model_id")
        )
        normalized_subs: List[Dict[str, Any]] = []
        for idx, sub in enumerate(team.get("sub_agents") or []):
            sdict = dict(sub)
            sdict["id"] = str(sdict.get("id") or f"{sdict.get('role', 'coder')}-{idx}")
            sdict["model_id"] = await _resolve_model(self.db, sdict.get("model_id"))
            normalized_subs.append(sdict)
        team["sub_agents"] = normalized_subs

        task_doc = await self.repo.create_task(
            {
                "title": data["title"],
                "prompt": data["prompt"],
                "workspace_root": str(repo_root),
                "base_branch": base_branch,
                "base_commit": base_commit,
                "team": team,
                "orchestration_mode": team.get("orchestration_mode", "delegated"),
                "timeout_seconds": int(data.get("timeout_seconds", 600)),
                "status": "draft",
                "worktree_path": None,
                "branch_name": None,
                "session_id": None,
                "subtasks": [],
                "pending_permissions": [],
                "permission_history": [],
                "events": [],
                "output_summary": "",
                "diff_summary": None,
                "review_summary": None,
                "applied_commit_sha": None,
                "applied_at": None,
                "error_message": None,
            }
        )
        task_id = str(task_doc.get("_id") or task_doc.get("id"))
        await _emit_audit_async(
            "CODE_TASK_CREATED",
            task_id,
            details={
                "title": task_doc["title"],
                "workspace_root": str(repo_root),
                "orchestration_mode": task_doc["orchestration_mode"],
                "orchestrator_model_id": team["orchestrator_model_id"],
            },
        )
        _publish(
            task_id,
            {
                "type": "task_created",
                "status": "draft",
                "orchestration_mode": task_doc["orchestration_mode"],
            },
        )

        if auto_start:
            bg = asyncio.create_task(self._start_task_bg(task_id))
            _ACTIVE_TASKS[task_id] = bg

        return task_doc

    async def _start_task_bg(self, task_id: str) -> None:
        try:
            task = await self.get_task(task_id)
            if task.get("orchestration_mode") == "decomposed":
                await self.run_plan_phase(task_id)
            else:
                await self.run_delegated(task_id)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("Background code task %s failed: %s", task_id, exc)
            try:
                await self.repo.update_task(
                    task_id,
                    {"status": "failed", "error_message": str(exc)},
                )
            except Exception:
                pass
            await _emit_audit_async(
                "CODE_TASK_FAILED", task_id, error=True, details={"error": str(exc)}
            )
            _publish(task_id, {"type": "task_failed", "status": "failed", "error": str(exc)})
        finally:
            if _ACTIVE_TASKS.get(task_id) is asyncio.current_task():
                _ACTIVE_TASKS.pop(task_id, None)

    # ------------------------------------------------------------------
    # Mode A: Delegated execution
    # ------------------------------------------------------------------

    async def run_delegated(
        self,
        task_id: str,
        *,
        background: bool = False,
        unattended: bool = False,
        unattended_allow_shell: bool = False,
    ) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        repo_root = Path(task["workspace_root"])
        team = dict(task.get("team") or {})
        orch_model = str(team.get("orchestrator_model_id") or "local:default")
        base_ref = task.get("base_commit") or "HEAD"
        timeout_s = float(task.get("timeout_seconds") or 600)
        policy = _get_code_agent_policy()

        wt_info = await create_worktree(repo_root, task_id, base_ref=base_ref)
        wt_path = Path(wt_info["worktree_path"])
        branch_name = wt_info["branch_name"]

        catalog_ids = await self._collect_model_catalog_ids()
        cfg = build_isolated_opencode_config(
            team,
            v1_base_url=_get_internal_v1_url(),
            internal_token=_get_internal_token(),
            policy=policy,
            airplane_lock=_is_airplane_lock(),
            model_catalog_ids=catalog_ids,
            unattended=unattended,
            unattended_allow_shell=unattended_allow_shell,
            background=background,
        )
        cfg_path = _write_opencode_config(wt_path, cfg)

        await self.repo.update_task(
            task_id,
            {
                "status": "running",
                "worktree_path": str(wt_path),
                "branch_name": branch_name,
            },
        )
        await self._record_and_publish(
            task_id,
            {
                "type": "status",
                "status": "running",
                "worktree_path": str(wt_path),
                "branch_name": branch_name,
            },
        )

        adapter: Optional[CodingEngineAdapter] = None
        stop_fn = None
        bridge_task: Optional[asyncio.Task] = None
        session_id_ref: Dict[str, Optional[str]] = {"id": None}

        try:
            adapter, stop_fn = await self._open_engine(task_id, wt_path, cfg_path, task)
            _ACTIVE_ADAPTERS[task_id] = adapter

            bridge_task = asyncio.create_task(
                self._stream_bridge(
                    task_id, adapter, session_id_ref, unattended=unattended
                )
            )

            session = await adapter.create_session(task.get("title") or f"task-{task_id[:8]}")
            session_id = str(session.get("id") or session.get("session_id") or "")
            session_id_ref["id"] = session_id or None
            await self.repo.update_task(task_id, {"session_id": session_id or None})

            async def _invoke_prompt() -> Dict[str, Any]:
                return await asyncio.wait_for(
                    adapter.send_prompt(
                        session_id,
                        task["prompt"],
                        agent="orchestrator",
                        model=orch_model,
                    ),
                    timeout=timeout_s,
                )

            team_uses_local = _is_local_model_id(orch_model) or any(
                _is_local_model_id(str(s.get("model_id") or ""))
                for s in (team.get("sub_agents") or [])
                if isinstance(s, dict)
            )
            if team_uses_local:
                local_sentinel = (
                    orch_model if _is_local_model_id(orch_model) else "local:default"
                )
                await _yield_for_interactive_chat(
                    local_sentinel, min(30.0, timeout_s), include_coding=background
                )
                async with _get_local_coding_lock():
                    with _foreground_coding_guard(
                        local_sentinel, background=background
                    ):
                        prompt_resp = await _invoke_prompt()
            else:
                prompt_resp = await _invoke_prompt()

            output_summary = _extract_prompt_summary(prompt_resp)

            if bridge_task:
                bridge_task.cancel()
                try:
                    await bridge_task
                except asyncio.CancelledError:
                    pass
                bridge_task = None

            diff = await get_worktree_diff(wt_path, base_ref=base_ref)
            diff_summary = _summarize_diff(diff)
            final_status = "ready_to_apply" if diff["has_changes"] else "completed"

            updated = await self.repo.update_task(
                task_id,
                {
                    "status": final_status,
                    "output_summary": output_summary,
                    "diff_summary": diff_summary,
                    "error_message": None,
                },
            )
            await _emit_audit_async(
                "CODE_TASK_COMPLETED",
                task_id,
                details={
                    "mode": "delegated",
                    "status": final_status,
                    "file_count": diff_summary["file_count"],
                },
            )
            await self._record_and_publish(
                task_id,
                {
                    "type": "task_completed",
                    "status": final_status,
                    "diff_summary": diff_summary,
                },
            )
            return updated or await self.get_task(task_id)

        except asyncio.CancelledError:
            cur = await self.repo.get_by_id(task_id)
            if not cur or cur.get("status") != "discarded":
                await self.repo.update_task(task_id, {"status": "aborted"})
                _publish(task_id, {"type": "task_aborted", "status": "aborted"})
            raise
        except Exception as exc:
            await self.repo.update_task(
                task_id,
                {"status": "failed", "error_message": str(exc)},
            )
            await _emit_audit_async(
                "CODE_TASK_FAILED",
                task_id,
                error=True,
                details={"mode": "delegated", "error": str(exc)},
            )
            await self._record_and_publish(
                task_id,
                {"type": "task_failed", "status": "failed", "error": str(exc)},
            )
            raise
        finally:
            if bridge_task and not bridge_task.done():
                bridge_task.cancel()
                try:
                    await bridge_task
                except asyncio.CancelledError:
                    pass
            _ACTIVE_ADAPTERS.pop(task_id, None)
            _SESSION_REMEMBERED_PERMS.pop(task_id, None)
            if stop_fn is not None:
                try:
                    await asyncio.shield(stop_fn())
                except BaseException:
                    pass
            _remove_opencode_config(cfg_path)

    # ------------------------------------------------------------------
    # Mode B: Decomposed planning & multi-worktree execution
    # ------------------------------------------------------------------

    async def _collect_stream_text(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 120.0,
    ) -> str:
        chunks: List[str] = []

        async def _consume() -> None:
            async for ev in stream_chat(
                model_id,
                messages,
                db=self.db,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                if ev.get("type") == "delta":
                    chunks.append(str(ev.get("content") or ""))

        await asyncio.wait_for(_consume(), timeout=timeout_s)
        return "".join(chunks)

    def _normalize_subtasks(
        self,
        raw_subtasks: List[Dict[str, Any]],
        team: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        sub_agents = list(team.get("sub_agents") or [])
        agent_by_id = {
            str(a.get("id")): a for a in sub_agents if isinstance(a, dict) and a.get("id")
        }
        orch_model = str(team.get("orchestrator_model_id") or "local:default")

        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_subtasks):
            sub_id = str(item.get("id") or f"subtask-{idx + 1}")
            assigned_id = item.get("assigned_agent_id")
            agent_cfg = agent_by_id.get(str(assigned_id)) if assigned_id else None
            if not agent_cfg and sub_agents:
                agent_cfg = sub_agents[0]
                assigned_id = agent_cfg.get("id")

            raw_model = str(item.get("assigned_model_id") or "").strip()
            if not raw_model or raw_model == DEFAULT_SENTINEL:
                raw_model = str(
                    (agent_cfg or {}).get("model_id") or orch_model
                )

            normalized.append(
                {
                    "id": sub_id,
                    "title": str(item.get("title") or f"Subtask {idx + 1}")[:160],
                    "description": str(item.get("description") or "").strip(),
                    "assigned_agent_id": str(assigned_id) if assigned_id else None,
                    "assigned_model_id": raw_model,
                    "status": str(item.get("status") or "pending"),
                    "worktree_path": item.get("worktree_path"),
                    "branch_name": item.get("branch_name"),
                    "output_summary": str(item.get("output_summary") or ""),
                    "diff_summary": item.get("diff_summary"),
                    "error_message": item.get("error_message"),
                }
            )
        return normalized

    async def run_plan_phase(
        self,
        task_id: str,
        *,
        background: bool = False,
        unattended: bool = False,
        unattended_allow_shell: bool = False,
    ) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        repo_root = Path(task["workspace_root"])
        team = dict(task.get("team") or {})
        orch_model = str(team.get("orchestrator_model_id") or "local:default")
        sub_agents = list(team.get("sub_agents") or [])

        await self.repo.update_task(task_id, {"status": "planning"})
        await self._record_and_publish(task_id, {"type": "status", "status": "planning"})

        tree_entries = await list_repo_tree_summary(repo_root, max_entries=120)
        roster_lines = [
            f"- id={a.get('id')}, role={a.get('role')}, model={a.get('model_id')}, "
            f"desc={a.get('description') or a.get('name')}"
            for a in sub_agents
            if isinstance(a, dict)
        ] or [f"- id=coder, role=coder, model={orch_model}, desc=Default coder"]

        planner_prompt = (
            "Break the coding task below into minimal, non-overlapping subtasks "
            "assigned to the available sub-agents. Return ONLY a JSON array where "
            "each object has keys: id, title, description, assigned_agent_id, "
            "assigned_model_id.\n\n"
            f"Task Title: {task.get('title')}\n"
            f"Task Prompt:\n{task.get('prompt')}\n\n"
            f"Available Sub-Agents:\n" + "\n".join(roster_lines) + "\n\n"
            f"Repository Files (sample):\n" + "\n".join(tree_entries[:120])
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Vesper's technical planning orchestrator. Output valid "
                    "JSON only with no prose."
                ),
            },
            {"role": "user", "content": planner_prompt},
        ]

        plan_timeout = min(120.0, float(task.get("timeout_seconds") or 120))
        parsed: Optional[List[Dict[str, Any]]] = None
        try:
            if _is_local_model_id(orch_model):
                await _yield_for_interactive_chat(
                    orch_model, min(30.0, plan_timeout), include_coding=background
                )
                async with _get_local_coding_lock():
                    with _foreground_coding_guard(orch_model, background=background):
                        raw_plan = await self._collect_stream_text(
                            orch_model,
                            messages,
                            temperature=0.2,
                            max_tokens=2048,
                            timeout_s=plan_timeout,
                        )
            else:
                raw_plan = await self._collect_stream_text(
                    orch_model,
                    messages,
                    temperature=0.2,
                    max_tokens=2048,
                    timeout_s=plan_timeout,
                )
            parsed = _extract_json_subtasks(raw_plan)
        except Exception as exc:
            logger.warning("Plan phase LLM call failed for task %s: %s", task_id, exc)

        if not parsed:
            preferred = next(
                (a for a in sub_agents if isinstance(a, dict) and a.get("role") == "coder"),
                sub_agents[0] if sub_agents else None,
            )
            parsed = [
                {
                    "id": "subtask-1",
                    "title": task.get("title") or "Implement task",
                    "description": task.get("prompt") or "",
                    "assigned_agent_id": (preferred or {}).get("id"),
                    "assigned_model_id": (preferred or {}).get("model_id") or orch_model,
                }
            ]

        subtasks = self._normalize_subtasks(parsed, team)
        await self.repo.update_task(task_id, {"subtasks": subtasks})

        if team.get("auto_approve_plan"):
            return await self.run_decomposed_execute(
                task_id,
                background=background,
                unattended=unattended,
                unattended_allow_shell=unattended_allow_shell,
            )

        updated = await self.repo.update_task(
            task_id, {"status": "awaiting_plan_approval"}
        )
        await self._record_and_publish(
            task_id,
            {
                "type": "plan_ready",
                "status": "awaiting_plan_approval",
                "subtasks": subtasks,
            },
        )
        return updated or await self.get_task(task_id)

    async def approve_and_execute_plan(
        self,
        task_id: str,
        updated_subtasks: List[CodeSubtaskSpec | Dict[str, Any]],
        execute_now: bool = True,
    ) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        active_task = _ACTIVE_TASKS.get(task_id)
        if task.get("status") != "awaiting_plan_approval" or (
            active_task is not None and not active_task.done()
        ):
            raise RuntimeError(
                "Task is not awaiting plan approval or is already running"
            )
        team = dict(task.get("team") or {})

        raw_list: List[Dict[str, Any]] = []
        for s in updated_subtasks:
            if isinstance(s, CodeSubtaskSpec):
                raw_list.append(s.model_dump())
            else:
                raw_list.append(CodeSubtaskSpec.model_validate(s).model_dump())

        normalized = self._normalize_subtasks(raw_list, team)
        for sub in normalized:
            sub["assigned_model_id"] = await _resolve_model(
                self.db, sub.get("assigned_model_id")
            )

        new_status = "running" if execute_now else "awaiting_plan_approval"
        updated = await self.repo.update_task(
            task_id,
            {"subtasks": normalized, "status": new_status},
        )
        await self._record_and_publish(
            task_id,
            {
                "type": "plan_approved",
                "status": new_status,
                "subtasks": normalized,
            },
        )

        if execute_now:
            bg = asyncio.create_task(self._run_decomposed_bg(task_id))
            _ACTIVE_TASKS[task_id] = bg

        return updated or await self.get_task(task_id)

    async def _run_decomposed_bg(self, task_id: str) -> None:
        try:
            await self.run_decomposed_execute(task_id)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("Decomposed task %s failed: %s", task_id, exc)
            try:
                await self.repo.update_task(
                    task_id, {"status": "failed", "error_message": str(exc)}
                )
            except Exception:
                pass
            await _emit_audit_async(
                "CODE_TASK_FAILED", task_id, error=True, details={"error": str(exc)}
            )
            _publish(task_id, {"type": "task_failed", "status": "failed", "error": str(exc)})
        finally:
            if _ACTIVE_TASKS.get(task_id) is asyncio.current_task():
                _ACTIVE_TASKS.pop(task_id, None)

    async def run_decomposed_execute(
        self,
        task_id: str,
        *,
        background: bool = False,
        unattended: bool = False,
        unattended_allow_shell: bool = False,
    ) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        repo_root = Path(task["workspace_root"])
        team = dict(task.get("team") or {})
        base_ref = task.get("base_commit") or "HEAD"
        timeout_s = float(task.get("timeout_seconds") or 600)
        policy = _get_code_agent_policy()
        subtasks = list(task.get("subtasks") or [])
        sub_agents = list(team.get("sub_agents") or [])
        agent_by_id = {
            str(a.get("id")): a for a in sub_agents if isinstance(a, dict) and a.get("id")
        }

        base_wt_info = await create_worktree(repo_root, task_id, suffix="", base_ref=base_ref)
        base_wt_path = Path(base_wt_info["worktree_path"])
        base_branch = base_wt_info["branch_name"]

        await self.repo.update_task(
            task_id,
            {
                "status": "running",
                "worktree_path": str(base_wt_path),
                "branch_name": base_branch,
            },
        )
        await self._record_and_publish(
            task_id,
            {
                "type": "status",
                "status": "running",
                "worktree_path": str(base_wt_path),
                "branch_name": base_branch,
            },
        )

        subtask_lock = asyncio.Lock()
        created_children: List[Tuple[Path, Optional[str]]] = []
        cleaned_children: set[str] = set()
        catalog_ids = await self._collect_model_catalog_ids()
        airplane_lock = _is_airplane_lock()
        v1_url = _get_internal_v1_url()
        internal_token = _get_internal_token()

        async def _patch_subtask(idx: int, updates: Dict[str, Any]) -> None:
            async with subtask_lock:
                subtasks[idx] = {**subtasks[idx], **updates}
                await self.repo.update_task(task_id, {"subtasks": list(subtasks)})

        async def _execute_subtask(idx: int) -> Dict[str, Any]:
            sub = subtasks[idx]
            sub_id = str(sub.get("id") or f"subtask-{idx + 1}")
            sub_model = str(sub.get("assigned_model_id") or team.get("orchestrator_model_id") or "local:default")
            agent_cfg = agent_by_id.get(str(sub.get("assigned_agent_id") or ""))
            scoped_team = {
                "orchestrator_model_id": sub_model,
                "orchestration_mode": "delegated",
                "sub_agents": [agent_cfg] if agent_cfg else [],
            }

            child_info: Optional[Dict[str, str]] = None
            child_wt: Optional[Path] = None
            child_branch: Optional[str] = None
            cfg_path: Optional[Path] = None
            stop_fn = None
            child_task_id = f"{task_id}-s{idx}"
            child_bridge_task: Optional[asyncio.Task] = None
            child_session_ref: Dict[str, Optional[str]] = {"id": None}

            try:
                child_info = await create_worktree(
                    repo_root, task_id, suffix=f"-s{idx}", base_ref=base_ref
                )
                child_wt = Path(child_info["worktree_path"])
                child_branch = child_info["branch_name"]
                created_children.append((child_wt, child_branch))

                await _patch_subtask(
                    idx,
                    {
                        "status": "running",
                        "worktree_path": str(child_wt),
                        "branch_name": child_branch,
                    },
                )
                await self._record_and_publish(
                    task_id,
                    {
                        "type": "subtask_started",
                        "subtask_id": sub_id,
                        "index": idx,
                        "model_id": sub_model,
                        "branch_name": child_branch,
                    },
                )

                cfg = build_isolated_opencode_config(
                    scoped_team,
                    v1_base_url=v1_url,
                    internal_token=internal_token,
                    policy=policy,
                    airplane_lock=airplane_lock,
                    model_catalog_ids=catalog_ids,
                    unattended=unattended,
                    unattended_allow_shell=unattended_allow_shell,
                    background=background,
                )
                cfg_path = _write_opencode_config(child_wt, cfg)

                adapter, stop_fn = await self._open_engine(
                    child_task_id, child_wt, cfg_path, {**task, "subtask": sub}
                )
                _ACTIVE_CHILD_ADAPTERS.setdefault(task_id, {})[child_task_id] = (
                    adapter,
                    None,
                )
                child_bridge_task = asyncio.create_task(
                    self._stream_bridge(
                        task_id,
                        adapter,
                        child_session_ref,
                        unattended=unattended,
                        child_key=child_task_id,
                    )
                )
                session = await adapter.create_session(
                    f"{task.get('title', 'task')} / {sub.get('title', sub_id)}"
                )
                session_id = str(session.get("id") or session.get("session_id") or "")
                child_session_ref["id"] = session_id or None
                _ACTIVE_CHILD_ADAPTERS.setdefault(task_id, {})[child_task_id] = (
                    adapter,
                    session_id or None,
                )

                sub_prompt = (
                    f"Overall task: {task.get('title')}\n"
                    f"Subtask: {sub.get('title')}\n\n"
                    f"{sub.get('description')}\n\n"
                    "Make changes strictly needed for this subtask inside this worktree."
                )

                async def _invoke_sub_prompt() -> Dict[str, Any]:
                    return await asyncio.wait_for(
                        adapter.send_prompt(
                            session_id,
                            sub_prompt,
                            agent="orchestrator",
                            model=sub_model,
                        ),
                        timeout=timeout_s,
                    )

                if _is_local_model_id(sub_model):
                    await _yield_for_interactive_chat(
                        sub_model, min(30.0, timeout_s), include_coding=background
                    )
                    async with _get_local_coding_lock():
                        with _foreground_coding_guard(sub_model, background=background):
                            resp = await _invoke_sub_prompt()
                else:
                    resp = await _invoke_sub_prompt()

                summary = _extract_prompt_summary(resp)
                if child_bridge_task is not None:
                    child_bridge_task.cancel()
                    try:
                        await child_bridge_task
                    except asyncio.CancelledError:
                        pass
                    child_bridge_task = None
                sub_diff = await get_worktree_diff(child_wt, base_ref=base_ref)
                sub_diff_summary = _summarize_diff(sub_diff)
                committed = await commit_worktree_changes(
                    child_wt, f"Vesper subtask {sub_id}: {sub.get('title', sub_id)}"
                )

                await _patch_subtask(
                    idx,
                    {
                        "status": "completed",
                        "output_summary": summary,
                        "diff_summary": sub_diff_summary,
                        "error_message": None,
                    },
                )
                await self._record_and_publish(
                    task_id,
                    {
                        "type": "subtask_completed",
                        "subtask_id": sub_id,
                        "index": idx,
                        "diff_summary": sub_diff_summary,
                    },
                )
                return {
                    "idx": idx,
                    "sub_id": sub_id,
                    "child_wt": child_wt,
                    "child_branch": child_branch,
                    "committed": committed,
                    "error": None,
                }
            except Exception as exc:
                await _patch_subtask(
                    idx,
                    {"status": "failed", "error_message": str(exc)},
                )
                await self._record_and_publish(
                    task_id,
                    {
                        "type": "subtask_failed",
                        "subtask_id": sub_id,
                        "index": idx,
                        "error": str(exc),
                    },
                )
                return {
                    "idx": idx,
                    "sub_id": sub_id,
                    "child_wt": child_wt,
                    "child_branch": child_branch,
                    "committed": False,
                    "error": str(exc),
                }
            finally:
                if child_bridge_task is not None and not child_bridge_task.done():
                    child_bridge_task.cancel()
                    try:
                        await child_bridge_task
                    except asyncio.CancelledError:
                        pass
                child_map = _ACTIVE_CHILD_ADAPTERS.get(task_id)
                if child_map is not None:
                    child_map.pop(child_task_id, None)
                    if not child_map:
                        _ACTIVE_CHILD_ADAPTERS.pop(task_id, None)
                if stop_fn is not None:
                    try:
                        await asyncio.shield(stop_fn())
                    except BaseException:
                        pass
                _remove_opencode_config(cfg_path)

        cloud_indices: List[int] = []
        local_indices: List[int] = []
        for idx, sub in enumerate(subtasks):
            mid = str(sub.get("assigned_model_id") or team.get("orchestrator_model_id") or "")
            if _is_local_model_id(mid):
                local_indices.append(idx)
            else:
                cloud_indices.append(idx)

        sem = asyncio.Semaphore(3)

        async def _run_cloud_one(idx: int) -> Dict[str, Any]:
            async with sem:
                return await _execute_subtask(idx)

        async def _run_cloud_group() -> List[Dict[str, Any]]:
            if not cloud_indices:
                return []
            return list(await asyncio.gather(*(_run_cloud_one(i) for i in cloud_indices)))

        async def _run_local_group() -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for idx in local_indices:
                out.append(await _execute_subtask(idx))
            return out

        all_results: List[Dict[str, Any]] = []
        merge_errors: List[str] = []
        try:
            cloud_results, local_results = await asyncio.gather(
                _run_cloud_group(), _run_local_group()
            )
            all_results = sorted(cloud_results + local_results, key=lambda r: r["idx"])

            for res in all_results:
                c_wt = res.get("child_wt")
                c_branch = res.get("child_branch")
                try:
                    if not res.get("error") and res.get("committed") and c_branch:
                        await merge_branch_into_worktree(base_wt_path, c_branch)
                except Exception as exc:
                    msg = f"Subtask {res['sub_id']} merge failed: {exc}"
                    merge_errors.append(msg)
                    await _patch_subtask(
                        res["idx"], {"status": "failed", "error_message": str(exc)}
                    )
                finally:
                    if c_wt is not None:
                        wt_key = os.path.normcase(str(c_wt.resolve()))
                        if wt_key not in cleaned_children:
                            try:
                                await asyncio.shield(
                                    discard_worktree(repo_root, c_wt, c_branch)
                                )
                                cleaned_children.add(wt_key)
                            except BaseException:
                                pass
        except asyncio.CancelledError:
            try:
                cur = await self.repo.get_by_id(task_id)
                if not cur or cur.get("status") != "discarded":
                    await self.repo.update_task(task_id, {"status": "aborted"})
                    _publish(task_id, {"type": "task_aborted", "status": "aborted"})
            except Exception:
                pass
            raise
        finally:
            _SESSION_REMEMBERED_PERMS.pop(task_id, None)
            for c_wt, c_branch in created_children:
                wt_key = os.path.normcase(str(c_wt.resolve()))
                if wt_key not in cleaned_children:
                    try:
                        await asyncio.shield(
                            discard_worktree(repo_root, c_wt, c_branch)
                        )
                        cleaned_children.add(wt_key)
                    except BaseException:
                        pass

        diff = await get_worktree_diff(base_wt_path, base_ref=base_ref)
        diff_summary = _summarize_diff(diff)

        review_summary: Optional[str] = None
        reviewer_agent = next(
            (a for a in sub_agents if isinstance(a, dict) and a.get("role") == "reviewer"),
            None,
        )
        if (team.get("run_reviewer_pass") or reviewer_agent is not None) and diff["has_changes"]:
            reviewer_model = str(
                (reviewer_agent or {}).get("model_id")
                or team.get("orchestrator_model_id")
                or "local:default"
            )
            truncated_patch = (diff.get("patch") or "")[:_MAX_REVIEW_DIFF_CHARS]
            review_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a concise, read-only senior code reviewer. Summarize "
                        "correctness risks, security concerns, and test gaps."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Task: {task.get('title')}\n\n"
                        f"Combined diff:\n```diff\n{truncated_patch}\n```"
                    ),
                },
            ]
            review_timeout = min(120.0, timeout_s)
            try:
                if _is_local_model_id(reviewer_model):
                    await _yield_for_interactive_chat(
                        reviewer_model,
                        min(30.0, review_timeout),
                        include_coding=background,
                    )
                    async with _get_local_coding_lock():
                        with _foreground_coding_guard(
                            reviewer_model, background=background
                        ):
                            review_summary = await self._collect_stream_text(
                                reviewer_model,
                                review_messages,
                                temperature=0.2,
                                max_tokens=1536,
                                timeout_s=review_timeout,
                            )
                else:
                    review_summary = await self._collect_stream_text(
                        reviewer_model,
                        review_messages,
                        temperature=0.2,
                        max_tokens=1536,
                        timeout_s=review_timeout,
                    )
            except Exception as exc:
                logger.warning("Reviewer pass failed for task %s: %s", task_id, exc)
                review_summary = f"Reviewer pass skipped due to error: {exc}"

        subtask_errors = [r["error"] for r in all_results if r.get("error")]
        combined_errors = subtask_errors + merge_errors

        if merge_errors and not diff["has_changes"]:
            final_status = "failed"
        elif combined_errors and not diff["has_changes"]:
            final_status = "failed"
        elif diff["has_changes"]:
            final_status = "ready_to_apply"
        else:
            final_status = "completed"

        error_msg = "; ".join(combined_errors) if combined_errors else None
        updated = await self.repo.update_task(
            task_id,
            {
                "status": final_status,
                "diff_summary": diff_summary,
                "review_summary": review_summary,
                "error_message": error_msg,
            },
        )
        if final_status == "failed":
            await _emit_audit_async(
                "CODE_TASK_FAILED",
                task_id,
                error=True,
                details={"mode": "decomposed", "error": error_msg},
            )
            await self._record_and_publish(
                task_id,
                {"type": "task_failed", "status": "failed", "error": error_msg},
            )
        else:
            await _emit_audit_async(
                "CODE_TASK_COMPLETED",
                task_id,
                details={
                    "mode": "decomposed",
                    "status": final_status,
                    "file_count": diff_summary["file_count"],
                    "subtask_count": len(subtasks),
                },
            )
            await self._record_and_publish(
                task_id,
                {
                    "type": "task_completed",
                    "status": final_status,
                    "diff_summary": diff_summary,
                    "review_summary": review_summary,
                },
            )
        return updated or await self.get_task(task_id)

    # ------------------------------------------------------------------
    # Permissions, diff, apply, discard, abort
    # ------------------------------------------------------------------

    async def resolve_permission(
        self,
        task_id: str,
        permission_id: str,
        decision: str,
        *,
        remember_for_session: bool = False,
    ) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        norm_decision = str(decision or "").strip().lower()
        if norm_decision not in ("allow", "deny"):
            raise ValueError("decision must be 'allow' or 'deny'")

        matching = next(
            (
                p
                for p in (task.get("pending_permissions") or [])
                if str(p.get("id") or p.get("permission_id") or "") == permission_id
            ),
            None,
        )
        session_id = str(
            (matching or {}).get("session_id") or task.get("session_id") or ""
        )
        perm_name = str((matching or {}).get("permission") or "")

        adapter: Optional[CodingEngineAdapter] = None
        child_key = str((matching or {}).get("child_key") or "")
        child_map = _ACTIVE_CHILD_ADAPTERS.get(task_id) or {}
        if child_key and child_key in child_map:
            c_adapter, c_sess = child_map[child_key]
            adapter = c_adapter
            if not session_id and c_sess:
                session_id = c_sess
        elif session_id:
            for c_adapter, c_sess in child_map.values():
                if c_sess == session_id:
                    adapter = c_adapter
                    break
        if adapter is None:
            adapter = _ACTIVE_ADAPTERS.get(task_id)

        if adapter is not None and session_id:
            await adapter.respond_permission(
                session_id,
                permission_id,
                decision=norm_decision,
            )

        if remember_for_session and norm_decision == "allow" and perm_name:
            _SESSION_REMEMBERED_PERMS.setdefault(task_id, set()).add(perm_name)

        updated = await self.repo.resolve_permission(
            task_id, permission_id, norm_decision
        )
        if updated and not (updated.get("pending_permissions") or []):
            if updated.get("status") == "awaiting_permission":
                updated = await self.repo.update_task(task_id, {"status": "running"})

        audit_action = (
            "CODE_PERMISSION_APPROVED"
            if norm_decision == "allow"
            else "CODE_PERMISSION_DENIED"
        )
        await _emit_audit_async(
            audit_action,
            task_id,
            details={"permission_id": permission_id, "permission": perm_name},
        )
        await self._record_and_publish(
            task_id,
            {
                "type": "permission_resolved",
                "permission_id": permission_id,
                "decision": norm_decision,
                "status": (updated or {}).get("status"),
            },
        )
        return updated or await self.get_task(task_id)

    async def get_task_diff(self, task_id: str) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        wt_str = task.get("worktree_path")
        if wt_str and Path(wt_str).exists():
            return await get_worktree_diff(
                Path(wt_str), base_ref=task.get("base_commit") or "HEAD"
            )
        summary = task.get("diff_summary") or {}
        return {
            "files": list(summary.get("files") or []),
            "patch": "",
            "has_changes": bool(summary.get("has_changes", False)),
        }

    async def apply_task(
        self,
        task_id: str,
        *,
        target_branch: Optional[str] = None,
        commit_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        if task.get("status") not in ("ready_to_apply", "completed"):
            raise RuntimeError("Task is not in a ready state to apply")
        wt_str = task.get("worktree_path")
        branch_name = task.get("branch_name")
        if not wt_str or not branch_name:
            raise RuntimeError(f"Task '{task_id}' has no active worktree to apply.")

        result = await apply_worktree_to_repo(
            Path(task["workspace_root"]),
            Path(wt_str),
            branch_name,
            commit_message=commit_message or f"Apply Vesper code task: {task.get('title', task_id)}",
            target_branch=target_branch,
        )
        applied_at = _utc_now_iso()
        updated = await self.repo.update_task(
            task_id,
            {
                "status": "applied",
                "applied_commit_sha": result.get("commit_sha"),
                "applied_at": applied_at,
            },
        )
        _SESSION_REMEMBERED_PERMS.pop(task_id, None)
        await _emit_audit_async(
            "CODE_PATCH_APPLIED",
            task_id,
            details={
                "branch_name": branch_name,
                "commit_sha": result.get("commit_sha"),
                "target_branch": target_branch,
            },
        )
        await self._record_and_publish(
            task_id,
            {
                "type": "task_applied",
                "status": "applied",
                "commit_sha": result.get("commit_sha"),
            },
        )
        return {"task": updated or await self.get_task(task_id), "apply_result": result}

    async def _stop_opencode_servers(self, task_id: str, child_task_ids: List[str]) -> None:
        try:
            from services.opencode_runtime_manager import opencode_runtime_manager
        except Exception:
            return
        for cid in list(child_task_ids) + [task_id]:
            try:
                await opencode_runtime_manager.stop_server(cid)
            except Exception as exc:
                logger.debug("Stop server failed for %s: %s", cid, exc)

    async def discard_task(self, task_id: str) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        child_entries = dict(_ACTIVE_CHILD_ADAPTERS.get(task_id) or {})
        bg = _ACTIVE_TASKS.pop(task_id, None)
        if bg is not None and bg is not asyncio.current_task() and not bg.done():
            bg.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(bg, return_exceptions=True), timeout=3.0
                )
            except asyncio.TimeoutError:
                pass
        remaining_children = _ACTIVE_CHILD_ADAPTERS.pop(task_id, None) or {}
        for cid, entry in remaining_children.items():
            child_entries.setdefault(cid, entry)
        adapter = _ACTIVE_ADAPTERS.pop(task_id, None)
        if adapter is not None:
            try:
                await adapter.close()
            except Exception:
                pass
        for c_adapter, _ in child_entries.values():
            try:
                await c_adapter.close()
            except Exception:
                pass
        await self._stop_opencode_servers(task_id, list(child_entries.keys()))
        wt_str = task.get("worktree_path")
        branch_name = task.get("branch_name")
        if wt_str:
            await discard_worktree(
                Path(task["workspace_root"]),
                Path(wt_str),
                branch_name,
            )
        _SESSION_REMEMBERED_PERMS.pop(task_id, None)
        updated = await self.repo.update_task(task_id, {"status": "discarded"})
        await _emit_audit_async(
            "CODE_PATCH_DISCARDED",
            task_id,
            details={"branch_name": branch_name},
        )
        await self._record_and_publish(
            task_id,
            {"type": "task_discarded", "status": "discarded"},
        )
        return updated or await self.get_task(task_id)

    async def abort_task(self, task_id: str) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        child_entries = dict(_ACTIVE_CHILD_ADAPTERS.get(task_id) or {})
        adapter = _ACTIVE_ADAPTERS.get(task_id)
        session_id = task.get("session_id")
        if adapter is not None and session_id:
            try:
                await adapter.abort_session(str(session_id))
            except Exception as exc:
                logger.debug("Abort session failed for %s: %s", task_id, exc)
        for cid, (c_adapter, c_sess) in list(child_entries.items()):
            if c_sess:
                try:
                    await c_adapter.abort_session(str(c_sess))
                except Exception as exc:
                    logger.debug("Abort child session failed for %s: %s", cid, exc)
        bg = _ACTIVE_TASKS.pop(task_id, None)
        if bg is not None and bg is not asyncio.current_task() and not bg.done():
            bg.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(bg, return_exceptions=True), timeout=3.0
                )
            except asyncio.TimeoutError:
                pass
        remaining_children = _ACTIVE_CHILD_ADAPTERS.pop(task_id, None) or {}
        for cid, entry in remaining_children.items():
            child_entries.setdefault(cid, entry)
        popped_parent = _ACTIVE_ADAPTERS.pop(task_id, None)
        if popped_parent is not None:
            try:
                await popped_parent.close()
            except Exception:
                pass
        for c_adapter, _ in child_entries.values():
            try:
                await c_adapter.close()
            except Exception:
                pass
        await self._stop_opencode_servers(task_id, list(child_entries.keys()))
        _SESSION_REMEMBERED_PERMS.pop(task_id, None)
        updated = await self.repo.update_task(task_id, {"status": "aborted"})
        await self._record_and_publish(
            task_id,
            {"type": "task_aborted", "status": "aborted"},
        )
        return updated or await self.get_task(task_id)

    # ------------------------------------------------------------------
    # Model discovery & Automation promotion
    # ------------------------------------------------------------------

    async def list_coding_models(self) -> List[Dict[str, Any]]:
        airplane_lock = _is_airplane_lock()
        hardware_profile: Optional[Dict[str, Any]] = None
        try:
            from services.hardware import get_hardware_profile

            hardware_profile = get_hardware_profile()
        except Exception:
            hardware_profile = None

        classify_fit = None
        assess_readiness = None
        try:
            from services import model_fit_engine

            classify_fit = getattr(model_fit_engine, "classify_model_fit", None)
            assess_readiness = getattr(model_fit_engine, "assess_coding_readiness", None)
        except Exception:
            pass

        catalog_by_id: Dict[str, Dict[str, Any]] = {}
        try:
            from services.model_catalog import LOCAL_MODEL_CATALOG

            catalog_by_id = {
                str(e.get("id")): dict(e) for e in LOCAL_MODEL_CATALOG if e.get("id")
            }
        except Exception:
            pass

        results: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        # Installed local GGUF models
        try:
            from services.model_manager import model_manager

            for inst in model_manager.list_installed():
                mid = str(inst.get("id") or "")
                if not mid or mid in seen_ids:
                    continue
                seen_ids.add(mid)
                entry = {**catalog_by_id.get(mid, {}), **inst}
                fit = None
                if callable(classify_fit) and hardware_profile is not None:
                    try:
                        fit = classify_fit(entry, hardware_profile)
                    except Exception:
                        fit = None
                readiness: Dict[str, Any] = {}
                if callable(assess_readiness):
                    try:
                        readiness = assess_readiness(
                            entry,
                            fit=fit,
                            hardware_profile=hardware_profile,
                            is_cloud=False,
                            airplane_lock=airplane_lock,
                        )
                    except Exception as exc:
                        logger.debug("assess_coding_readiness failed for %s: %s", mid, exc)
                results.append(
                    {
                        "id": mid,
                        "name": entry.get("name") or mid,
                        "provider": entry.get("provider") or "local",
                        "is_cloud": False,
                        "parameter_size": entry.get("parameter_size"),
                        "context_window": entry.get("context_window"),
                        "supports_tools": bool(entry.get("supports_tools", False)),
                        "fit": fit,
                        "readiness": readiness,
                    }
                )
        except Exception as exc:
            logger.debug("Installed local model scan failed: %s", exc)

        # Connected cloud / remote models seeded in db["models"]
        try:
            cursor = self.db["models"].find({})
            async for doc in cursor:
                mid = str(doc.get("_id") or doc.get("id") or "")
                if not mid or mid in seen_ids:
                    continue
                if not mid.startswith(tuple(f"{p}:" for p in _KNOWN_REMOTE_PREFIXES)):
                    continue
                seen_ids.add(mid)
                provider, _ = _parse_provider(mid)
                is_cloud = provider in _CLOUD_PROVIDERS
                entry = {
                    **dict(doc),
                    "id": mid,
                    "provider": provider,
                    "supports_tools": bool(doc.get("supports_tools", True)),
                }
                readiness = {}
                if callable(assess_readiness):
                    try:
                        readiness = assess_readiness(
                            entry,
                            fit=None,
                            hardware_profile=hardware_profile,
                            is_cloud=is_cloud,
                            airplane_lock=airplane_lock,
                        )
                    except Exception as exc:
                        logger.debug("assess_coding_readiness failed for %s: %s", mid, exc)
                results.append(
                    {
                        "id": mid,
                        "name": doc.get("name") or mid,
                        "provider": provider,
                        "is_cloud": is_cloud,
                        "parameter_size": doc.get("parameter_size"),
                        "context_window": doc.get("context_window"),
                        "supports_tools": bool(entry.get("supports_tools", True)),
                        "fit": None,
                        "readiness": readiness,
                    }
                )
        except Exception as exc:
            logger.debug("Cloud model DB scan failed: %s", exc)

        return results

    async def promote_to_automation(
        self,
        task_id: str,
        req: CodePromoteAutomationRequest | Dict[str, Any],
    ) -> Dict[str, Any]:
        task = await self.get_task(task_id)
        if isinstance(req, CodePromoteAutomationRequest):
            req_data = req.model_dump()
        else:
            req_data = CodePromoteAutomationRequest.model_validate(req).model_dump()

        from models.automation_models import AutomationCreate
        from services.automation_service import AutomationService

        team = dict(task.get("team") or {})
        code_timeout = int(task.get("timeout_seconds") or 600)
        automation_payload = AutomationCreate(
            name=req_data["name"],
            description=req_data.get("description"),
            prompt=task["prompt"],
            model_id=team.get("orchestrator_model_id") or DEFAULT_SENTINEL,
            trigger_type=req_data["trigger_type"],
            interval_minutes=req_data.get("interval_minutes"),
            cron_expression=req_data.get("cron_expression"),
            watch_folder_path=req_data.get("watch_folder_path"),
            execution_policy=req_data["execution_policy"],
            timeout_seconds=min(600, max(10, code_timeout)),
            target_type="code_task",
            code_task_config={
                "workspace_root": task["workspace_root"],
                "team": team,
                "base_branch": task.get("base_branch"),
                "timeout_seconds": code_timeout,
            },
        )
        svc = AutomationService(self.db)
        return await svc.create_automation(automation_payload.model_dump())
