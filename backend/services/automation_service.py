"""
Governed Background Automations Service & Scheduler.

Runs scheduled (interval / cron), manual, and folder-watch routines on top of
Vesper's existing local/cloud ``model_dispatcher``, ``RAGService`` Local Docs,
``net_guard`` / ``dlp_service``, and SQLite audit log — while honoring:
- Enterprise policy ``allow_automations``
- Interactive GPU yielding (waits politely while foreground chat is active)
- Dry-run isolation (never writes files)
- Execution policy envelopes (``read_only`` | ``ask_approval`` | ``trusted``)
- Misfire catch-up coalescing (single catch-up run on wake, never storms)
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
import weakref
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from apscheduler.triggers.cron import CronTrigger

from repositories.automation_repository import (
    AutomationRepository,
    AutomationRunRepository,
)
from services.enterprise_policy import is_automations_allowed
from services.model_dispatcher import (
    DEFAULT_SENTINEL,
    _parse_provider,
    resolve_default_model,
    stream_chat,
)

logger = logging.getLogger(__name__)

_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
_FORBIDDEN_WRITE_PREFIXES = (
    "/etc",
    "/private/etc",
    "/System",
    "/bin",
    "/sbin",
    "/usr/bin",
    "/usr/sbin",
    "C:\\Windows",
)
_GRACE_SECONDS = 120.0
_ACTIVE_AUTOMATION_IDS: set[str] = set()
_RUN_REVIEW_LOCKS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, Dict[str, asyncio.Lock]
] = weakref.WeakKeyDictionary()
_FALLBACK_RUN_REVIEW_LOCKS: Dict[str, asyncio.Lock] = {}


def _get_run_review_lock(run_id: str) -> asyncio.Lock:
    """Return a loop-safe per-run lock serializing approve/reject transitions."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        lock = _FALLBACK_RUN_REVIEW_LOCKS.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            _FALLBACK_RUN_REVIEW_LOCKS[run_id] = lock
        return lock
    locks = _RUN_REVIEW_LOCKS.get(loop)
    if locks is None:
        locks = {}
        _RUN_REVIEW_LOCKS[loop] = locks
    lock = locks.get(run_id)
    if lock is None:
        lock = asyncio.Lock()
        locks[run_id] = lock
    return lock


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    try:
        cleaned = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def compute_next_run(
    trigger_type: str,
    interval_minutes: Optional[int] = None,
    cron_expression: Optional[str] = None,
    from_dt: Optional[datetime] = None,
) -> Optional[str]:
    """Compute the next strictly-future UTC ISO-8601 run time."""
    base = from_dt or _utc_now()
    if base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)

    if trigger_type == "interval":
        mins = max(5, int(interval_minutes or 60))
        return _iso_utc(base + timedelta(minutes=mins))

    if trigger_type == "cron":
        if not cron_expression or not cron_expression.strip():
            return None
        trigger = CronTrigger.from_crontab(cron_expression.strip(), timezone=timezone.utc)
        next_dt = trigger.get_next_fire_time(None, base)
        return _iso_utc(next_dt) if next_dt else None

    return None


def scan_folder_snapshot(folder_path: str, max_entries: int = 500) -> Dict[str, int]:
    """Scan up to depth 2 under ``folder_path`` and map relative paths to mtime_ns."""
    root = Path(folder_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        return {}

    snapshot: Dict[str, int] = {}
    count = 0

    for current_root, dirs, files in os.walk(root):
        rel_dir = Path(current_root).relative_to(root)
        depth = 0 if str(rel_dir) == "." else len(rel_dir.parts)
        dirs[:] = [
            d for d in sorted(dirs) if not d.startswith(".") and d not in _SKIP_DIRS
        ]
        if depth >= 2:
            dirs[:] = []

        for filename in sorted(files):
            if filename.startswith("."):
                continue
            fpath = Path(current_root) / filename
            try:
                st = fpath.stat()
            except OSError:
                continue
            rel = str(fpath.relative_to(root))
            snapshot[rel] = int(st.st_mtime_ns)
            count += 1
            if count >= max_entries:
                return snapshot

    return snapshot


def diff_folder_snapshots(
    prev: Optional[Dict[str, int]], curr: Dict[str, int]
) -> List[str]:
    """Return sorted relative paths that were added or modified since ``prev``."""
    prev_map = prev or {}
    changed = [
        rel
        for rel, mtime in curr.items()
        if rel not in prev_map or prev_map[rel] != mtime
    ]
    return sorted(changed)


def safe_write_markdown(target_path: str, content: str) -> str:
    """Safely and atomically write Markdown output to a non-system user path."""
    if not target_path or "\x00" in target_path:
        raise ValueError("Invalid output_save_path")

    resolved = Path(target_path).expanduser().resolve()
    resolved_str = str(resolved)
    for prefix in _FORBIDDEN_WRITE_PREFIXES:
        norm_prefix = prefix.rstrip("/\\")
        if resolved_str == norm_prefix or resolved_str.startswith(norm_prefix + os.sep):
            raise ValueError(
                f"Refusing to write automation output inside system path '{prefix}'"
            )

    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=resolved.parent,
            prefix=f".{resolved.name}.",
            suffix=".tmp",
            delete=False,
            mode="w",
            encoding="utf-8",
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(content)
            tmp_file.flush()
        os.replace(tmp_path, resolved)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return resolved_str


AUTOMATION_TEMPLATES: List[Dict[str, Any]] = [
    {
        "id": "morning-docs-briefing",
        "name": "Morning Local Docs Briefing",
        "description": "Synthesizes key takeaways, open risks, and action items from your local knowledge base every weekday morning.",
        "prompt": (
            "Date: {date}. Review the attached Local Docs context and produce a crisp "
            "morning executive briefing with: (1) Key updates, (2) Open risks or blockers, "
            "(3) Top 3 recommended actions today."
        ),
        "trigger_type": "cron",
        "cron_expression": "30 8 * * 1-5",
        "execution_policy": "read_only",
        "max_tokens": 1536,
        "timeout_seconds": 120,
    },
    {
        "id": "watched-folder-triage",
        "name": "Watched Folder Triage",
        "description": "Detects added or modified files in a local folder and drafts a structured triage summary awaiting your approval.",
        "prompt": (
            "Date: {date}. The following files changed in the watched folder:\n"
            "{folder_changes}\n\n"
            "Summarize what likely needs review, categorize priority (High/Medium/Low), "
            "and list concrete follow-up steps."
        ),
        "trigger_type": "folder_watch",
        "execution_policy": "ask_approval",
        "max_tokens": 1536,
        "timeout_seconds": 120,
    },
    {
        "id": "weekly-security-digest",
        "name": "Weekly Security & ABOM Digest",
        "description": "Prepares a Monday compliance check-in template reminding owners to verify model checksums, DLP rules, and audit exports.",
        "prompt": (
            "Date: {date}. Draft a concise weekly AI governance & security checklist covering: "
            "model SHA-256 verification status, Airplane Lock policy compliance, DLP redaction "
            "rule review, and audit/ABOM export sign-off."
        ),
        "trigger_type": "cron",
        "cron_expression": "0 9 * * 1",
        "execution_policy": "read_only",
        "max_tokens": 1200,
        "timeout_seconds": 90,
    },
    {
        "id": "daily-standup-draft",
        "name": "Daily Standup Draft",
        "description": "Creates a tight daily standup summary draft using attached notes and asks for your approval before saving.",
        "prompt": (
            "Date: {date}. Based on the available context, draft a short standup update with "
            "three bullets: Yesterday, Today, and Blockers. Keep it factual and ready to share."
        ),
        "trigger_type": "interval",
        "interval_minutes": 1440,
        "execution_policy": "ask_approval",
        "max_tokens": 1024,
        "timeout_seconds": 90,
    },
]


def _serialize_automation(doc: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(doc.get("_id") or doc.get("id")),
        "name": doc.get("name", ""),
        "description": doc.get("description"),
        "prompt": doc.get("prompt", ""),
        "model_id": doc.get("model_id", "__DEFAULT__"),
        "knowledge_base_id": doc.get("knowledge_base_id"),
        "trigger_type": doc.get("trigger_type", "manual"),
        "interval_minutes": doc.get("interval_minutes"),
        "cron_expression": doc.get("cron_expression"),
        "watch_folder_path": doc.get("watch_folder_path"),
        "execution_policy": doc.get("execution_policy", "read_only"),
        "output_save_path": doc.get("output_save_path"),
        "target_type": doc.get("target_type", "prompt"),
        "code_task_config": doc.get("code_task_config"),
        "max_tokens": int(doc.get("max_tokens", 2048)),
        "timeout_seconds": int(doc.get("timeout_seconds", 120)),
        "enabled": bool(doc.get("enabled", True)),
        "misfire_catchup": bool(doc.get("misfire_catchup", True)),
        "last_run_at": doc.get("last_run_at"),
        "last_run_status": doc.get("last_run_status"),
        "next_run_at": doc.get("next_run_at"),
        "run_count": int(doc.get("run_count", 0)),
        "created_at": str(doc["created_at"]) if doc.get("created_at") else None,
        "updated_at": str(doc["updated_at"]) if doc.get("updated_at") else None,
    }


def _serialize_run(doc: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(doc.get("_id") or doc.get("id")),
        "automation_id": doc.get("automation_id", ""),
        "automation_name": doc.get("automation_name", ""),
        "status": doc.get("status", "failed"),
        "trigger_source": doc.get("trigger_source", "manual"),
        "dry_run": bool(doc.get("dry_run", False)),
        "model_id": doc.get("model_id", ""),
        "output_text": doc.get("output_text", ""),
        "error_message": doc.get("error_message"),
        "citations": list(doc.get("citations") or []),
        "folder_changes": list(doc.get("folder_changes") or []),
        "proposed_artifact_path": doc.get("proposed_artifact_path"),
        "artifact_written": bool(doc.get("artifact_written", False)),
        "code_task_id": doc.get("code_task_id"),
        "diff_summary": doc.get("diff_summary"),
        "dlp_redactions": int(doc.get("dlp_redactions", 0)),
        "dlp_categories": list(doc.get("dlp_categories") or []),
        "prompt_tokens": int(doc.get("prompt_tokens", 0)),
        "completion_tokens": int(doc.get("completion_tokens", 0)),
        "duration_ms": int(doc.get("duration_ms", 0)),
        "review_note": doc.get("review_note"),
        "reviewed_at": doc.get("reviewed_at"),
        "started_at": str(doc["started_at"]) if doc.get("started_at") else None,
        "completed_at": str(doc["completed_at"]) if doc.get("completed_at") else None,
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
            resource_type="automation",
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
    await asyncio.to_thread(
        _emit_audit,
        action_name,
        resource_id,
        details=details,
        error=error,
    )


class AutomationService:
    """CRUD, execution, dry-run, RAG grounding, and approval gates for automations."""

    def __init__(self, db: Any):
        self.db = db
        self.repo = AutomationRepository(db)
        self.run_repo = AutomationRunRepository(db)

    def _require_policy_allowed(self) -> None:
        if not is_automations_allowed():
            raise PermissionError(
                "Background automations are disabled by enterprise policy."
            )

    async def list_automations(self) -> List[Dict[str, Any]]:
        docs = await self.repo.list_all()
        return [_serialize_automation(d) for d in docs]

    async def get_automation(self, automation_id: str) -> Optional[Dict[str, Any]]:
        doc = await self.repo.get_by_id(automation_id)
        return _serialize_automation(doc) if doc else None

    async def list_runs(
        self,
        *,
        automation_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        docs = await self.run_repo.list_runs(
            automation_id=automation_id, status=status, limit=limit
        )
        return [_serialize_run(d) for d in docs]

    async def create_automation(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._require_policy_allowed()
        data = dict(payload)
        next_run_at = (
            compute_next_run(
                data["trigger_type"],
                interval_minutes=data.get("interval_minutes"),
                cron_expression=data.get("cron_expression"),
            )
            if data.get("enabled", True)
            else None
        )
        data["next_run_at"] = next_run_at
        if data.get("trigger_type") == "folder_watch" and data.get("watch_folder_path"):
            data["folder_snapshot"] = await asyncio.to_thread(
                scan_folder_snapshot, data["watch_folder_path"]
            )
        doc = await self.repo.create_automation(data)
        serialized = _serialize_automation(doc)
        await _emit_audit_async(
            "AUTOMATION_CREATED",
            serialized["id"],
            details={
                "name": serialized["name"],
                "trigger_type": serialized["trigger_type"],
                "execution_policy": serialized["execution_policy"],
            },
        )
        return serialized

    async def update_automation(
        self, automation_id: str, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        self._require_policy_allowed()
        existing = await self.repo.get_by_id(automation_id)
        if not existing:
            return None

        merged = {**existing, **updates}
        trigger_type = merged.get("trigger_type", "manual")
        if trigger_type == "cron":
            cron_expr = (merged.get("cron_expression") or "").strip()
            if not cron_expr or len(cron_expr.split()) != 5:
                raise ValueError("cron_expression must be a 5-field crontab expression")
            CronTrigger.from_crontab(cron_expr)
            updates["cron_expression"] = cron_expr
        elif trigger_type == "interval":
            if merged.get("interval_minutes") is None:
                raise ValueError("interval_minutes is required when trigger_type='interval'")
        elif trigger_type == "folder_watch":
            watch_path = (merged.get("watch_folder_path") or "").strip()
            if not watch_path:
                raise ValueError("watch_folder_path is required when trigger_type='folder_watch'")
            updates["watch_folder_path"] = watch_path
            if "watch_folder_path" in updates:
                updates["folder_snapshot"] = await asyncio.to_thread(
                    scan_folder_snapshot, watch_path
                )

        if "output_save_path" in updates and updates["output_save_path"] is not None:
            cleaned = str(updates["output_save_path"]).strip()
            if "\x00" in cleaned:
                raise ValueError("output_save_path must not contain null bytes")
            updates["output_save_path"] = cleaned or None

        if any(
            k in updates
            for k in ("trigger_type", "interval_minutes", "cron_expression", "enabled")
        ):
            updates["next_run_at"] = (
                compute_next_run(
                    trigger_type,
                    interval_minutes=merged.get("interval_minutes"),
                    cron_expression=merged.get("cron_expression"),
                )
                if merged.get("enabled", True)
                else None
            )

        doc = await self.repo.update_automation(automation_id, updates)
        if not doc:
            return None
        serialized = _serialize_automation(doc)
        await _emit_audit_async(
            "AUTOMATION_UPDATED",
            serialized["id"],
            details={"updated_fields": sorted(updates.keys())},
        )
        return serialized

    async def delete_automation(self, automation_id: str) -> bool:
        self._require_policy_allowed()
        deleted = await self.repo.delete_automation(automation_id)
        if deleted:
            await _emit_audit_async("AUTOMATION_DELETED", automation_id)
        return deleted

    async def _build_rag_context(
        self, kb_id: str, query: str
    ) -> tuple[str, List[Dict[str, Any]]]:
        try:
            from repositories.chunk_repository import ChunkRepository
            from repositories.document_repository import DocumentRepository
            from repositories.knowledge_base_repository import KnowledgeBaseRepository
            from services.rag_service import RAGService

            rag = RAGService(
                KnowledgeBaseRepository(self.db),
                DocumentRepository(self.db),
                ChunkRepository(self.db),
            )
            results = await rag.query(kb_id=kb_id, query=query, top_k=5)
            if not results:
                return "", []
            citations: List[Dict[str, Any]] = []
            blocks: List[str] = []
            for idx, hit in enumerate(results, start=1):
                src = (
                    hit.get("filename")
                    or hit.get("source")
                    or hit.get("doc_id")
                    or hit.get("document_id")
                    or f"Source {idx}"
                )
                text = (
                    hit.get("excerpt")
                    or hit.get("text")
                    or hit.get("content")
                    or ""
                ).strip()
                if text:
                    blocks.append(f"[{idx}] {src}:\n{text}")
                citations.append(
                    {
                        "index": idx,
                        "source": src,
                        "score": hit.get("score"),
                        "page": hit.get("page"),
                    }
                )
            return "\n\n".join(blocks), citations
        except Exception as exc:
            logger.warning("RAG lookup failed for automation KB %s: %s", kb_id, exc)
            return "", []

    async def _resolve_effective_model_id(self, model_id: Optional[str]) -> str:
        effective = (model_id or "").strip()
        if not effective or effective == DEFAULT_SENTINEL:
            try:
                resolved = await resolve_default_model(self.db)
                return str(resolved or "local:default")
            except Exception:
                return "local:default"
        return effective

    async def _yield_for_interactive_chat(
        self,
        model_id: str,
        wait_seconds: float,
        *,
        include_coding: bool = True,
    ) -> bool:
        effective_model_id = await self._resolve_effective_model_id(model_id)
        provider, _ = _parse_provider(effective_model_id)
        if provider != "local":
            return True
        try:
            from services.local_model_service import local_model_service
        except Exception:
            return True

        return await local_model_service.wait_for_foreground_idle(
            wait_seconds,
            include_coding=include_coding,
        )

    async def _defer_run(
        self,
        automation_id: str,
        doc: Dict[str, Any],
        run_id: str,
        run_doc: Dict[str, Any],
        *,
        trigger_source: str,
        t0: float,
    ) -> Dict[str, Any]:
        completed_at = _iso_utc(_utc_now())
        duration_ms = int((time.monotonic() - t0) * 1000)
        error_msg = "Deferred: local GPU busy with foreground chat or coding."
        updated_run = await self.run_repo.update_run(
            run_id,
            {
                "status": "deferred",
                "error_message": error_msg,
                "duration_ms": duration_ms,
                "completed_at": completed_at,
            },
        )
        retry_next = (
            _iso_utc(_utc_now() + timedelta(minutes=2))
            if doc.get("enabled", True)
            else None
        )
        await self.repo.record_run_metadata(
            automation_id,
            status="deferred",
            last_run_at=completed_at,
            next_run_at=retry_next,
            increment_count=False,
        )
        await _emit_audit_async(
            "AUTOMATION_DEFERRED",
            automation_id,
            details={
                "run_id": run_id,
                "trigger_source": trigger_source,
                "reason": error_msg,
            },
        )
        return _serialize_run(updated_run or run_doc)

    async def _discard_task_shielded(
        self, orchestrator: Any, code_task_id: str
    ) -> None:
        async def _discard() -> None:
            try:
                await orchestrator.discard_task(code_task_id)
            except BaseException:
                logger.debug(
                    "Failed to discard worktree for automation code task %s",
                    code_task_id,
                )

        try:
            await asyncio.shield(_discard())
        except BaseException:
            pass

    async def _mark_run_cancelled(self, run_id: str, t0: float) -> None:
        completed_at = _iso_utc(_utc_now())
        duration_ms = int((time.monotonic() - t0) * 1000)

        async def _persist() -> None:
            try:
                await self.run_repo.update_run(
                    run_id,
                    {
                        "status": "failed",
                        "error_message": "Cancelled",
                        "duration_ms": duration_ms,
                        "completed_at": completed_at,
                    },
                )
            except BaseException:
                logger.debug("Failed to persist cancelled status for run %s", run_id)

        try:
            await asyncio.shield(_persist())
        except BaseException:
            pass

    async def run_automation(
        self,
        automation_id: str,
        *,
        dry_run: bool = False,
        trigger_source: str = "manual",
        folder_changes: Optional[List[str]] = None,
        interactive_wait_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        doc = await self.repo.get_by_id(automation_id)
        if not doc:
            raise LookupError(f"Automation '{automation_id}' not found")

        started_at = _iso_utc(_utc_now())
        if not is_automations_allowed():
            blocked_run = await self.run_repo.create_run(
                {
                    "automation_id": automation_id,
                    "automation_name": doc.get("name", ""),
                    "status": "blocked_policy",
                    "trigger_source": trigger_source,
                    "dry_run": dry_run,
                    "model_id": doc.get("model_id", "__DEFAULT__"),
                    "output_text": "",
                    "error_message": "Blocked by enterprise policy (allow_automations=false).",
                    "citations": [],
                    "folder_changes": list(folder_changes or []),
                    "artifact_written": False,
                    "dlp_redactions": 0,
                    "dlp_categories": [],
                    "started_at": started_at,
                    "completed_at": _iso_utc(_utc_now()),
                }
            )
            await _emit_audit_async(
                "AUTOMATION_FAILED",
                automation_id,
                error=True,
                details={"reason": "blocked_policy", "run_id": str(blocked_run.get("_id") or blocked_run.get("id"))},
            )
            raise PermissionError(
                "Background automations are disabled by enterprise policy."
            )

        t0 = time.monotonic()
        is_background = trigger_source in ("schedule", "catchup", "folder_watch")
        added_active = False
        if not dry_run and automation_id not in _ACTIVE_AUTOMATION_IDS:
            _ACTIVE_AUTOMATION_IDS.add(automation_id)
            added_active = True
        try:
            if doc.get("target_type") == "code_task":
                return await self._run_code_task_automation(
                    automation_id,
                    doc,
                    started_at=started_at,
                    t0=t0,
                    dry_run=dry_run,
                    trigger_source=trigger_source,
                    folder_changes=folder_changes,
                    interactive_wait_seconds=interactive_wait_seconds,
                )

            run_doc = await self.run_repo.create_run(
                {
                    "automation_id": automation_id,
                    "automation_name": doc.get("name", ""),
                    "status": "running",
                    "trigger_source": trigger_source,
                    "dry_run": dry_run,
                    "model_id": doc.get("model_id", "__DEFAULT__"),
                    "output_text": "",
                    "citations": [],
                    "folder_changes": list(folder_changes or []),
                    "proposed_artifact_path": doc.get("output_save_path"),
                    "artifact_written": False,
                    "dlp_redactions": 0,
                    "dlp_categories": [],
                    "started_at": started_at,
                }
            )
            run_id = str(run_doc.get("_id") or run_doc.get("id"))

            try:
                model_id = doc.get("model_id") or "__DEFAULT__"
                idle = await self._yield_for_interactive_chat(
                    model_id,
                    interactive_wait_seconds,
                    include_coding=is_background,
                )
                if is_background and not idle:
                    return await self._defer_run(
                        automation_id,
                        doc,
                        run_id,
                        run_doc,
                        trigger_source=trigger_source,
                        t0=t0,
                    )

                today_str = _utc_now().strftime("%Y-%m-%d")
                changes_list = list(folder_changes or [])
                changes_block = (
                    "\n".join(f"- {p}" for p in changes_list)
                    if changes_list
                    else "- (no file changes reported)"
                )
                rendered_prompt = (
                    str(doc.get("prompt") or "")
                    .replace("{date}", today_str)
                    .replace("{folder_changes}", changes_block)
                )

                citations: List[Dict[str, Any]] = []
                kb_id = doc.get("knowledge_base_id")
                if kb_id:
                    rag_context, citations = await self._build_rag_context(
                        kb_id, rendered_prompt
                    )
                    if rag_context:
                        rendered_prompt = (
                            "Use the following Local Docs context (cite using [1], [2], ...):\n\n"
                            f"{rag_context}\n\n---\n\n{rendered_prompt}"
                        )

                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are Vesper's governed background automation assistant. "
                            "Produce concise, structured, factual output."
                        ),
                    },
                    {"role": "user", "content": rendered_prompt},
                ]

                chunks: List[str] = []
                dlp_redactions = 0
                dlp_categories: List[str] = []
                usage: Dict[str, Any] = {}
                timeout_s = float(doc.get("timeout_seconds", 120))
                max_tokens = int(doc.get("max_tokens", 2048))

                async def _consume() -> None:
                    nonlocal dlp_redactions, dlp_categories, usage
                    async for event in stream_chat(
                        model_id,
                        messages,
                        db=self.db,
                        temperature=0.3,
                        max_tokens=max_tokens,
                    ):
                        etype = event.get("type")
                        if etype == "delta":
                            chunks.append(str(event.get("content") or ""))
                        elif etype == "dlp_redacted":
                            summary = event.get("summary") or {}
                            dlp_redactions += int(summary.get("total_redactions", 0))
                            for cat in summary.get("categories") or []:
                                if cat not in dlp_categories:
                                    dlp_categories.append(cat)
                        elif etype == "done":
                            usage = event.get("usage") or {}

                await asyncio.wait_for(_consume(), timeout=timeout_s)

                output_text = "".join(chunks)
                exec_policy = doc.get("execution_policy", "read_only")
                save_path = doc.get("output_save_path")
                artifact_written = False
                proposed_path: Optional[str] = save_path

                if dry_run:
                    final_status = "completed"
                    artifact_written = False
                elif exec_policy == "ask_approval":
                    final_status = "awaiting_approval"
                    artifact_written = False
                elif exec_policy == "trusted":
                    final_status = "completed"
                    if save_path:
                        proposed_path = await asyncio.to_thread(
                            safe_write_markdown, save_path, output_text
                        )
                        artifact_written = True
                else:
                    final_status = "completed"
                    artifact_written = False

                completed_at = _iso_utc(_utc_now())
                duration_ms = int((time.monotonic() - t0) * 1000)

                updated_run = await self.run_repo.update_run(
                    run_id,
                    {
                        "status": final_status,
                        "output_text": output_text,
                        "citations": citations,
                        "proposed_artifact_path": proposed_path,
                        "artifact_written": artifact_written,
                        "dlp_redactions": dlp_redactions,
                        "dlp_categories": dlp_categories,
                        "prompt_tokens": int((usage or {}).get("prompt_tokens", 0) or 0),
                        "completion_tokens": int(
                            (usage or {}).get("completion_tokens", 0) or 0
                        ),
                        "duration_ms": duration_ms,
                        "completed_at": completed_at,
                    },
                )

                next_run_at = (
                    compute_next_run(
                        doc.get("trigger_type", "manual"),
                        interval_minutes=doc.get("interval_minutes"),
                        cron_expression=doc.get("cron_expression"),
                    )
                    if doc.get("enabled", True)
                    else None
                )
                await self.repo.record_run_metadata(
                    automation_id,
                    status=final_status,
                    last_run_at=completed_at,
                    next_run_at=next_run_at,
                )
                await _emit_audit_async(
                    "AUTOMATION_EXECUTED",
                    automation_id,
                    details={
                        "run_id": run_id,
                        "status": final_status,
                        "dry_run": dry_run,
                        "trigger_source": trigger_source,
                        "dlp_redactions": dlp_redactions,
                        "artifact_written": artifact_written,
                    },
                )
                return _serialize_run(updated_run or run_doc)

            except asyncio.CancelledError:
                await self._mark_run_cancelled(run_id, t0)
                raise

            except Exception as exc:
                completed_at = _iso_utc(_utc_now())
                duration_ms = int((time.monotonic() - t0) * 1000)
                updated_run = await self.run_repo.update_run(
                    run_id,
                    {
                        "status": "failed",
                        "error_message": str(exc) or type(exc).__name__,
                        "duration_ms": duration_ms,
                        "completed_at": completed_at,
                    },
                )
                next_run_at = (
                    compute_next_run(
                        doc.get("trigger_type", "manual"),
                        interval_minutes=doc.get("interval_minutes"),
                        cron_expression=doc.get("cron_expression"),
                    )
                    if doc.get("enabled", True)
                    else None
                )
                await self.repo.record_run_metadata(
                    automation_id,
                    status="failed",
                    last_run_at=completed_at,
                    next_run_at=next_run_at,
                )
                await _emit_audit_async(
                    "AUTOMATION_FAILED",
                    automation_id,
                    error=True,
                    details={
                        "run_id": run_id,
                        "trigger_source": trigger_source,
                        "error": str(exc) or type(exc).__name__,
                    },
                )
                return _serialize_run(updated_run or run_doc)
        finally:
            if added_active:
                _ACTIVE_AUTOMATION_IDS.discard(automation_id)

    async def _run_code_task_automation(
        self,
        automation_id: str,
        doc: Dict[str, Any],
        *,
        started_at: str,
        t0: float,
        dry_run: bool,
        trigger_source: str,
        folder_changes: Optional[List[str]] = None,
        interactive_wait_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        from services.enterprise_policy import is_code_agent_allowed

        if not is_code_agent_allowed():
            blocked_run = await self.run_repo.create_run(
                {
                    "automation_id": automation_id,
                    "automation_name": doc.get("name", ""),
                    "status": "blocked_policy",
                    "trigger_source": trigger_source,
                    "dry_run": dry_run,
                    "model_id": doc.get("model_id", "__DEFAULT__"),
                    "output_text": "",
                    "error_message": "Blocked by enterprise policy (allow_code_agent=false).",
                    "citations": [],
                    "folder_changes": list(folder_changes or []),
                    "artifact_written": False,
                    "code_task_id": None,
                    "diff_summary": None,
                    "dlp_redactions": 0,
                    "dlp_categories": [],
                    "started_at": started_at,
                    "completed_at": _iso_utc(_utc_now()),
                }
            )
            await _emit_audit_async(
                "AUTOMATION_FAILED",
                automation_id,
                error=True,
                details={
                    "reason": "blocked_code_agent_policy",
                    "run_id": str(blocked_run.get("_id") or blocked_run.get("id")),
                },
            )
            raise PermissionError("Code Agent is disabled by enterprise policy.")

        run_doc = await self.run_repo.create_run(
            {
                "automation_id": automation_id,
                "automation_name": doc.get("name", ""),
                "status": "running",
                "trigger_source": trigger_source,
                "dry_run": dry_run,
                "model_id": doc.get("model_id", "__DEFAULT__"),
                "output_text": "",
                "citations": [],
                "folder_changes": list(folder_changes or []),
                "proposed_artifact_path": doc.get("output_save_path"),
                "artifact_written": False,
                "code_task_id": None,
                "diff_summary": None,
                "dlp_redactions": 0,
                "dlp_categories": [],
                "started_at": started_at,
            }
        )
        run_id = str(run_doc.get("_id") or run_doc.get("id"))

        is_background = trigger_source in ("schedule", "catchup", "folder_watch")
        orchestrator: Any = None
        code_task_id: Optional[str] = None
        code_orch_mod: Any = None
        current_task = asyncio.current_task()
        registered_active_task = False
        worktree_finalized = False
        try:
            cfg = dict(doc.get("code_task_config") or {})
            team = dict(cfg.get("team") or {})
            orch_model_id = (
                team.get("orchestrator_model_id")
                or doc.get("model_id")
                or DEFAULT_SENTINEL
            )
            candidate_model_ids: List[str] = [str(orch_model_id)]
            for sub in team.get("sub_agents") or []:
                if isinstance(sub, dict) and sub.get("model_id"):
                    candidate_model_ids.append(str(sub["model_id"]))

            uses_local = False
            for mid in candidate_model_ids:
                effective_mid = await self._resolve_effective_model_id(mid)
                if _parse_provider(effective_mid)[0] == "local":
                    uses_local = True
                    break

            if is_background and uses_local:
                idle = await self._yield_for_interactive_chat(
                    "local:default",
                    interactive_wait_seconds,
                    include_coding=True,
                )
                if not idle:
                    return await self._defer_run(
                        automation_id,
                        doc,
                        run_id,
                        run_doc,
                        trigger_source=trigger_source,
                        t0=t0,
                    )

            from models.coding_models import CodeTaskCreate
            from services import code_orchestrator_service as _code_orch_mod
            from services.code_orchestrator_service import CodeOrchestratorService

            code_orch_mod = _code_orch_mod

            today_str = _utc_now().strftime("%Y-%m-%d")
            changes_list = list(folder_changes or [])
            changes_block = (
                "\n".join(f"- {p}" for p in changes_list)
                if changes_list
                else "- (no file changes reported)"
            )
            rendered_prompt = (
                str(doc.get("prompt") or "")
                .replace("{date}", today_str)
                .replace("{folder_changes}", changes_block)
            )

            workspace_root = str(cfg.get("workspace_root") or "").strip()
            if not workspace_root:
                raise ValueError(
                    "code_task automation requires code_task_config.workspace_root"
                )

            if not team.get("orchestrator_model_id"):
                team["orchestrator_model_id"] = doc.get("model_id") or DEFAULT_SENTINEL
            # Prevent unattended decomposed runs from stalling on manual plan approval.
            if team.get("orchestration_mode") == "decomposed":
                team["auto_approve_plan"] = True

            code_timeout = int(
                cfg.get("timeout_seconds") or doc.get("timeout_seconds", 600)
            )
            code_timeout = max(30, min(3600, code_timeout))

            task_payload = CodeTaskCreate(
                title=str(doc.get("name") or "Scheduled Code Task")[:160],
                prompt=rendered_prompt,
                workspace_root=workspace_root,
                team=team,
                base_branch=cfg.get("base_branch"),
                timeout_seconds=code_timeout,
            )

            orchestrator = CodeOrchestratorService(self.db)
            created_task = await orchestrator.create_task(
                task_payload, auto_start=False
            )
            code_task_id = str(created_task.get("_id") or created_task.get("id"))
            await self.run_repo.update_run(run_id, {"code_task_id": code_task_id})

            if current_task is not None:
                code_orch_mod._ACTIVE_TASKS[code_task_id] = current_task
                registered_active_task = True

            allow_shell = doc.get("execution_policy") == "trusted"
            if team.get("orchestration_mode") == "decomposed":
                phase_coro = orchestrator.run_plan_phase(
                    code_task_id,
                    background=is_background,
                    unattended=is_background,
                    unattended_allow_shell=allow_shell,
                )
            else:
                phase_coro = orchestrator.run_delegated(
                    code_task_id,
                    background=is_background,
                    unattended=is_background,
                    unattended_allow_shell=allow_shell,
                )
            done_task = await asyncio.wait_for(phase_coro, timeout=float(code_timeout))

            diff_summary = done_task.get("diff_summary") or {
                "files": [],
                "file_count": 0,
                "has_changes": False,
                "additions": 0,
                "deletions": 0,
            }
            has_changes = bool(diff_summary.get("has_changes"))
            exec_policy = doc.get("execution_policy", "read_only")
            artifact_written = False

            if dry_run or exec_policy == "read_only":
                await orchestrator.discard_task(code_task_id)
                worktree_finalized = True
                final_status = "completed"
                artifact_written = False
            elif exec_policy == "ask_approval":
                if has_changes:
                    final_status = "awaiting_approval"
                else:
                    await orchestrator.discard_task(code_task_id)
                    final_status = "completed"
                worktree_finalized = True
                artifact_written = False
            elif exec_policy == "trusted":
                if has_changes:
                    await orchestrator.apply_task(code_task_id)
                    artifact_written = True
                else:
                    await orchestrator.discard_task(code_task_id)
                worktree_finalized = True
                final_status = "completed"
            else:
                await orchestrator.discard_task(code_task_id)
                worktree_finalized = True
                final_status = "completed"

            completed_at = _iso_utc(_utc_now())
            duration_ms = int((time.monotonic() - t0) * 1000)
            output_text = (
                done_task.get("review_summary")
                or done_task.get("output_summary")
                or f"Code task {code_task_id} completed ({diff_summary.get('file_count', 0)} file(s) changed)."
            )

            updated_run = await self.run_repo.update_run(
                run_id,
                {
                    "status": final_status,
                    "output_text": output_text,
                    "code_task_id": code_task_id,
                    "diff_summary": diff_summary,
                    "artifact_written": artifact_written,
                    "duration_ms": duration_ms,
                    "completed_at": completed_at,
                },
            )
            next_run_at = (
                compute_next_run(
                    doc.get("trigger_type", "manual"),
                    interval_minutes=doc.get("interval_minutes"),
                    cron_expression=doc.get("cron_expression"),
                )
                if doc.get("enabled", True)
                else None
            )
            await self.repo.record_run_metadata(
                automation_id,
                status=final_status,
                last_run_at=completed_at,
                next_run_at=next_run_at,
            )
            await _emit_audit_async(
                "AUTOMATION_EXECUTED",
                automation_id,
                details={
                    "run_id": run_id,
                    "code_task_id": code_task_id,
                    "status": final_status,
                    "dry_run": dry_run,
                    "artifact_written": artifact_written,
                },
            )
            return _serialize_run(updated_run or run_doc)
        except asyncio.CancelledError:
            if orchestrator is not None and code_task_id and not worktree_finalized:
                await self._discard_task_shielded(orchestrator, code_task_id)
            await self._mark_run_cancelled(run_id, t0)
            raise
        except Exception as exc:
            if orchestrator is not None and code_task_id and not worktree_finalized:
                try:
                    await orchestrator.discard_task(code_task_id)
                except Exception:
                    logger.debug(
                        "Failed to discard worktree for failed automation code task %s",
                        code_task_id,
                    )
            error_msg = str(exc) or type(exc).__name__
            completed_at = _iso_utc(_utc_now())
            duration_ms = int((time.monotonic() - t0) * 1000)
            updated_run = await self.run_repo.update_run(
                run_id,
                {
                    "status": "failed",
                    "error_message": error_msg,
                    "duration_ms": duration_ms,
                    "completed_at": completed_at,
                },
            )
            next_run_at = (
                compute_next_run(
                    doc.get("trigger_type", "manual"),
                    interval_minutes=doc.get("interval_minutes"),
                    cron_expression=doc.get("cron_expression"),
                )
                if doc.get("enabled", True)
                else None
            )
            await self.repo.record_run_metadata(
                automation_id,
                status="failed",
                last_run_at=completed_at,
                next_run_at=next_run_at,
            )
            await _emit_audit_async(
                "AUTOMATION_FAILED",
                automation_id,
                error=True,
                details={"run_id": run_id, "error": error_msg},
            )
            return _serialize_run(updated_run or run_doc)
        finally:
            if (
                registered_active_task
                and code_orch_mod is not None
                and code_task_id
                and current_task is not None
            ):
                if code_orch_mod._ACTIVE_TASKS.get(code_task_id) is current_task:
                    code_orch_mod._ACTIVE_TASKS.pop(code_task_id, None)

    async def approve_run(
        self, run_id: str, note: Optional[str] = None
    ) -> Dict[str, Any]:
        async with _get_run_review_lock(run_id):
            run_doc = await self.run_repo.get_by_id(run_id)
            if not run_doc:
                raise LookupError(f"Automation run '{run_id}' not found")
            if run_doc.get("status") != "awaiting_approval":
                raise ValueError(
                    f"Run '{run_id}' is in state '{run_doc.get('status')}', not 'awaiting_approval'"
                )

            artifact_written = False
            proposed_path = run_doc.get("proposed_artifact_path")
            code_task_id = run_doc.get("code_task_id")
            if code_task_id and not run_doc.get("dry_run"):
                from services.code_orchestrator_service import CodeOrchestratorService

                await CodeOrchestratorService(self.db).apply_task(str(code_task_id))
                artifact_written = True
            elif proposed_path and not run_doc.get("dry_run"):
                proposed_path = await asyncio.to_thread(
                    safe_write_markdown, proposed_path, run_doc.get("output_text", "")
                )
                artifact_written = True

            reviewed_at = _iso_utc(_utc_now())
            updated = await self.run_repo.update_run(
                run_id,
                {
                    "status": "approved",
                    "proposed_artifact_path": proposed_path,
                    "artifact_written": artifact_written,
                    "review_note": note,
                    "reviewed_at": reviewed_at,
                },
            )
            await _emit_audit_async(
                "AUTOMATION_APPROVED",
                run_doc.get("automation_id", ""),
                details={
                    "run_id": run_id,
                    "code_task_id": code_task_id,
                    "artifact_written": artifact_written,
                },
            )
            return _serialize_run(updated or run_doc)

    async def reject_run(
        self, run_id: str, note: Optional[str] = None
    ) -> Dict[str, Any]:
        async with _get_run_review_lock(run_id):
            run_doc = await self.run_repo.get_by_id(run_id)
            if not run_doc:
                raise LookupError(f"Automation run '{run_id}' not found")
            if run_doc.get("status") != "awaiting_approval":
                raise ValueError(
                    f"Run '{run_id}' is in state '{run_doc.get('status')}', not 'awaiting_approval'"
                )

            code_task_id = run_doc.get("code_task_id")
            if code_task_id:
                from services.code_orchestrator_service import CodeOrchestratorService

                await CodeOrchestratorService(self.db).discard_task(str(code_task_id))

            reviewed_at = _iso_utc(_utc_now())
            updated = await self.run_repo.update_run(
                run_id,
                {
                    "status": "rejected",
                    "artifact_written": False,
                    "review_note": note,
                    "reviewed_at": reviewed_at,
                },
            )
            await _emit_audit_async(
                "AUTOMATION_REJECTED",
                run_doc.get("automation_id", ""),
                details={"run_id": run_id, "code_task_id": code_task_id},
            )
            return _serialize_run(updated or run_doc)


class AutomationScheduler:
    """Background sweep loop mirroring ``PersonalDocsScheduler``."""

    def __init__(
        self,
        db: Any,
        tick_seconds: int = 30,
        max_concurrent_runs: int = 4,
    ):
        self.db = db
        self._tick = max(1, int(tick_seconds))
        self._max_concurrent_runs = max(1, int(max_concurrent_runs))
        self._task: Optional[asyncio.Task] = None
        self._stopping = False
        self._in_flight: set[str] = set()
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()
        self._fallback_semaphore: Optional[asyncio.Semaphore] = None
        self._last_tick_at: Optional[str] = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Return a loop-local concurrency semaphore limiting parallel runs."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if self._fallback_semaphore is None:
                self._fallback_semaphore = asyncio.Semaphore(self._max_concurrent_runs)
            return self._fallback_semaphore
        sem = self._semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self._max_concurrent_runs)
            self._semaphores[loop] = sem
        return sem

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stopping = False
        self._task = asyncio.create_task(self._run())
        logger.info("AutomationScheduler started (tick=%ss)", self._tick)

    async def drain(self, timeout: Optional[float] = None) -> None:
        """Wait for all currently dispatched automation tasks to finish."""
        tasks = list(self._running_tasks.values())
        if not tasks:
            return
        if timeout is not None:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout,
            )
        else:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def stop(self) -> None:
        self._stopping = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        tasks = list(self._running_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._running_tasks.clear()
        self._in_flight.clear()
        logger.info("AutomationScheduler stopped")

    def get_status(self) -> Dict[str, Any]:
        return {
            "running": self._task is not None and not self._task.done(),
            "policy_allowed": is_automations_allowed(),
            "tick_seconds": self._tick,
            "in_flight_count": len(self._in_flight),
            "last_tick_at": self._last_tick_at,
            "max_concurrent_runs": self._max_concurrent_runs,
            "active_task_ids": sorted(self._running_tasks.keys()),
        }

    async def _execute_dispatched(
        self,
        aid: str,
        *,
        trigger_source: str,
        folder_changes: Optional[List[str]] = None,
    ) -> None:
        try:
            async with self._get_semaphore():
                await AutomationService(self.db).run_automation(
                    aid,
                    trigger_source=trigger_source,
                    folder_changes=folder_changes,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Dispatched automation %s failed", aid)
        finally:
            self._in_flight.discard(aid)
            if self._running_tasks.get(aid) is asyncio.current_task():
                self._running_tasks.pop(aid, None)

    async def tick_once(
        self, *, now: Optional[datetime] = None, wait: bool = True
    ) -> List[str]:
        """Run one deterministic sweep pass; returns IDs of automations dispatched."""
        cur_now = now or _utc_now()
        self._last_tick_at = _iso_utc(cur_now)
        if not is_automations_allowed():
            return []

        svc = AutomationService(self.db)
        enabled = await svc.repo.list_enabled()
        executed: List[str] = []
        spawned_tasks: List[asyncio.Task] = []

        for doc in enabled:
            aid = str(doc.get("_id") or doc.get("id"))
            if aid in self._in_flight or aid in _ACTIVE_AUTOMATION_IDS:
                continue

            trigger_type = doc.get("trigger_type", "manual")
            source: Optional[str] = None
            changes: Optional[List[str]] = None

            if trigger_type in ("interval", "cron"):
                next_dt = _parse_iso(doc.get("next_run_at"))
                if next_dt is None:
                    new_next = compute_next_run(
                        trigger_type,
                        interval_minutes=doc.get("interval_minutes"),
                        cron_expression=doc.get("cron_expression"),
                        from_dt=cur_now,
                    )
                    await svc.repo.update_automation(aid, {"next_run_at": new_next})
                    continue

                if cur_now < next_dt:
                    continue

                overdue_s = (cur_now - next_dt).total_seconds()
                misfire_catchup = bool(doc.get("misfire_catchup", True))
                # Always advance next_run_at strictly beyond cur_now so missed ticks coalesce
                future_next = compute_next_run(
                    trigger_type,
                    interval_minutes=doc.get("interval_minutes"),
                    cron_expression=doc.get("cron_expression"),
                    from_dt=cur_now,
                )
                await svc.repo.update_automation(aid, {"next_run_at": future_next})

                if overdue_s > _GRACE_SECONDS and not misfire_catchup:
                    continue

                source = "catchup" if overdue_s > _GRACE_SECONDS else "schedule"

            elif trigger_type == "folder_watch":
                watch_path = doc.get("watch_folder_path")
                if not watch_path:
                    continue
                curr_snap = await asyncio.to_thread(scan_folder_snapshot, watch_path)
                prev_snap = doc.get("folder_snapshot")
                if prev_snap is None:
                    await svc.repo.update_folder_snapshot(aid, curr_snap)
                    continue
                changes = diff_folder_snapshots(prev_snap, curr_snap)
                if not changes:
                    continue
                await svc.repo.update_folder_snapshot(aid, curr_snap)
                source = "folder_watch"

            if source is not None:
                self._in_flight.add(aid)
                task = asyncio.create_task(
                    self._execute_dispatched(
                        aid,
                        trigger_source=source,
                        folder_changes=changes,
                    )
                )
                self._running_tasks[aid] = task
                executed.append(aid)
                spawned_tasks.append(task)

        if wait and spawned_tasks:
            await asyncio.gather(*spawned_tasks, return_exceptions=True)

        return executed

    async def _run(self) -> None:
        while not self._stopping:
            try:
                await self.tick_once(wait=False)
            except Exception:
                logger.exception("AutomationScheduler tick failed")
            try:
                await asyncio.sleep(self._tick)
            except asyncio.CancelledError:
                break
