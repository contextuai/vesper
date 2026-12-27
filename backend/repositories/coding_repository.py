"""
Repository for Governed Multi-Model Code Agent tasks.
"""

from __future__ import annotations

import asyncio
import weakref
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .base_repository import BaseRepository

_TASK_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)


def _get_task_lock(task_id: str) -> asyncio.Lock:
    """Return a per-event-loop, per-task ``asyncio.Lock`` for read-modify-write safety."""
    loop = asyncio.get_running_loop()
    per_loop = _TASK_LOCKS.get(loop)
    if per_loop is None:
        per_loop = {}
        _TASK_LOCKS[loop] = per_loop
    key = str(task_id)
    lock = per_loop.get(key)
    if lock is None:
        lock = asyncio.Lock()
        per_loop[key] = lock
    return lock


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure every returned document exposes a string ``id`` without ``_id``."""
    out = dict(doc)
    raw_id = out.get("_id") or out.get("id")
    if raw_id is not None:
        out["id"] = str(raw_id)
    out.pop("_id", None)
    return out


class CodingTaskRepository(BaseRepository):
    """Stores coding task state, events, and permissions in ``code_tasks``."""

    COLLECTION_NAME = "code_tasks"

    def __init__(self, db: Any):
        super().__init__(db, self.COLLECTION_NAME)

    async def list_tasks(self, limit: int = 100) -> List[Dict[str, Any]]:
        docs = await self.get_all(filter={}, limit=limit, sort=[("created_at", -1)])
        return [_normalize_doc(d) for d in docs]

    async def get_by_id(self, id: str) -> Optional[Dict[str, Any]]:
        doc = await super().get_by_id(id)
        return _normalize_doc(doc) if doc else None

    async def create_task(self, data: Dict[str, Any]) -> Dict[str, Any]:
        payload = {
            **data,
            "events": list(data.get("events") or []),
            "pending_permissions": list(data.get("pending_permissions") or []),
            "permission_history": list(data.get("permission_history") or []),
            "subtasks": list(data.get("subtasks") or []),
        }
        doc = await self.create(payload)
        task_id = str(doc.get("_id") or doc.get("id"))
        normalized = _normalize_doc(doc)
        normalized["id"] = task_id
        return normalized

    async def update_task(
        self, task_id: str, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        if not updates:
            return await self.get_by_id(task_id)
        doc = await self.update(task_id, updates)
        return _normalize_doc(doc) if doc else None

    async def delete_task(self, task_id: str) -> bool:
        return await self.delete(task_id)

    async def append_event(
        self,
        task_id: str,
        event: Dict[str, Any],
        max_events: int = 300,
    ) -> Optional[Dict[str, Any]]:
        async with _get_task_lock(task_id):
            existing = await self.get_by_id(task_id)
            if not existing:
                return None
            events = list(existing.get("events") or [])
            entry = dict(event)
            entry.setdefault("timestamp", _utc_now_iso())
            events.append(entry)
            if max_events > 0 and len(events) > max_events:
                events = events[-max_events:]
            return await self.update_task(task_id, {"events": events})

    async def upsert_permission(
        self, task_id: str, perm: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        async with _get_task_lock(task_id):
            existing = await self.get_by_id(task_id)
            if not existing:
                return None
            perm_id = str(perm.get("id") or perm.get("permission_id") or "")
            entry = dict(perm)
            if perm_id:
                entry["id"] = perm_id
                entry.setdefault("permission_id", perm_id)
            entry.setdefault("status", "pending")
            entry.setdefault("requested_at", _utc_now_iso())

            pending = list(existing.get("pending_permissions") or [])
            replaced = False
            if perm_id:
                for idx, item in enumerate(pending):
                    item_id = str(item.get("id") or item.get("permission_id") or "")
                    if item_id == perm_id:
                        pending[idx] = {**item, **entry}
                        replaced = True
                        break
            if not replaced:
                pending.append(entry)
            return await self.update_task(task_id, {"pending_permissions": pending})

    async def resolve_permission(
        self,
        task_id: str,
        permission_id: str,
        decision: str,
    ) -> Optional[Dict[str, Any]]:
        async with _get_task_lock(task_id):
            existing = await self.get_by_id(task_id)
            if not existing:
                return None

            now = _utc_now_iso()
            pending = list(existing.get("pending_permissions") or [])
            history = list(existing.get("permission_history") or [])

            remaining: List[Dict[str, Any]] = []
            resolved_entry: Optional[Dict[str, Any]] = None

            for item in pending:
                item_id = str(item.get("id") or item.get("permission_id") or "")
                if item_id == permission_id and resolved_entry is None:
                    resolved_entry = {
                        **item,
                        "status": "resolved",
                        "decision": decision,
                        "resolved_at": now,
                    }
                else:
                    remaining.append(item)

            if resolved_entry is None:
                resolved_entry = {
                    "id": permission_id,
                    "permission_id": permission_id,
                    "status": "resolved",
                    "decision": decision,
                    "resolved_at": now,
                }
            history.append(resolved_entry)

            return await self.update_task(
                task_id,
                {
                    "pending_permissions": remaining,
                    "permission_history": history,
                },
            )
