"""
Repositories for Governed Background Automations & Run Inbox.
"""

from __future__ import annotations

import asyncio
import weakref
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .base_repository import BaseRepository

_METADATA_LOCKS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, Dict[str, asyncio.Lock]
] = weakref.WeakKeyDictionary()
_FALLBACK_METADATA_LOCKS: Dict[str, asyncio.Lock] = {}


def _get_metadata_lock(automation_id: str) -> asyncio.Lock:
    """Return a per-loop, per-automation lock guarding metadata read-modify-writes."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        lock = _FALLBACK_METADATA_LOCKS.get(automation_id)
        if lock is None:
            lock = asyncio.Lock()
            _FALLBACK_METADATA_LOCKS[automation_id] = lock
        return lock
    locks = _METADATA_LOCKS.get(loop)
    if locks is None:
        locks = {}
        _METADATA_LOCKS[loop] = locks
    lock = locks.get(automation_id)
    if lock is None:
        lock = asyncio.Lock()
        locks[automation_id] = lock
    return lock


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AutomationRepository(BaseRepository):
    """Stores automation definitions in ``automations`` collection."""

    COLLECTION_NAME = "automations"

    def __init__(self, db: Any):
        super().__init__(db, self.COLLECTION_NAME)

    async def list_all(self, limit: int = 200) -> List[Dict[str, Any]]:
        return await self.get_all(filter={}, limit=limit, sort=[("created_at", -1)])

    async def list_enabled(self, limit: int = 200) -> List[Dict[str, Any]]:
        return await self.get_all(filter={"enabled": True}, limit=limit)

    async def create_automation(self, data: Dict[str, Any]) -> Dict[str, Any]:
        doc = {
            **data,
            "run_count": int(data.get("run_count", 0)),
        }
        return await self.create(doc)

    async def update_automation(
        self, automation_id: str, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        if not updates:
            return await self.get_by_id(automation_id)
        return await self.update(automation_id, updates)

    async def delete_automation(self, automation_id: str) -> bool:
        return await self.delete(automation_id)

    async def update_folder_snapshot(
        self, automation_id: str, snapshot: Dict[str, int]
    ) -> Optional[Dict[str, Any]]:
        return await self.update(
            automation_id,
            {"folder_snapshot": snapshot, "snapshot_updated_at": _utc_now_iso()},
        )

    async def record_run_metadata(
        self,
        automation_id: str,
        status: str,
        last_run_at: str,
        next_run_at: Optional[str],
        increment_count: bool = True,
    ) -> Optional[Dict[str, Any]]:
        async with _get_metadata_lock(automation_id):
            existing = await self.get_by_id(automation_id)
            if not existing:
                return None
            new_count = int(existing.get("run_count", 0)) + (1 if increment_count else 0)
            return await self.update(
                automation_id,
                {
                    "last_run_at": last_run_at,
                    "last_run_status": status,
                    "next_run_at": next_run_at,
                    "run_count": new_count,
                },
            )


class AutomationRunRepository(BaseRepository):
    """Stores automation execution records in ``automation_runs`` collection."""

    COLLECTION_NAME = "automation_runs"

    def __init__(self, db: Any):
        super().__init__(db, self.COLLECTION_NAME)

    async def create_run(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self.create(data)

    async def update_run(
        self, run_id: str, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        if not updates:
            return await self.get_by_id(run_id)
        return await self.update(run_id, updates)

    async def list_runs(
        self,
        *,
        automation_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        filt: Dict[str, Any] = {}
        if automation_id:
            filt["automation_id"] = automation_id
        if status:
            filt["status"] = status
        return await self.get_all(filter=filt, limit=limit, sort=[("started_at", -1)])

    async def count_by_status(self, status: str) -> int:
        return await self.count(filter={"status": status})
