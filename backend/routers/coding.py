"""
Multi-Model Governed Code Agent REST & SSE Router.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from database import get_db
from models.coding_models import (
    CodeApplyRequest,
    CodePermissionDecision,
    CodePlanUpdateRequest,
    CodePromoteAutomationRequest,
    CodeTaskCreate,
)
from services.code_orchestrator_service import (
    CODING_TEAM_PRESETS,
    CodeOrchestratorService,
)

logger = logging.getLogger(__name__)


def _is_code_agent_allowed() -> bool:
    from services.enterprise_policy import is_code_agent_allowed

    return bool(is_code_agent_allowed())

router = APIRouter(prefix="/api/v1/code", tags=["coding"])

_TERMINAL_STATES = {"applied", "discarded", "failed", "aborted", "completed", "blocked_policy"}


class RuntimeInstallRequest(BaseModel):
    tag: Optional[str] = None
    expected_sha256: Optional[str] = None


def _raise_http_for_error(exc: Exception) -> None:
    if isinstance(exc, PermissionError):
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if isinstance(exc, LookupError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        low = msg.lower()
        status = (
            409
            if any(
                tok in low
                for tok in ("conflict", "worktree", "state", "awaiting", "already running")
            )
            else 500
        )
        raise HTTPException(status_code=status, detail=msg) from exc
    raise exc


@router.get("/runtime/status")
async def get_runtime_status():
    from services.opencode_runtime_manager import opencode_runtime_manager

    status = await asyncio.to_thread(opencode_runtime_manager.get_runtime_status)
    return {**status, "policy_allowed": _is_code_agent_allowed()}


@router.post("/runtime/install")
async def install_runtime(payload: Optional[RuntimeInstallRequest] = None):
    if not _is_code_agent_allowed():
        raise HTTPException(
            status_code=403, detail="Code Agent is disabled by enterprise policy."
        )
    from services.opencode_runtime_manager import opencode_runtime_manager

    tag = payload.tag if payload else None
    expected_sha256 = payload.expected_sha256 if payload else None

    async def event_stream():
        try:
            async for progress in opencode_runtime_manager.install_runtime(
                tag=tag, expected_sha256=expected_sha256
            ):
                yield f"data: {json.dumps(progress)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'status': 'error', 'error': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/models")
async def list_coding_models(db=Depends(get_db)):
    svc = CodeOrchestratorService(db)
    models = await svc.list_coding_models()
    return {"models": models}


@router.get("/presets")
async def list_coding_presets():
    return {"presets": CODING_TEAM_PRESETS}


@router.get("/tasks")
async def list_code_tasks(
    limit: int = Query(default=100, ge=1, le=500),
    db=Depends(get_db),
):
    svc = CodeOrchestratorService(db)
    tasks = await svc.list_tasks(limit=limit)
    return {"tasks": tasks, "policy_allowed": _is_code_agent_allowed()}


@router.post("/tasks", status_code=201)
async def create_code_task(payload: CodeTaskCreate, db=Depends(get_db)):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.create_task(payload, auto_start=True)
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)


@router.get("/tasks/{task_id}")
async def get_code_task(task_id: str, db=Depends(get_db)):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.get_task(task_id)
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)


@router.get("/tasks/{task_id}/stream")
async def stream_code_task(task_id: str, db=Depends(get_db)):
    svc = CodeOrchestratorService(db)
    queue = svc.subscribe(task_id)
    try:
        initial = await svc.get_task(task_id)
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        svc.unsubscribe(task_id, queue)
        _raise_http_for_error(exc)
    except Exception:
        svc.unsubscribe(task_id, queue)
        raise

    async def event_stream():
        try:
            yield (
                "data: "
                + json.dumps(
                    {
                        "type": "snapshot",
                        "task_id": task_id,
                        "status": initial.get("status"),
                        "subtasks": initial.get("subtasks") or [],
                        "pending_permissions": initial.get("pending_permissions") or [],
                        "events": initial.get("events") or [],
                        "diff_summary": initial.get("diff_summary"),
                    }
                )
                + "\n\n"
            )
            if initial.get("status") in _TERMINAL_STATES:
                return

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("status") in _TERMINAL_STATES and event.get("type") in (
                        "task_completed",
                        "task_failed",
                        "task_aborted",
                        "task_applied",
                        "task_discarded",
                    ):
                        return
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        except asyncio.CancelledError:
            return
        finally:
            svc.unsubscribe(task_id, queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/tasks/{task_id}/plan/approve")
async def approve_code_plan(
    task_id: str,
    payload: CodePlanUpdateRequest,
    db=Depends(get_db),
):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.approve_and_execute_plan(
            task_id,
            payload.subtasks,
            execute_now=payload.execute_now,
        )
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)


@router.post("/tasks/{task_id}/permissions/{permission_id}")
async def resolve_code_permission(
    task_id: str,
    permission_id: str,
    payload: CodePermissionDecision,
    db=Depends(get_db),
):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.resolve_permission(
            task_id,
            permission_id,
            payload.decision,
            remember_for_session=payload.remember_for_session,
        )
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)


@router.get("/tasks/{task_id}/diff")
async def get_code_task_diff(task_id: str, db=Depends(get_db)):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.get_task_diff(task_id)
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)


@router.post("/tasks/{task_id}/apply")
async def apply_code_task(
    task_id: str,
    payload: Optional[CodeApplyRequest] = None,
    db=Depends(get_db),
):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.apply_task(
            task_id,
            target_branch=payload.target_branch if payload else None,
            commit_message=payload.commit_message if payload else None,
        )
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)


@router.post("/tasks/{task_id}/discard")
async def discard_code_task(task_id: str, db=Depends(get_db)):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.discard_task(task_id)
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)


@router.post("/tasks/{task_id}/abort")
async def abort_code_task(task_id: str, db=Depends(get_db)):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.abort_task(task_id)
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)


@router.post("/tasks/{task_id}/promote-automation", status_code=201)
async def promote_code_task_to_automation(
    task_id: str,
    payload: CodePromoteAutomationRequest,
    db=Depends(get_db),
):
    svc = CodeOrchestratorService(db)
    try:
        return await svc.promote_to_automation(task_id, payload)
    except (PermissionError, LookupError, ValueError, RuntimeError) as exc:
        _raise_http_for_error(exc)
