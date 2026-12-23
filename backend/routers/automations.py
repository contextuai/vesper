"""
Governed Background Automations REST Router.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from database import get_db
from models.automation_models import (
    AutomationCreate,
    AutomationRunRequest,
    AutomationRunReviewRequest,
    AutomationUpdate,
)
from services.automation_service import AUTOMATION_TEMPLATES, AutomationService
from services.enterprise_policy import is_automations_allowed

router = APIRouter(prefix="/api/v1/automations", tags=["automations"])


@router.get("")
async def list_automations(db=Depends(get_db)):
    svc = AutomationService(db)
    items = await svc.list_automations()
    pending_approvals = await svc.run_repo.count_by_status("awaiting_approval")
    return {
        "automations": items,
        "pending_approvals": pending_approvals,
        "policy_allowed": is_automations_allowed(),
    }


@router.get("/templates")
async def list_automation_templates():
    return {"templates": AUTOMATION_TEMPLATES}


@router.get("/scheduler-status")
async def get_scheduler_status(request: Request, db=Depends(get_db)):
    sched = getattr(request.app.state, "automation_scheduler", None)
    status = (
        sched.get_status()
        if sched is not None
        else {
            "running": False,
            "policy_allowed": is_automations_allowed(),
            "tick_seconds": 30,
            "in_flight_count": 0,
            "last_tick_at": None,
        }
    )
    svc = AutomationService(db)
    status["pending_approvals"] = await svc.run_repo.count_by_status(
        "awaiting_approval"
    )
    return status


@router.get("/runs")
async def list_automation_runs(
    automation_id: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db=Depends(get_db),
):
    svc = AutomationService(db)
    runs = await svc.list_runs(
        automation_id=automation_id, status=status, limit=limit
    )
    return {"runs": runs}


@router.post("", status_code=201)
async def create_automation(payload: AutomationCreate, db=Depends(get_db)):
    svc = AutomationService(db)
    try:
        return await svc.create_automation(payload.model_dump())
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/{automation_id}")
async def update_automation(
    automation_id: str,
    payload: AutomationUpdate,
    db=Depends(get_db),
):
    svc = AutomationService(db)
    updates = payload.model_dump(exclude_unset=True)
    try:
        updated = await svc.update_automation(automation_id, updates)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Automation not found")
    return updated


@router.delete("/{automation_id}")
async def delete_automation(automation_id: str, db=Depends(get_db)):
    svc = AutomationService(db)
    try:
        deleted = await svc.delete_automation(automation_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Automation not found")
    return {"status": "deleted", "id": automation_id}


@router.post("/{automation_id}/run")
async def run_automation(
    automation_id: str,
    payload: Optional[AutomationRunRequest] = None,
    db=Depends(get_db),
):
    svc = AutomationService(db)
    dry_run = bool(payload.dry_run) if payload else False
    try:
        return await svc.run_automation(
            automation_id,
            dry_run=dry_run,
            trigger_source="dry_run" if dry_run else "manual",
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/runs/{run_id}/approve")
async def approve_automation_run(
    run_id: str,
    payload: Optional[AutomationRunReviewRequest] = None,
    db=Depends(get_db),
):
    svc = AutomationService(db)
    note = payload.note if payload else None
    try:
        return await svc.approve_run(run_id, note=note)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/runs/{run_id}/reject")
async def reject_automation_run(
    run_id: str,
    payload: Optional[AutomationRunReviewRequest] = None,
    db=Depends(get_db),
):
    svc = AutomationService(db)
    note = payload.note if payload else None
    try:
        return await svc.reject_run(run_id, note=note)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
