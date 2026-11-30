"""
Tool Approvals Router

Exposes ``POST /api/v1/tool-approvals/{approval_id}`` so the chat UI's
inline approval component can approve or deny pending local tool executions.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from services.local_tool_loop import tool_approval_manager

router = APIRouter(prefix="/api/v1/tool-approvals", tags=["tool-approvals"])


class ToolApprovalDecision(BaseModel):
    approved: bool


@router.post("/{approval_id}")
async def resolve_tool_approval(approval_id: str, decision: ToolApprovalDecision):
    """Approve or deny a pending local tool execution request."""
    resolved = tool_approval_manager.resolve(approval_id, decision.approved)
    if not resolved:
        raise HTTPException(
            status_code=404,
            detail=f"Pending tool approval '{approval_id}' not found or already resolved",
        )
    return {
        "status": "resolved",
        "approval_id": approval_id,
        "approved": decision.approved,
    }


@router.get("/{approval_id}")
async def get_tool_approval_status(approval_id: str):
    """Return metadata for a pending tool approval if still active."""
    pending = tool_approval_manager.get_pending(approval_id)
    if pending is None:
        raise HTTPException(
            status_code=404,
            detail=f"Pending tool approval '{approval_id}' not found",
        )
    return pending
