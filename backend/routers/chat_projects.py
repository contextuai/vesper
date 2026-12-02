"""
Chat Projects & Tags Router.

Exposes CRUD endpoints for chat projects (workspaces) and tag aggregation
across active user chat sessions.
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from database import get_database
from repositories import ProjectRepository, SessionRepository

router = APIRouter(prefix="/api/v1/chat-projects", tags=["chat-projects"])


async def get_project_repository() -> ProjectRepository:
    db = await get_database()
    return ProjectRepository(db)


async def get_session_repository() -> SessionRepository:
    db = await get_database()
    return SessionRepository(db)


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=300)
    color: str = Field(default="#6366f1", pattern=r"^#[0-9A-Fa-f]{6}$")
    user_id: str = Field(default="local-user", min_length=1)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Project name cannot be empty")
        return clean


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=300)
    color: Optional[str] = Field(None, pattern=r"^#[0-9A-Fa-f]{6}$")

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            raise ValueError("Project name cannot be empty")
        return clean


@router.get("")
@router.get("/")
async def list_projects(
    user_id: str = Query(default="local-user"),
    project_repo: ProjectRepository = Depends(get_project_repository),
    session_repo: SessionRepository = Depends(get_session_repository),
) -> Dict[str, Any]:
    """List user's chat projects with active session counts."""
    projects = await project_repo.get_by_user(user_id=user_id)
    active_sessions = await session_repo.get_all(
        filter={"user_id": user_id, "status": "active"},
        limit=1000,
    )
    counts: Dict[str, int] = {}
    for s in active_sessions:
        pid = s.get("project_id")
        if pid:
            counts[str(pid)] = counts.get(str(pid), 0) + 1

    enriched = []
    for p in projects:
        pid = str(p.get("id") or p.get("_id") or "")
        enriched.append({
            **p,
            "id": pid,
            "session_count": counts.get(pid, 0),
        })

    return {
        "success": True,
        "projects": enriched,
        "total_count": len(enriched),
    }


@router.post("")
@router.post("/")
async def create_project(
    body: ProjectCreate,
    project_repo: ProjectRepository = Depends(get_project_repository),
) -> Dict[str, Any]:
    """Create a new chat project."""
    created = await project_repo.create_project(
        user_id=body.user_id,
        name=body.name,
        description=body.description,
        color=body.color,
    )
    created["session_count"] = 0
    return {"success": True, "project": created}


@router.get("/tags")
async def list_project_tags(
    user_id: str = Query(default="local-user"),
    session_repo: SessionRepository = Depends(get_session_repository),
) -> Dict[str, Any]:
    """Aggregate all unique tags across the user's active chat sessions."""
    sessions = await session_repo.get_all(
        filter={"user_id": user_id, "status": "active"},
        limit=1000,
    )
    tag_counts: Dict[str, int] = {}
    tag_display: Dict[str, str] = {}
    for s in sessions:
        raw_tags = s.get("tags") or []
        if not isinstance(raw_tags, list):
            continue
        seen_in_session = set()
        for t in raw_tags:
            clean = str(t or "").strip()
            if not clean:
                continue
            key = clean.lower()
            if key in seen_in_session:
                continue
            seen_in_session.add(key)
            tag_display.setdefault(key, clean)
            tag_counts[key] = tag_counts.get(key, 0) + 1

    tags_list = sorted(
        [{"tag": tag_display[k], "count": c} for k, c in tag_counts.items()],
        key=lambda item: (-item["count"], item["tag"].lower()),
    )
    return {"success": True, "tags": tags_list}


@router.put("/{project_id}")
async def update_project(
    project_id: str,
    body: ProjectUpdate,
    project_repo: ProjectRepository = Depends(get_project_repository),
    session_repo: SessionRepository = Depends(get_session_repository),
) -> Dict[str, Any]:
    """Update a chat project."""
    updates = body.model_dump(exclude_unset=True)
    try:
        updated = await project_repo.update_project(project_id, updates)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Project not found")
    user_id = updated.get("user_id") or "local-user"
    proj_sessions = await session_repo.get_all(
        filter={"user_id": user_id, "project_id": project_id, "status": "active"},
        limit=1000,
    )
    updated["session_count"] = len(proj_sessions)
    return {"success": True, "project": updated}


@router.delete("/{project_id}")
async def delete_project(
    project_id: str,
    project_repo: ProjectRepository = Depends(get_project_repository),
    session_repo: SessionRepository = Depends(get_session_repository),
) -> Dict[str, Any]:
    """Delete a chat project and unassign its sessions (preserving chats)."""
    try:
        existing = await project_repo.get_by_id(project_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Project not found")
        deleted = await project_repo.delete_project(project_id)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Project not found")

    # Unassign all sessions belonging to this project owner
    unassign_filter: Dict[str, Any] = {"project_id": project_id}
    if existing.get("user_id"):
        unassign_filter["user_id"] = existing["user_id"]
    sessions = await session_repo.get_all(
        filter=unassign_filter,
        limit=5000,
    )
    for s in sessions:
        sid = s.get("id") or s.get("_id")
        if sid:
            await session_repo.update(str(sid), {"project_id": None})

    return {"success": True, "id": project_id}
