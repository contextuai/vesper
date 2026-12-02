"""
Project Repository for Chat Projects (Workspaces).

Manages the 'chat_projects' collection in SQLite/MongoDB so users can
organize and group chat sessions into named, color-coded projects.
"""

from typing import List, Optional, Dict, Any
from typing import Any as AsyncIOMotorDatabase

from .base_repository import BaseRepository


class ProjectRepository(BaseRepository):
    """Repository for chat projects / workspaces."""

    COLLECTION_NAME = "chat_projects"

    def __init__(self, db: AsyncIOMotorDatabase):
        super().__init__(db, self.COLLECTION_NAME)

    async def get_by_user(
        self,
        user_id: str,
        skip: int = 0,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """List all projects belonging to ``user_id`` sorted by name."""
        return await self.get_all(
            filter={"user_id": user_id},
            skip=skip,
            limit=limit,
            sort=[("name", 1)],
        )

    async def create_project(
        self,
        user_id: str,
        name: str,
        description: Optional[str] = None,
        color: str = "#6366f1",
    ) -> Dict[str, Any]:
        """Create a new chat project."""
        doc: Dict[str, Any] = {
            "user_id": user_id,
            "name": name.strip(),
            "color": color or "#6366f1",
        }
        if description:
            doc["description"] = description.strip()
        return await self.create(doc)

    async def update_project(
        self,
        project_id: str,
        updates: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Update project fields (name, description, color)."""
        clean: Dict[str, Any] = {}
        if "name" in updates and updates["name"] is not None:
            clean["name"] = str(updates["name"]).strip()
        if "description" in updates:
            clean["description"] = updates["description"]
        if "color" in updates and updates["color"]:
            clean["color"] = str(updates["color"]).strip()
        if not clean:
            return await self.get_by_id(project_id)
        return await self.update(project_id, clean)

    async def delete_project(self, project_id: str) -> bool:
        """Delete a project by ID."""
        return await self.delete(project_id)
