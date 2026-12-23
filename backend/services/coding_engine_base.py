"""
Abstract base adapter for pluggable coding agent engines (e.g. OpenCode).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, Optional


class CodingEngineAdapter(ABC):
    """Contract implemented by coding agent runtime clients."""

    engine_id: str = ""

    @abstractmethod
    async def health(self) -> Dict[str, Any]:
        """Check engine health and readiness."""

    @abstractmethod
    async def create_session(self, title: str) -> Dict[str, Any]:
        """Create a new coding session inside the isolated workspace."""

    @abstractmethod
    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        agent: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit a user or orchestrator prompt to ``session_id``."""

    @abstractmethod
    def stream_events(self) -> AsyncIterator[Dict[str, Any]]:
        """Yield normalized SSE/engine events via ``async for``."""

    @abstractmethod
    async def respond_permission(
        self,
        session_id: str,
        permission_id: str,
        *,
        decision: str,
    ) -> Dict[str, Any]:
        """Respond to a pending permission prompt (``allow`` or ``deny``)."""

    @abstractmethod
    async def get_diff(self, session_id: str) -> Dict[str, Any]:
        """Retrieve session-level diff information reported by the engine."""

    @abstractmethod
    async def abort_session(self, session_id: str) -> Dict[str, Any]:
        """Abort an in-flight coding session."""

    async def close(self) -> None:
        """Optional cleanup hook for underlying network/process resources."""
        return None
