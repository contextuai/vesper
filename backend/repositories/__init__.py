"""
Repositories Package

This package contains repository classes for document storage operations.
All repositories inherit from BaseRepository for common CRUD functionality.
"""

from .base_repository import BaseRepository
from .model_repository import ModelRepository
from .persona_repository import PersonaRepository
from .persona_type_repository import PersonaTypeRepository
from .persona_access_repository import PersonaAccessRepository
from .project_repository import ProjectRepository
from .session_repository import SessionRepository
from .message_repository import MessageRepository
from .user_repository import UserRepository
from .user_profile_repository import UserProfileRepository
from .user_settings_repository import UserSettingsRepository
from .analytics_repository import AnalyticsRepository

__all__ = [
    "BaseRepository",
    "ModelRepository",
    "PersonaRepository",
    "PersonaTypeRepository",
    "PersonaAccessRepository",
    "ProjectRepository",
    "SessionRepository",
    "MessageRepository",
    "UserRepository",
    "UserProfileRepository",
    "UserSettingsRepository",
    "AnalyticsRepository",
]
