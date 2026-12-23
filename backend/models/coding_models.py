"""
Pydantic models for Vesper's Multi-Model Governed Code Agent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

OrchestrationMode = Literal["delegated", "decomposed"]
SubAgentRole = Literal["coder", "tester", "reviewer", "researcher"]
CodeTaskStatus = Literal[
    "draft",
    "planning",
    "awaiting_plan_approval",
    "running",
    "awaiting_permission",
    "ready_to_apply",
    "completed",
    "applied",
    "discarded",
    "failed",
    "aborted",
    "blocked_policy",
]


class SubAgentRoleConfig(BaseModel):
    """Configuration for a single specialized coding sub-agent role."""

    model_config = {"protected_namespaces": ()}

    id: str
    name: str
    role: SubAgentRole = "coder"
    model_id: str = "__DEFAULT__"
    description: str = ""
    system_prompt: str = ""
    allow_edit: bool = True
    allow_shell: bool = True


class CodingTeamConfig(BaseModel):
    """Orchestrator + sub-agent team definition for a coding task."""

    model_config = {"protected_namespaces": ()}

    orchestrator_model_id: str = "__DEFAULT__"
    orchestration_mode: OrchestrationMode = "delegated"
    sub_agents: List[SubAgentRoleConfig] = Field(default_factory=list)
    auto_approve_plan: bool = False
    run_reviewer_pass: bool = False


class CodeSubtaskSpec(BaseModel):
    """Single planned subtask in decomposed (Mode B) execution."""

    model_config = {"protected_namespaces": ()}

    id: str
    title: str
    description: str
    assigned_agent_id: Optional[str] = None
    assigned_model_id: str = "__DEFAULT__"
    status: str = "pending"
    worktree_path: Optional[str] = None
    branch_name: Optional[str] = None
    output_summary: str = ""
    diff_summary: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None


class CodeTaskCreate(BaseModel):
    """Request payload to create (and optionally start) a governed code task."""

    model_config = {"protected_namespaces": ()}

    title: str = Field(..., min_length=1, max_length=160)
    prompt: str = Field(..., min_length=1, max_length=20000)
    workspace_root: str = Field(..., min_length=1)
    team: CodingTeamConfig = Field(default_factory=CodingTeamConfig)
    base_branch: Optional[str] = None
    timeout_seconds: int = Field(default=600, ge=30, le=3600)


class CodePlanUpdateRequest(BaseModel):
    """Request payload to edit/approve a Mode B decomposed task plan."""

    subtasks: List[CodeSubtaskSpec]
    execute_now: bool = True


class CodePermissionDecision(BaseModel):
    """Human-in-the-loop permission decision for an active coding session."""

    decision: Literal["allow", "deny"]
    remember_for_session: bool = False


class CodeApplyRequest(BaseModel):
    """Request payload to merge a ready worktree branch into the repo."""

    target_branch: Optional[str] = None
    commit_message: Optional[str] = None


class CodePromoteAutomationRequest(BaseModel):
    """Request payload to promote a coding task into a governed automation."""

    name: str = Field(..., min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=500)
    trigger_type: Literal["manual", "interval", "cron", "folder_watch"] = "manual"
    interval_minutes: Optional[int] = Field(default=None, ge=5, le=10080)
    cron_expression: Optional[str] = None
    watch_folder_path: Optional[str] = None
    execution_policy: Literal["read_only", "ask_approval", "trusted"] = "ask_approval"
