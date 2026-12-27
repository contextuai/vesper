"""
Pydantic models for Governed Background Automations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

TriggerType = Literal["manual", "interval", "cron", "folder_watch"]
ExecutionPolicy = Literal["read_only", "ask_approval", "trusted"]
TargetType = Literal["prompt", "code_task"]
RunStatus = Literal[
    "running",
    "completed",
    "awaiting_approval",
    "approved",
    "rejected",
    "failed",
    "blocked_policy",
    "deferred",
]


def _validate_cron(expr: Optional[str]) -> None:
    if not expr or not expr.strip():
        raise ValueError("cron_expression is required when trigger_type='cron'")
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError("cron_expression must be a 5-field crontab expression")
    from apscheduler.triggers.cron import CronTrigger

    CronTrigger.from_crontab(expr.strip())


class AutomationCreate(BaseModel):
    model_config = {"protected_namespaces": ()}
    name: str = Field(..., min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=500)
    prompt: str = Field(..., min_length=1, max_length=12000)
    model_id: str = Field(default="__DEFAULT__", min_length=1, max_length=200)
    knowledge_base_id: Optional[str] = None
    trigger_type: TriggerType = "manual"
    interval_minutes: Optional[int] = Field(default=None, ge=5, le=10080)
    cron_expression: Optional[str] = None
    watch_folder_path: Optional[str] = None
    execution_policy: ExecutionPolicy = "read_only"
    output_save_path: Optional[str] = None
    target_type: TargetType = "prompt"
    code_task_config: Optional[Dict[str, Any]] = None
    max_tokens: int = Field(default=2048, ge=128, le=16384)
    timeout_seconds: int = Field(default=120, ge=10, le=600)
    enabled: bool = True
    misfire_catchup: bool = True

    @model_validator(mode="after")
    def validate_trigger(self) -> "AutomationCreate":
        if self.trigger_type == "interval":
            if self.interval_minutes is None:
                raise ValueError("interval_minutes is required when trigger_type='interval'")
        elif self.trigger_type == "cron":
            _validate_cron(self.cron_expression)
            self.cron_expression = self.cron_expression.strip() if self.cron_expression else None
        elif self.trigger_type == "folder_watch":
            if not self.watch_folder_path or not self.watch_folder_path.strip():
                raise ValueError("watch_folder_path is required when trigger_type='folder_watch'")
            self.watch_folder_path = self.watch_folder_path.strip()
        if self.output_save_path is not None:
            cleaned = self.output_save_path.strip()
            if "\x00" in cleaned:
                raise ValueError("output_save_path must not contain null bytes")
            self.output_save_path = cleaned or None
        return self


class AutomationUpdate(BaseModel):
    model_config = {"protected_namespaces": ()}
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=500)
    prompt: Optional[str] = Field(default=None, min_length=1, max_length=12000)
    model_id: Optional[str] = Field(default=None, min_length=1, max_length=200)
    knowledge_base_id: Optional[str] = None
    trigger_type: Optional[TriggerType] = None
    interval_minutes: Optional[int] = Field(default=None, ge=5, le=10080)
    cron_expression: Optional[str] = None
    watch_folder_path: Optional[str] = None
    execution_policy: Optional[ExecutionPolicy] = None
    output_save_path: Optional[str] = None
    target_type: Optional[TargetType] = None
    code_task_config: Optional[Dict[str, Any]] = None
    max_tokens: Optional[int] = Field(default=None, ge=128, le=16384)
    timeout_seconds: Optional[int] = Field(default=None, ge=10, le=600)
    enabled: Optional[bool] = None
    misfire_catchup: Optional[bool] = None


class AutomationRunRequest(BaseModel):
    dry_run: bool = False


class AutomationRunReviewRequest(BaseModel):
    note: Optional[str] = Field(default=None, max_length=1000)


class AutomationResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    id: str
    name: str
    description: Optional[str] = None
    prompt: str
    model_id: str = "__DEFAULT__"
    knowledge_base_id: Optional[str] = None
    trigger_type: TriggerType = "manual"
    interval_minutes: Optional[int] = None
    cron_expression: Optional[str] = None
    watch_folder_path: Optional[str] = None
    execution_policy: ExecutionPolicy = "read_only"
    output_save_path: Optional[str] = None
    target_type: TargetType = "prompt"
    code_task_config: Optional[Dict[str, Any]] = None
    max_tokens: int = 2048
    timeout_seconds: int = 120
    enabled: bool = True
    misfire_catchup: bool = True
    last_run_at: Optional[str] = None
    last_run_status: Optional[str] = None
    next_run_at: Optional[str] = None
    run_count: int = 0
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class AutomationRunResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    id: str
    automation_id: str
    automation_name: str
    status: RunStatus
    trigger_source: str = "manual"
    dry_run: bool = False
    model_id: str = ""
    output_text: str = ""
    error_message: Optional[str] = None
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    folder_changes: List[str] = Field(default_factory=list)
    proposed_artifact_path: Optional[str] = None
    artifact_written: bool = False
    code_task_id: Optional[str] = None
    diff_summary: Optional[Dict[str, Any]] = None
    dlp_redactions: int = 0
    dlp_categories: List[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: int = 0
    review_note: Optional[str] = None
    reviewed_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None


class AutomationTemplateResponse(BaseModel):
    id: str
    name: str
    description: str
    prompt: str
    trigger_type: TriggerType
    interval_minutes: Optional[int] = None
    cron_expression: Optional[str] = None
    execution_policy: ExecutionPolicy = "read_only"
    max_tokens: int = 2048
    timeout_seconds: int = 120
