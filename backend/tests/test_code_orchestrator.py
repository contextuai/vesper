"""
Tests for OpenCode isolated config generation, git worktree sandbox operations,
Mode A (delegated) & Mode B (decomposed) orchestration, Automations `code_task`
handoff, and `routers.coding` smoke tests.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.coding_models import CodeTaskCreate
from repositories.audit_repository import AuditRepository
from routers import coding as coding_router
from services import code_orchestrator_service as cos
from services import git_worktree_service as gws
from services import net_guard
from services.automation_service import AutomationService
from services.coding_engine_base import CodingEngineAdapter
from services.opencode_client import build_isolated_opencode_config


@pytest.fixture(autouse=True)
def _isolate_code_env(tmp_path: Path, monkeypatch):
    for var in (
        "VESPER_WORKTREES_DIR",
        "VESPER_POLICY_FILE",
        "VESPER_ENTERPRISE_SETTINGS_PATH",
        "VESPER_AUDIT_DB_PATH",
        "VESPER_ALLOW_CODE_AGENT",
        "VESPER_CODE_AGENT_ALLOWED_ROOTS",
        "VESPER_CODE_AGENT_ALLOW_SHELL",
        "VESPER_REQUIRE_CODE_APPROVAL",
        "VESPER_OPENCODE_BINARY_PATH",
        "VESPER_ALLOW_AUTOMATIONS",
        "VESPER_AIRPLANE_LOCK_ENFORCED",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("VESPER_WORKTREES_DIR", str(tmp_path / "worktrees"))
    monkeypatch.setenv("VESPER_POLICY_FILE", str(tmp_path / "missing_policy.json"))
    monkeypatch.setenv(
        "VESPER_ENTERPRISE_SETTINGS_PATH",
        str(tmp_path / "user_enterprise_settings.json"),
    )
    monkeypatch.setenv("VESPER_AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    net_guard._AIRPLANE_LOCK = False
    cos._SUBSCRIBERS.clear()
    cos._ACTIVE_ADAPTERS.clear()
    cos._ACTIVE_TASKS.clear()
    cos._SESSION_REMEMBERED_PERMS.clear()

    yield

    net_guard._AIRPLANE_LOCK = False
    cos._SUBSCRIBERS.clear()
    cos._ACTIVE_ADAPTERS.clear()
    cos._ACTIVE_TASKS.clear()
    cos._SESSION_REMEMBERED_PERMS.clear()


def _init_temp_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial commit"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    return repo_dir


def _perm_action(agent_cfg: Dict[str, Any], permission: str) -> str:
    for rule in agent_cfg.get("permissions") or []:
        if rule.get("permission") == permission:
            return str(rule.get("action"))
    raise AssertionError(f"Permission {permission!r} not found in {agent_cfg}")


# ---------------------------------------------------------------------------
# build_isolated_opencode_config
# ---------------------------------------------------------------------------


def test_build_isolated_opencode_config_enforces_single_provider_and_permissions():
    team = {
        "orchestrator_model_id": "anthropic:claude-sonnet-4-20250514",
        "orchestration_mode": "delegated",
        "sub_agents": [
            {
                "id": "coder-1",
                "name": "Coder",
                "role": "coder",
                "model_id": "openai:gpt-4o",
                "allow_edit": True,
                "allow_shell": True,
            },
            {
                "id": "rev-1",
                "name": "Reviewer",
                "role": "reviewer",
                "model_id": "google:gemini-2.0-flash",
                "allow_edit": True,   # must be forced deny
                "allow_shell": True,  # must be forced deny
            },
            {
                "id": "res-1",
                "name": "Researcher",
                "role": "researcher",
                "model_id": "qwen2.5-7b",
                "allow_edit": True,   # must be forced deny
                "allow_shell": True,  # must be forced deny
            },
        ],
    }

    cfg = build_isolated_opencode_config(
        team,
        v1_base_url="http://127.0.0.1:18741/v1/",
        internal_token="vsp_int_secret",
        policy={"code_agent_allow_shell": False, "require_code_approval": True},
        airplane_lock=True,
    )

    assert list(cfg["provider"].keys()) == ["vesper"]
    vesper_provider = cfg["provider"]["vesper"]
    assert vesper_provider["options"]["baseURL"] == "http://127.0.0.1:18741/v1"
    assert vesper_provider["options"]["apiKey"] == "vsp_int_secret"

    agents = cfg["agents"]
    assert agents["orchestrator"]["mode"] == "primary"
    assert agents["orchestrator"]["model"] == "vesper/anthropic:claude-sonnet-4-20250514"
    assert agents["coder-1"]["mode"] == "subagent"
    assert agents["coder-1"]["model"] == "vesper/openai:gpt-4o"
    assert agents["rev-1"]["mode"] == "subagent"
    assert agents["rev-1"]["model"] == "vesper/google:gemini-2.0-flash"
    assert agents["res-1"]["mode"] == "subagent"
    assert agents["res-1"]["model"] == "vesper/qwen2.5-7b"

    # Airplane Lock forces webfetch=deny across all agents.
    assert cfg["permission"]["webfetch"] == "deny"
    for agent_cfg in agents.values():
        assert _perm_action(agent_cfg, "webfetch") == "deny"

    # Policy code_agent_allow_shell=False forces bash=deny everywhere.
    assert cfg["permission"]["bash"] == "deny"
    for agent_cfg in agents.values():
        assert _perm_action(agent_cfg, "bash") == "deny"

    # Read-only roles always force edit=deny and bash=deny even when requested.
    for ro_key in ("rev-1", "res-1"):
        assert _perm_action(agents[ro_key], "edit") == "deny"
        assert _perm_action(agents[ro_key], "bash") == "deny"

    # Unlocked airplane_lock & shell allowed relax permissions accordingly.
    cfg_open = build_isolated_opencode_config(
        team,
        v1_base_url="http://127.0.0.1:18741/v1",
        internal_token="vsp_int_secret",
        policy={"code_agent_allow_shell": True, "require_code_approval": True},
        airplane_lock=False,
    )
    assert _perm_action(cfg_open["agents"]["orchestrator"], "webfetch") == "ask"
    assert _perm_action(cfg_open["agents"]["coder-1"], "bash") == "ask"
    assert _perm_action(cfg_open["agents"]["rev-1"], "edit") == "deny"
    assert _perm_action(cfg_open["agents"]["rev-1"], "bash") == "deny"
    assert _perm_action(cfg_open["agents"]["res-1"], "edit") == "deny"
    assert _perm_action(cfg_open["agents"]["res-1"], "bash") == "deny"


# ---------------------------------------------------------------------------
# Real git_worktree_service tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_git_worktree_lifecycle_and_validation(tmp_path: Path):
    repo = _init_temp_git_repo(tmp_path / "repo")
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    outside_root = tmp_path / "other_root"
    outside_root.mkdir()

    # Validation checks
    resolved = await gws.validate_workspace_root(str(repo))
    assert resolved == repo.resolve()

    with pytest.raises(ValueError):
        await gws.validate_workspace_root(str(non_git))

    with pytest.raises(PermissionError):
        await gws.validate_workspace_root(str(repo), allowed_roots=[str(outside_root)])

    allowed = await gws.validate_workspace_root(str(repo), allowed_roots=[str(tmp_path)])
    assert allowed == repo.resolve()

    # Create worktree, edit tracked file + add untracked file (+ ignored config file)
    wt = await gws.create_worktree(repo, "task-apply-1")
    wt_path = Path(wt["worktree_path"])
    branch_name = wt["branch_name"]
    assert wt_path.is_dir()

    (wt_path / "README.md").write_text("hello\nworld\n", encoding="utf-8")
    (wt_path / "new_file.py").write_text("x = 1\n", encoding="utf-8")
    (wt_path / ".vesper-opencode.json").write_text("{}", encoding="utf-8")

    diff = await gws.get_worktree_diff(wt_path)
    assert diff["has_changes"] is True
    paths = {f["path"]: f["status"] for f in diff["files"]}
    assert paths == {"README.md": "modified", "new_file.py": "added"}
    assert ".vesper-opencode.json" not in diff["patch"]
    assert "+world" in diff["patch"]
    assert "+x = 1" in diff["patch"]

    # Apply merges cleanly & removes worktree
    apply_res = await gws.apply_worktree_to_repo(repo, wt_path, branch_name)
    assert apply_res["applied"] is True
    assert apply_res["commit_sha"]
    assert not wt_path.exists()
    assert (repo / "README.md").read_text(encoding="utf-8") == "hello\nworld\n"
    assert (repo / "new_file.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (repo / ".vesper-opencode.json").exists()

    # Discard removes worktree & deletes branch cleanly
    wt2 = await gws.create_worktree(repo, "task-discard-2")
    wt2_path = Path(wt2["worktree_path"])
    wt2_branch = wt2["branch_name"]
    (wt2_path / "temp.txt").write_text("discard me\n", encoding="utf-8")

    await gws.discard_worktree(repo, wt2_path, wt2_branch)
    assert not wt2_path.exists()
    assert not (repo / "temp.txt").exists()
    branches = subprocess.run(
        ["git", "branch", "--list", wt2_branch],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    assert branches.stdout.strip() == ""


# ---------------------------------------------------------------------------
# Mocked CodingEngineAdapter helpers
# ---------------------------------------------------------------------------


class _DelegatedPermissionAdapter(CodingEngineAdapter):
    engine_id = "mock-opencode"

    def __init__(self, worktree_path: Path):
        self.worktree_path = worktree_path
        self.perm_allowed = asyncio.Event()
        self.decisions: List[tuple[str, str, str]] = []
        self.sent_models: List[Optional[str]] = []

    async def health(self) -> Dict[str, Any]:
        return {"healthy": True}

    async def create_session(self, title: str) -> Dict[str, Any]:
        return {"id": "sess-1", "title": title}

    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        agent: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.sent_models.append(model)
        await asyncio.wait_for(self.perm_allowed.wait(), timeout=5.0)
        (self.worktree_path / "feature.py").write_text("VALUE = 42\n", encoding="utf-8")
        return {"summary": "Implemented feature.py"}

    async def stream_events(self) -> AsyncIterator[Dict[str, Any]]:
        yield {
            "type": "permission.asked",
            "id": "perm-1",
            "sessionID": "sess-1",
            "permission": "bash",
            "patterns": ["pytest"],
        }
        await self.perm_allowed.wait()

    async def respond_permission(
        self, session_id: str, permission_id: str, *, decision: str
    ) -> Dict[str, Any]:
        self.decisions.append((session_id, permission_id, decision))
        if decision == "allow":
            self.perm_allowed.set()
        return {"ok": True}

    async def get_diff(self, session_id: str) -> Dict[str, Any]:
        return {}

    async def abort_session(self, session_id: str) -> Dict[str, Any]:
        return {"aborted": True}


class _SimpleWriterAdapter(CodingEngineAdapter):
    engine_id = "mock-opencode"

    def __init__(self, worktree_path: Path, filename: str, content: str, model_log: List[Dict[str, Any]]):
        self.worktree_path = worktree_path
        self.filename = filename
        self.content = content
        self.model_log = model_log

    async def health(self) -> Dict[str, Any]:
        return {"healthy": True}

    async def create_session(self, title: str) -> Dict[str, Any]:
        return {"id": f"sess-{self.filename}", "title": title}

    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        agent: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.model_log.append({"filename": self.filename, "model": model, "agent": agent})
        (self.worktree_path / self.filename).write_text(self.content, encoding="utf-8")
        return {"summary": f"Wrote {self.filename}"}

    async def stream_events(self) -> AsyncIterator[Dict[str, Any]]:
        if False:
            yield {}

    async def respond_permission(
        self, session_id: str, permission_id: str, *, decision: str
    ) -> Dict[str, Any]:
        return {"ok": True}

    async def get_diff(self, session_id: str) -> Dict[str, Any]:
        return {}

    async def abort_session(self, session_id: str) -> Dict[str, Any]:
        return {"aborted": True}


# ---------------------------------------------------------------------------
# Mode A: delegated end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mode_a_delegated_permission_audit_and_apply(db_proxy, tmp_path: Path):
    repo = _init_temp_git_repo(tmp_path / "repo_mode_a")
    adapters: List[_DelegatedPermissionAdapter] = []

    def _factory(task_id: str, wt_path: Path, cfg_path: Path, task_doc: Dict[str, Any]):
        adapter = _DelegatedPermissionAdapter(wt_path)
        adapters.append(adapter)
        return adapter

    svc = cos.CodeOrchestratorService(db_proxy, engine_factory=_factory)
    created = await svc.create_task(
        CodeTaskCreate(
            title="Add feature",
            prompt="Create feature.py",
            workspace_root=str(repo),
            team={
                "orchestrator_model_id": "anthropic:claude-sonnet-4-20250514",
                "orchestration_mode": "delegated",
            },
        ),
        auto_start=True,
    )
    task_id = created["id"]

    # Wait until the task pauses at awaiting_permission.
    for _ in range(100):
        cur = await svc.get_task(task_id)
        if cur["status"] == "awaiting_permission":
            break
        await asyncio.sleep(0.05)
    else:
        raise AssertionError("Task did not enter awaiting_permission state")

    assert len(cur["pending_permissions"]) == 1
    assert cur["pending_permissions"][0]["id"] == "perm-1"

    await svc.resolve_permission(task_id, "perm-1", "allow")
    bg_task = cos._ACTIVE_TASKS.get(task_id)
    if bg_task is not None:
        await asyncio.wait_for(bg_task, timeout=10.0)

    done = await svc.get_task(task_id)
    assert done["status"] == "ready_to_apply"
    assert done["diff_summary"]["has_changes"] is True
    assert done["diff_summary"]["file_count"] == 1
    assert adapters[0].decisions == [("sess-1", "perm-1", "allow")]

    # Verify audit events written to SQLite audit DB.
    audit_repo = AuditRepository(db_path=os.environ["VESPER_AUDIT_DB_PATH"])
    events, _ = await audit_repo.query(resource_id=task_id, page_size=50)
    actions = {ev["action"] for ev in events}
    assert "code.permission.approved" in actions
    assert "code.task.completed" in actions

    # Apply merges changes into the target repository.
    applied = await svc.apply_task(task_id)
    assert applied["apply_result"]["applied"] is True
    assert applied["task"]["status"] == "applied"
    assert (repo / "feature.py").read_text(encoding="utf-8") == "VALUE = 42\n"


# ---------------------------------------------------------------------------
# Mode B: decomposed end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mode_b_decomposed_plan_edit_review_and_discard(db_proxy, tmp_path: Path):
    repo = _init_temp_git_repo(tmp_path / "repo_mode_b")
    model_log: List[Dict[str, Any]] = []
    stream_calls: List[List[Dict[str, Any]]] = []
    child_wt_paths: List[Path] = []

    def _factory(task_id: str, wt_path: Path, cfg_path: Path, task_doc: Dict[str, Any]):
        child_wt_paths.append(wt_path)
        sub = task_doc.get("subtask") or {}
        if sub.get("id") == "sub-a":
            return _SimpleWriterAdapter(wt_path, "part_a.py", "A = 1\n", model_log)
        return _SimpleWriterAdapter(wt_path, "part_b.py", "B = 2\n", model_log)

    async def _fake_stream_chat(model_id, messages, **kwargs):
        stream_calls.append(messages)
        if len(stream_calls) == 1:
            yield {
                "type": "delta",
                "content": (
                    '[{"id": "sub-a", "title": "Part A", "description": "Add part_a.py", '
                    '"assigned_agent_id": "coder", "assigned_model_id": "openai:gpt-4o"},'
                    '{"id": "sub-b", "title": "Part B", "description": "Add part_b.py", '
                    '"assigned_agent_id": "coder", "assigned_model_id": "openai:gpt-4o"}]'
                ),
            }
        else:
            yield {"type": "delta", "content": "Review looks clean; no security issues."}
        yield {"type": "done", "finish_reason": "stop", "usage": {}}

    svc = cos.CodeOrchestratorService(db_proxy, engine_factory=_factory)
    created = await svc.create_task(
        CodeTaskCreate(
            title="Decomposed Build",
            prompt="Add part_a.py and part_b.py",
            workspace_root=str(repo),
            team={
                "orchestrator_model_id": "anthropic:claude-sonnet-4-20250514",
                "orchestration_mode": "decomposed",
                "auto_approve_plan": False,
                "run_reviewer_pass": True,
                "sub_agents": [
                    {
                        "id": "coder",
                        "name": "Coder",
                        "role": "coder",
                        "model_id": "openai:gpt-4o",
                    },
                    {
                        "id": "reviewer",
                        "name": "Reviewer",
                        "role": "reviewer",
                        "model_id": "google:gemini-2.0-flash",
                        "allow_edit": False,
                        "allow_shell": False,
                    },
                ],
            },
        ),
        auto_start=False,
    )
    task_id = created["id"]

    with patch("services.code_orchestrator_service.stream_chat", side_effect=_fake_stream_chat):
        planned = await svc.run_plan_phase(task_id)
        assert planned["status"] == "awaiting_plan_approval"
        assert len(planned["subtasks"]) == 2

        # User edits subtask 1 to use a different sub-model.
        edited_subtasks = [dict(s) for s in planned["subtasks"]]
        edited_subtasks[1]["assigned_model_id"] = "anthropic:claude-opus-4-20250514"

        await svc.approve_and_execute_plan(task_id, edited_subtasks, execute_now=True)
        bg = cos._ACTIVE_TASKS.get(task_id)
        if bg is not None:
            await asyncio.wait_for(bg, timeout=15.0)

    done = await svc.get_task(task_id)
    assert done["status"] == "ready_to_apply"
    assert done["review_summary"] == "Review looks clean; no security issues."
    assert done["diff_summary"]["file_count"] == 2
    assert {f["path"] for f in done["diff_summary"]["files"]} == {"part_a.py", "part_b.py"}

    # Confirm edited model assignment reached the adapter.
    models_by_file = {item["filename"]: item["model"] for item in model_log}
    assert models_by_file == {
        "part_a.py": "openai:gpt-4o",
        "part_b.py": "anthropic:claude-opus-4-20250514",
    }

    # Confirm reviewer prompt saw the combined diff.
    assert len(stream_calls) == 2
    reviewer_prompt = stream_calls[1][1]["content"]
    assert "part_a.py" in reviewer_prompt
    assert "part_b.py" in reviewer_prompt

    # Child worktrees are cleaned up after merge.
    for cwt in child_wt_paths:
        assert not cwt.exists()

    # Discard removes base worktree and leaves repo untouched.
    base_wt = Path(done["worktree_path"])
    assert base_wt.exists()
    discarded = await svc.discard_task(task_id)
    assert discarded["status"] == "discarded"
    assert not base_wt.exists()
    assert not (repo / "part_a.py").exists()
    assert not (repo / "part_b.py").exists()


# ---------------------------------------------------------------------------
# Automations code_task handoff
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_automation_code_task_dry_run_reject_and_approve(db_proxy, tmp_path: Path):
    repo = _init_temp_git_repo(tmp_path / "repo_auto")
    real_orchestrator_cls = cos.CodeOrchestratorService

    def _make_orchestrator(db):
        def _factory(task_id: str, wt_path: Path, cfg_path: Path, task_doc: Dict[str, Any]):
            return _SimpleWriterAdapter(wt_path, "auto_patch.py", "AUTO = True\n", [])

        return real_orchestrator_cls(db, engine_factory=_factory)

    auto_svc = AutomationService(db_proxy)
    automation = await auto_svc.create_automation({
        "name": "Nightly Refactor",
        "prompt": "Create auto_patch.py",
        "model_id": "anthropic:claude-sonnet-4-20250514",
        "trigger_type": "manual",
        "execution_policy": "ask_approval",
        "target_type": "code_task",
        "code_task_config": {
            "workspace_root": str(repo),
            "team": {
                "orchestrator_model_id": "anthropic:claude-sonnet-4-20250514",
                "orchestration_mode": "delegated",
            },
            "timeout_seconds": 120,
        },
        "enabled": True,
    })

    with patch("services.code_orchestrator_service.CodeOrchestratorService", side_effect=_make_orchestrator):
        # 1. dry_run captures diff_summary and discards worktree.
        dry_run = await auto_svc.run_automation(automation["id"], dry_run=True, interactive_wait_seconds=0)
        assert dry_run["status"] == "completed"
        assert dry_run["dry_run"] is True
        assert dry_run["artifact_written"] is False
        assert dry_run["diff_summary"]["has_changes"] is True
        assert dry_run["diff_summary"]["file_count"] == 1
        dry_task = await real_orchestrator_cls(db_proxy).get_task(dry_run["code_task_id"])
        assert dry_task["status"] == "discarded"
        assert not Path(dry_task["worktree_path"]).exists()
        assert not (repo / "auto_patch.py").exists()

        # 2. ask_approval holds awaiting_approval until rejected (discards worktree).
        pending_reject = await auto_svc.run_automation(automation["id"], dry_run=False, interactive_wait_seconds=0)
        assert pending_reject["status"] == "awaiting_approval"
        assert pending_reject["artifact_written"] is False
        assert not (repo / "auto_patch.py").exists()

        rejected = await auto_svc.reject_run(pending_reject["id"], note="Skip this run")
        assert rejected["status"] == "rejected"
        rej_task = await real_orchestrator_cls(db_proxy).get_task(pending_reject["code_task_id"])
        assert rej_task["status"] == "discarded"
        assert not Path(rej_task["worktree_path"]).exists()
        assert not (repo / "auto_patch.py").exists()

        # 3. ask_approval -> approve_run applies worktree into repo.
        pending_approve = await auto_svc.run_automation(automation["id"], dry_run=False, interactive_wait_seconds=0)
        assert pending_approve["status"] == "awaiting_approval"
        approved = await auto_svc.approve_run(pending_approve["id"], note="Ship it")
        assert approved["status"] == "approved"
        assert approved["artifact_written"] is True
        app_task = await real_orchestrator_cls(db_proxy).get_task(pending_approve["code_task_id"])
        assert app_task["status"] == "applied"
        assert (repo / "auto_patch.py").read_text(encoding="utf-8") == "AUTO = True\n"


# ---------------------------------------------------------------------------
# Router smoke test
# ---------------------------------------------------------------------------


def test_coding_router_smoke_endpoints(db_proxy):
    import database

    mini_app = FastAPI()
    mini_app.include_router(coding_router.router)

    async def _get_db():
        return db_proxy

    mini_app.dependency_overrides[coding_router.get_db] = _get_db
    mini_app.dependency_overrides[database.get_db] = _get_db
    client = TestClient(mini_app)

    r_presets = client.get("/api/v1/code/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.json()["presets"]) >= 1

    r_status = client.get("/api/v1/code/runtime/status")
    assert r_status.status_code == 200
    body_status = r_status.json()
    assert body_status["runtime_id"] == "opencode"
    assert "policy_allowed" in body_status

    r_models = client.get("/api/v1/code/models")
    assert r_models.status_code == 200
    assert isinstance(r_models.json()["models"], list)

    r_tasks = client.get("/api/v1/code/tasks")
    assert r_tasks.status_code == 200
    assert r_tasks.json()["tasks"] == []
    assert r_tasks.json()["policy_allowed"] is True


def test_coding_router_override_survives_polluted_database_get_db(db_proxy, monkeypatch):
    import database

    async def _broken_get_db():
        raise AssertionError("polluted database.get_db should not be called")

    # Simulate test_app teardown leaving a stale/monkeypatched database.get_db
    monkeypatch.setattr(database, "get_db", _broken_get_db)

    mini_app = FastAPI()
    mini_app.include_router(coding_router.router)

    async def _get_db():
        return db_proxy

    mini_app.dependency_overrides[coding_router.get_db] = _get_db
    mini_app.dependency_overrides[database.get_db] = _get_db
    client = TestClient(mini_app)

    r_models = client.get("/api/v1/code/models")
    assert r_models.status_code == 200
    assert isinstance(r_models.json()["models"], list)

    r_tasks = client.get("/api/v1/code/tasks")
    assert r_tasks.status_code == 200
    assert r_tasks.json()["tasks"] == []
    assert r_tasks.json()["policy_allowed"] is True
