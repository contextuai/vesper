"""
Deep concurrency, anti-deadlock, lifecycle, SQLite storm, and governance stress
suite for Governed Background Automations, Code Orchestrator, OpenCode Runtime,
and LocalModelService GPU yielding.

Intentionally decoupled from top-level ``app.py`` imports (``app.py`` source
contracts are verified statically via AST/text inspection).
"""

from __future__ import annotations

import ast
import asyncio
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.coding_models import CodeTaskCreate
from repositories.audit_repository import AuditRepository
from repositories.automation_repository import (
    AutomationRepository,
    AutomationRunRepository,
)
from repositories.chunk_repository import ChunkRepository
from repositories.coding_repository import CodingTaskRepository
from repositories.document_repository import DocumentRepository
from repositories.knowledge_base_repository import KnowledgeBaseRepository
from routers import automations as automations_router
from routers import coding as coding_router
from services import audit_service
from services import automation_service
from services import code_orchestrator_service as cos
from services import net_guard
from services.automation_service import (
    AutomationScheduler,
    AutomationService,
    safe_write_markdown,
)
from services.coding_engine_base import CodingEngineAdapter
from services.local_model_service import LocalModelService, local_model_service
from services.opencode_client import build_isolated_opencode_config
from services.opencode_runtime_manager import OpenCodeRuntimeManager

_ENV_VARS_TO_CLEAR = (
    "VESPER_WORKTREES_DIR",
    "VESPER_POLICY_FILE",
    "VESPER_ENTERPRISE_SETTINGS_PATH",
    "VESPER_AUDIT_DB_PATH",
    "VESPER_ALLOW_AUTOMATIONS",
    "VESPER_ALLOW_CODE_AGENT",
    "VESPER_AIRPLANE_LOCK_ENFORCED",
    "VESPER_CODE_AGENT_ALLOW_SHELL",
    "VESPER_REQUIRE_CODE_APPROVAL",
    "VESPER_CODE_AGENT_ALLOWED_ROOTS",
    "VESPER_OPENCODE_BINARY_PATH",
)


def _reset_shared_runtime_state() -> None:
    net_guard._AIRPLANE_LOCK = False
    local_model_service._interactive_active_count = 0
    local_model_service._foreground_coding_count = 0
    local_model_service._active_inferences = 0
    automation_service._ACTIVE_AUTOMATION_IDS.clear()
    cos._SUBSCRIBERS.clear()
    cos._ACTIVE_ADAPTERS.clear()
    cos._ACTIVE_CHILD_ADAPTERS.clear()
    cos._ACTIVE_TASKS.clear()
    cos._SESSION_REMEMBERED_PERMS.clear()


@pytest.fixture(autouse=True)
def _isolate_env_and_state(tmp_path: Path, monkeypatch):
    for var in _ENV_VARS_TO_CLEAR:
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("VESPER_WORKTREES_DIR", str(tmp_path / "worktrees"))
    monkeypatch.setenv("VESPER_POLICY_FILE", str(tmp_path / "missing_policy.json"))
    monkeypatch.setenv(
        "VESPER_ENTERPRISE_SETTINGS_PATH",
        str(tmp_path / "user_enterprise_settings.json"),
    )
    monkeypatch.setenv("VESPER_AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    _reset_shared_runtime_state()

    yield

    _reset_shared_runtime_state()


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


def _done_event() -> Dict[str, Any]:
    return {
        "type": "done",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 5, "completion_tokens": 5},
    }


class _SimpleWriterAdapter(CodingEngineAdapter):
    engine_id = "mock-opencode"

    def __init__(
        self,
        worktree_path: Path,
        filename: str,
        content: str,
        *,
        delay: float = 0.0,
    ):
        self.worktree_path = worktree_path
        self.filename = filename
        self.content = content
        self.delay = delay
        self.aborted_sessions: List[str] = []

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
        if self.delay > 0:
            await asyncio.sleep(self.delay)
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
        self.aborted_sessions.append(session_id)
        return {"aborted": True}


class _PermissionGateAdapter(CodingEngineAdapter):
    engine_id = "mock-opencode"

    def __init__(
        self,
        worktree_path: Path,
        *,
        session_id: str = "sess-perm",
        perm_id: str = "perm-1",
        filename: str = "perm_file.py",
        content: str = "OK = True\n",
    ):
        self.worktree_path = worktree_path
        self.session_id = session_id
        self.perm_id = perm_id
        self.filename = filename
        self.content = content
        self.decided = asyncio.Event()
        self.decisions: List[tuple[str, str, str]] = []
        self.aborted_sessions: List[str] = []

    async def health(self) -> Dict[str, Any]:
        return {"healthy": True}

    async def create_session(self, title: str) -> Dict[str, Any]:
        return {"id": self.session_id, "title": title}

    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        agent: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        await asyncio.wait_for(self.decided.wait(), timeout=5.0)
        (self.worktree_path / self.filename).write_text(self.content, encoding="utf-8")
        return {"summary": f"Completed {self.filename}"}

    async def stream_events(self) -> AsyncIterator[Dict[str, Any]]:
        yield {
            "type": "permission.asked",
            "id": self.perm_id,
            "sessionID": self.session_id,
            "permission": "bash",
            "patterns": ["pytest"],
        }
        await self.decided.wait()

    async def respond_permission(
        self, session_id: str, permission_id: str, *, decision: str
    ) -> Dict[str, Any]:
        self.decisions.append((session_id, permission_id, decision))
        self.decided.set()
        return {"ok": True}

    async def get_diff(self, session_id: str) -> Dict[str, Any]:
        return {}

    async def abort_session(self, session_id: str) -> Dict[str, Any]:
        self.aborted_sessions.append(session_id)
        return {"aborted": True}


class _BlockingAdapter(CodingEngineAdapter):
    engine_id = "mock-opencode"

    def __init__(self, session_id: str = "sess-block"):
        self.session_id = session_id
        self.started = asyncio.Event()
        self.aborted_sessions: List[str] = []

    async def health(self) -> Dict[str, Any]:
        return {"healthy": True}

    async def create_session(self, title: str) -> Dict[str, Any]:
        return {"id": self.session_id, "title": title}

    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        agent: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.started.set()
        await asyncio.Event().wait()
        return {}

    async def stream_events(self) -> AsyncIterator[Dict[str, Any]]:
        await asyncio.Event().wait()
        if False:
            yield {}

    async def respond_permission(
        self, session_id: str, permission_id: str, *, decision: str
    ) -> Dict[str, Any]:
        return {"ok": True}

    async def get_diff(self, session_id: str) -> Dict[str, Any]:
        return {}

    async def abort_session(self, session_id: str) -> Dict[str, Any]:
        self.aborted_sessions.append(session_id)
        return {"aborted": True}


# ---------------------------------------------------------------------------
# 1. Scheduler no head-of-line blocking & shared in-flight guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_no_head_of_line_blocking_and_in_flight_guard(
    db_proxy, tmp_path: Path
):
    async def _body() -> None:
        svc = AutomationService(db_proxy)
        watch_dir = tmp_path / "watch"
        watch_dir.mkdir()

        past = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        auto_a = await svc.create_automation({
            "name": "Slow A",
            "prompt": "Slow task",
            "model_id": "openai:gpt-4o",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "enabled": True,
        })
        auto_b = await svc.create_automation({
            "name": "Fast B",
            "prompt": "Fast task",
            "model_id": "openai:gpt-4o",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "enabled": True,
        })
        auto_c = await svc.create_automation({
            "name": "Folder C",
            "prompt": "Changed: {folder_changes}",
            "model_id": "openai:gpt-4o",
            "trigger_type": "folder_watch",
            "watch_folder_path": str(watch_dir),
            "enabled": True,
        })
        await svc.repo.update_automation(auto_a["id"], {"next_run_at": past})
        await svc.repo.update_automation(auto_b["id"], {"next_run_at": past})
        (watch_dir / "new_doc.txt").write_text("payload", encoding="utf-8")

        a_started = asyncio.Event()
        b_done = asyncio.Event()
        c_done = asyncio.Event()
        call_counts: Dict[str, int] = {"slow": 0, "fast": 0, "folder": 0}

        async def _stream_dispatch(model_id, messages, **kwargs):
            user_text = messages[-1]["content"]
            if "Slow task" in user_text:
                call_counts["slow"] += 1
                a_started.set()
                await asyncio.sleep(1.5)
                yield {"type": "delta", "content": "slow ok"}
            elif "Fast task" in user_text:
                call_counts["fast"] += 1
                yield {"type": "delta", "content": "fast ok"}
                b_done.set()
            else:
                call_counts["folder"] += 1
                yield {"type": "delta", "content": "folder ok"}
                c_done.set()
            yield _done_event()

        scheduler = AutomationScheduler(db_proxy, tick_seconds=60, max_concurrent_runs=4)
        with patch("services.automation_service.stream_chat", side_effect=_stream_dispatch):
            t0 = time.monotonic()
            fired_1 = await scheduler.tick_once(wait=False)
            assert set(fired_1) == {auto_a["id"], auto_b["id"], auto_c["id"]}

            await asyncio.wait_for(asyncio.gather(b_done.wait(), c_done.wait()), timeout=0.6)
            fast_elapsed = time.monotonic() - t0
            assert fast_elapsed < 0.6

            await asyncio.wait_for(a_started.wait(), timeout=0.5)
            status = scheduler.get_status()
            assert status["in_flight_count"] >= 1
            assert auto_a["id"] in status["active_task_ids"]

            # Force A overdue again while still in flight: must NOT double-dispatch.
            await svc.repo.update_automation(auto_a["id"], {"next_run_at": past})
            fired_2 = await scheduler.tick_once(wait=False)
            assert auto_a["id"] not in fired_2

            await scheduler.drain(timeout=5.0)
            assert scheduler.get_status()["in_flight_count"] == 0
            assert call_counts == {"slow": 1, "fast": 1, "folder": 1}

            # Shared manual/scheduled guard via _ACTIVE_AUTOMATION_IDS
            manual_entered = asyncio.Event()
            manual_release = asyncio.Event()

            async def _manual_stream(model_id, messages, **kwargs):
                manual_entered.set()
                await manual_release.wait()
                yield {"type": "delta", "content": "manual done"}
                yield _done_event()

            await svc.repo.update_automation(auto_b["id"], {"next_run_at": past})
            with patch("services.automation_service.stream_chat", side_effect=_manual_stream):
                manual_task = asyncio.create_task(
                    svc.run_automation(auto_b["id"], dry_run=False)
                )
                await asyncio.wait_for(manual_entered.wait(), timeout=2.0)
                assert auto_b["id"] in automation_service._ACTIVE_AUTOMATION_IDS
                skipped = await scheduler.tick_once(wait=False)
                assert auto_b["id"] not in skipped
                manual_release.set()
                manual_res = await manual_task
                assert manual_res["status"] == "completed"
                assert auto_b["id"] not in automation_service._ACTIVE_AUTOMATION_IDS

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 2. Event loop stays responsive under concurrent automations
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_event_loop_stays_responsive_under_concurrent_automations(
    db_proxy, tmp_path: Path
):
    async def _body() -> None:
        svc = AutomationService(db_proxy)
        repo = _init_temp_git_repo(tmp_path / "repo_lag")

        watch_dir = tmp_path / "deep_watch"
        for sub in range(5):
            nested = watch_dir / f"dir_{sub}" / "leaf"
            nested.mkdir(parents=True, exist_ok=True)
            for idx in range(30):
                (nested / f"file_{idx}.txt").write_text(f"data {sub}-{idx}\n", encoding="utf-8")

        past = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        md_paths = [tmp_path / f"out_{i}.md" for i in range(3)]

        autos = []
        autos.append(await svc.create_automation({
            "name": "Cron Brief",
            "prompt": "Cron run",
            "model_id": "openai:gpt-4o",
            "trigger_type": "cron",
            "cron_expression": "*/5 * * * *",
            "execution_policy": "trusted",
            "output_save_path": str(md_paths[0]),
            "enabled": True,
        }))
        autos.append(await svc.create_automation({
            "name": "Interval Brief",
            "prompt": "Interval run",
            "model_id": "openai:gpt-4o",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "execution_policy": "trusted",
            "output_save_path": str(md_paths[1]),
            "enabled": True,
        }))
        autos.append(await svc.create_automation({
            "name": "Trusted Writer",
            "prompt": "Writer run",
            "model_id": "openai:gpt-4o",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "execution_policy": "trusted",
            "output_save_path": str(md_paths[2]),
            "enabled": True,
        }))
        autos.append(await svc.create_automation({
            "name": "Deep Watch",
            "prompt": "Watch run {folder_changes}",
            "model_id": "openai:gpt-4o",
            "trigger_type": "folder_watch",
            "watch_folder_path": str(watch_dir),
            "enabled": True,
        }))
        autos.append(await svc.create_automation({
            "name": "Code Task",
            "prompt": "Create lag_check.py",
            "model_id": "openai:gpt-4o",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "execution_policy": "trusted",
            "target_type": "code_task",
            "code_task_config": {
                "workspace_root": str(repo),
                "team": {
                    "orchestrator_model_id": "openai:gpt-4o",
                    "orchestration_mode": "delegated",
                },
                "timeout_seconds": 60,
            },
            "enabled": True,
        }))
        autos.append(await svc.create_automation({
            "name": "Audit Storm",
            "prompt": "Audit run",
            "model_id": "openai:gpt-4o",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "enabled": True,
        }))

        for idx in (0, 1, 2, 4, 5):
            await svc.repo.update_automation(autos[idx]["id"], {"next_run_at": past})
        (watch_dir / "dir_0" / "leaf" / "trigger.txt").write_text("changed\n", encoding="utf-8")

        real_orch_cls = cos.CodeOrchestratorService

        def _make_orch(db):
            return real_orch_cls(
                db,
                engine_factory=lambda tid, wt, cfg, doc: _SimpleWriterAdapter(
                    wt, "lag_check.py", "LAG = 0\n"
                ),
            )

        async def _fast_stream(model_id, messages, **kwargs):
            await asyncio.sleep(0.05)
            yield {"type": "delta", "content": "# Output\n" + ("x" * 2048)}
            yield _done_event()

        max_lag = 0.0
        stop_hb = asyncio.Event()

        async def _heartbeat() -> None:
            nonlocal max_lag
            loop = asyncio.get_running_loop()
            interval = 0.02
            while not stop_hb.is_set():
                t_before = loop.time()
                await asyncio.sleep(interval)
                lag = (loop.time() - t_before) - interval
                if lag > max_lag:
                    max_lag = lag

        hb_task = asyncio.create_task(_heartbeat())
        scheduler = AutomationScheduler(db_proxy, tick_seconds=60, max_concurrent_runs=6)
        try:
            with patch("services.automation_service.stream_chat", side_effect=_fast_stream), \
                 patch("services.code_orchestrator_service.CodeOrchestratorService", side_effect=_make_orch):
                fired = await scheduler.tick_once(wait=True)
            assert len(fired) == 6
        finally:
            stop_hb.set()
            await hb_task

        assert max_lag < 0.25, f"Event loop stalled for {max_lag:.3f}s"
        assert (repo / "lag_check.py").exists()
        for p in md_paths:
            assert p.exists()

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 3. Chat & foreground coding never blocked or clobbered by background jobs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_and_foreground_coding_never_blocked_or_clobbered_by_background_automations(
    db_proxy, tmp_path: Path
):
    async def _body() -> None:
        svc = AutomationService(db_proxy)
        repo = _init_temp_git_repo(tmp_path / "repo_fg")
        stream_calls: List[str] = []

        async def _fake_stream(model_id, messages, **kwargs):
            stream_calls.append(model_id)
            yield {"type": "delta", "content": f"ok:{model_id}"}
            yield _done_event()

        # (a) Cloud automation runs immediately while interactive chat is active.
        cloud_auto = await svc.create_automation({
            "name": "Cloud Auto",
            "prompt": "Cloud work",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "enabled": True,
        })
        # (b) __DEFAULT__ pointing to cloud runs immediately while interactive chat is active.
        default_auto = await svc.create_automation({
            "name": "Default Cloud Auto",
            "prompt": "Default cloud work",
            "model_id": "__DEFAULT__",
            "trigger_type": "manual",
            "enabled": True,
        })
        # (c) & (d) Local automation yields/defers or wakes up when chat finishes.
        local_auto = await svc.create_automation({
            "name": "Local Auto",
            "prompt": "Local work",
            "model_id": "local:qwen3.5-9b",
            "trigger_type": "manual",
            "enabled": True,
        })
        local_code_auto = await svc.create_automation({
            "name": "Local Code Auto",
            "prompt": "Edit something",
            "model_id": "local:qwen3.5-9b",
            "trigger_type": "manual",
            "target_type": "code_task",
            "code_task_config": {
                "workspace_root": str(repo),
                "team": {
                    "orchestrator_model_id": "local:qwen3.5-9b",
                    "orchestration_mode": "delegated",
                },
            },
            "enabled": True,
        })

        local_model_service.begin_interactive()
        try:
            with patch("services.automation_service.stream_chat", side_effect=_fake_stream), \
                 patch(
                     "services.automation_service.resolve_default_model",
                     new=AsyncMock(return_value="openai:gpt-4o"),
                 ):
                t0 = time.monotonic()
                r_cloud = await svc.run_automation(
                    cloud_auto["id"],
                    trigger_source="schedule",
                    interactive_wait_seconds=5.0,
                )
                assert r_cloud["status"] == "completed"
                assert time.monotonic() - t0 < 0.3

                t1 = time.monotonic()
                r_def = await svc.run_automation(
                    default_auto["id"],
                    trigger_source="schedule",
                    interactive_wait_seconds=5.0,
                )
                assert r_def["status"] == "completed"
                assert time.monotonic() - t1 < 0.3

                calls_before_defer = len(stream_calls)
                before_defer_dt = datetime.now(timezone.utc)
                r_def_local = await svc.run_automation(
                    local_auto["id"],
                    trigger_source="schedule",
                    interactive_wait_seconds=0.25,
                )
                assert r_def_local["status"] == "deferred"
                assert len(stream_calls) == calls_before_defer
                refreshed = await svc.get_automation(local_auto["id"])
                assert refreshed["run_count"] == 0
                next_dt = datetime.fromisoformat(refreshed["next_run_at"].replace("Z", "+00:00"))
                delta_s = (next_dt - before_defer_dt).total_seconds()
                assert 90 <= delta_s <= 150
        finally:
            local_model_service.end_interactive()

        # (d) Chat finishes at 0.15s before interactive_wait_seconds=2.0 -> wakes up & completes.
        local_model_service.begin_interactive()

        async def _release_chat() -> None:
            await asyncio.sleep(0.15)
            local_model_service.end_interactive()

        releaser = asyncio.create_task(_release_chat())
        try:
            with patch("services.automation_service.stream_chat", side_effect=_fake_stream):
                t2 = time.monotonic()
                r_wake = await svc.run_automation(
                    local_auto["id"],
                    trigger_source="schedule",
                    interactive_wait_seconds=2.0,
                )
                elapsed = time.monotonic() - t2
                assert r_wake["status"] == "completed"
                assert elapsed < 0.5
        finally:
            await releaser

        # ensure_loaded(allow_model_switch_while_interactive=False) refuses unload during chat.
        model_a = tmp_path / "model_a.gguf"
        model_b = tmp_path / "model_b.gguf"
        model_a.write_bytes(b"A")
        model_b.write_bytes(b"B")

        class _FakeRuntime:
            runtime_id = "llama-server"
            is_running = True
            base_url = "http://127.0.0.1:9999"

            def is_available(self) -> bool:
                return True

        lms = LocalModelService(runtime_manager=_FakeRuntime())
        lms._loaded_model_path = str(model_a.resolve())
        lms._active_runtime_id = "llama-server"
        unload_mock = AsyncMock()
        lms.begin_interactive()
        try:
            with patch.object(lms, "_verify_model_integrity", return_value=(None, None)), \
                 patch.object(lms, "_unload_unlocked", unload_mock):
                with pytest.raises(RuntimeError, match="Interactive chat"):
                    await lms.ensure_loaded(
                        "model-b",
                        model_config={"model_metadata": {"gguf_path": str(model_b), "runtime": "llama-server"}},
                        allow_model_switch_while_interactive=False,
                    )
            unload_mock.assert_not_awaited()
        finally:
            lms.end_interactive()

        # Foreground coding busy -> local prompt & local code_task defer cleanly.
        local_model_service.begin_foreground_coding()
        try:
            with patch("services.automation_service.stream_chat", side_effect=_fake_stream):
                r_prompt_defer = await svc.run_automation(
                    local_auto["id"],
                    trigger_source="schedule",
                    interactive_wait_seconds=0.15,
                )
                assert r_prompt_defer["status"] == "deferred"

                r_code_defer = await svc.run_automation(
                    local_code_auto["id"],
                    trigger_source="schedule",
                    interactive_wait_seconds=0.15,
                )
                assert r_code_defer["status"] == "deferred"
                assert r_code_defer["code_task_id"] is None
        finally:
            local_model_service.end_foreground_coding()

        assert not local_model_service.is_interactive_busy()
        assert not local_model_service.is_foreground_coding_busy()

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 4. Mode B permission gate no deadlock & child abort cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mode_b_permission_gate_no_deadlock_and_child_abort(
    db_proxy, tmp_path: Path
):
    async def _body() -> None:
        repo = _init_temp_git_repo(tmp_path / "repo_mode_b_perm")
        adapters: List[_PermissionGateAdapter] = []

        def _perm_factory(tid: str, wt: Path, cfg: Path, doc: Dict[str, Any]):
            ad = _PermissionGateAdapter(
                wt,
                session_id="sess-child-perm",
                perm_id="perm-child-1",
                filename="child_ok.py",
                content="CHILD = 1\n",
            )
            adapters.append(ad)
            return ad

        orch = cos.CodeOrchestratorService(db_proxy, engine_factory=_perm_factory)
        created = await orch.create_task(
            CodeTaskCreate(
                title="Mode B Perm",
                prompt="Implement child_ok.py",
                workspace_root=str(repo),
                team={
                    "orchestrator_model_id": "openai:gpt-4o",
                    "orchestration_mode": "decomposed",
                    "auto_approve_plan": True,
                    "run_reviewer_pass": False,
                    "sub_agents": [
                        {
                            "id": "coder-local",
                            "name": "Local Coder",
                            "role": "coder",
                            "model_id": "local:qwen3.5-9b",
                        }
                    ],
                },
            ),
            auto_start=False,
        )
        task_id = created["id"]
        await orch.repo.update_task(
            task_id,
            {
                "subtasks": [
                    {
                        "id": "sub-local-1",
                        "title": "Write child_ok.py",
                        "description": "Add child_ok.py",
                        "assigned_agent_id": "coder-local",
                        "assigned_model_id": "local:qwen3.5-9b",
                        "status": "pending",
                    }
                ]
            },
        )

        q = cos.subscribe(task_id)
        exec_task = asyncio.create_task(orch.run_decomposed_execute(task_id))
        try:
            perm_event = None
            while True:
                ev = await asyncio.wait_for(q.get(), timeout=5.0)
                if ev.get("type") == "permission_asked":
                    perm_event = ev
                    break
            assert perm_event is not None
            assert perm_event["permission"]["child_key"]
            await orch.resolve_permission(task_id, "perm-child-1", "allow")
            done = await asyncio.wait_for(exec_task, timeout=5.0)
        finally:
            cos.unsubscribe(task_id, q)

        assert done["status"] == "ready_to_apply"
        assert done["diff_summary"]["has_changes"] is True
        assert {f["path"] for f in done["diff_summary"]["files"]} == {"child_ok.py"}
        assert adapters[0].decisions == [("sess-child-perm", "perm-child-1", "allow")]
        assert not cos._get_local_coding_lock().locked()
        assert cos._ACTIVE_CHILD_ADAPTERS == {}

        applied = await orch.apply_task(task_id)
        assert applied["apply_result"]["applied"] is True
        assert (repo / "child_ok.py").read_text(encoding="utf-8") == "CHILD = 1\n"

        # Child abort: verify abort_task cancels child, calls abort_session, clears state.
        blocking_adapters: List[_BlockingAdapter] = []

        def _block_factory(tid: str, wt: Path, cfg: Path, doc: Dict[str, Any]):
            ad = _BlockingAdapter(session_id="sess-child-hang")
            blocking_adapters.append(ad)
            return ad

        abort_orch = cos.CodeOrchestratorService(db_proxy, engine_factory=_block_factory)
        abort_created = await abort_orch.create_task(
            CodeTaskCreate(
                title="Mode B Abort",
                prompt="Hang child",
                workspace_root=str(repo),
                team={
                    "orchestrator_model_id": "openai:gpt-4o",
                    "orchestration_mode": "decomposed",
                    "auto_approve_plan": True,
                    "run_reviewer_pass": False,
                    "sub_agents": [
                        {
                            "id": "coder-local",
                            "name": "Local Coder",
                            "role": "coder",
                            "model_id": "local:qwen3.5-9b",
                        }
                    ],
                },
            ),
            auto_start=False,
        )
        abort_tid = abort_created["id"]
        await abort_orch.repo.update_task(
            abort_tid,
            {
                "subtasks": [
                    {
                        "id": "sub-hang",
                        "title": "Hang",
                        "description": "Never finishes",
                        "assigned_agent_id": "coder-local",
                        "assigned_model_id": "local:qwen3.5-9b",
                        "status": "pending",
                    }
                ]
            },
        )
        bg = asyncio.create_task(abort_orch.run_decomposed_execute(abort_tid))
        cos._ACTIVE_TASKS[abort_tid] = bg
        for _ in range(100):
            if blocking_adapters and blocking_adapters[0].started.is_set():
                break
            await asyncio.sleep(0.02)
        assert blocking_adapters and blocking_adapters[0].started.is_set()

        aborted = await abort_orch.abort_task(abort_tid)
        assert aborted["status"] == "aborted"
        assert blocking_adapters[0].aborted_sessions == ["sess-child-hang"]
        assert not cos._get_local_coding_lock().locked()
        assert abort_tid not in cos._ACTIVE_CHILD_ADAPTERS

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 5. Full-stack zero-deadlock stress matrix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zero_deadlock_full_stack_stress_matrix(db_proxy, tmp_path: Path):
    async def _body() -> None:
        repo = _init_temp_git_repo(tmp_path / "repo_matrix")
        auto_svc = AutomationService(db_proxy)
        real_orch_cls = cos.CodeOrchestratorService

        def _matrix_factory(tid: str, wt: Path, cfg: Path, doc: Dict[str, Any]):
            title = str(doc.get("title") or "")
            sub = doc.get("subtask") or {}
            if sub.get("id") == "m-sub-1":
                return _SimpleWriterAdapter(wt, "mode_b_1.py", "B1 = 1\n")
            if sub.get("id") == "m-sub-2":
                return _SimpleWriterAdapter(wt, "mode_b_2.py", "B2 = 2\n")
            if "Mode A Auto" in title:
                return _SimpleWriterAdapter(wt, "mode_a_auto.py", "MA = 1\n")
            return _SimpleWriterAdapter(wt, f"auto_{tid[-6:]}.py", "X = 1\n")

        def _make_orch(db):
            return real_orch_cls(db, engine_factory=_matrix_factory)

        local_prompt = await auto_svc.create_automation({
            "name": "Local Prompt Matrix",
            "prompt": "local matrix",
            "model_id": "local:qwen3.5-9b",
            "trigger_type": "manual",
            "enabled": True,
        })
        cloud_prompt = await auto_svc.create_automation({
            "name": "Cloud Prompt Matrix",
            "prompt": "cloud matrix",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "enabled": True,
        })
        mode_a_auto = await auto_svc.create_automation({
            "name": "Mode A Auto",
            "prompt": "write mode_a_auto.py",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "execution_policy": "trusted",
            "target_type": "code_task",
            "code_task_config": {
                "workspace_root": str(repo),
                "team": {
                    "orchestrator_model_id": "openai:gpt-4o",
                    "orchestration_mode": "delegated",
                },
            },
            "enabled": True,
        })
        mode_b_auto = await auto_svc.create_automation({
            "name": "Mode B Auto",
            "prompt": "write mode_b_1.py and mode_b_2.py",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "execution_policy": "trusted",
            "target_type": "code_task",
            "code_task_config": {
                "workspace_root": str(repo),
                "team": {
                    "orchestrator_model_id": "openai:gpt-4o",
                    "orchestration_mode": "decomposed",
                    "auto_approve_plan": True,
                    "run_reviewer_pass": False,
                    "sub_agents": [
                        {"id": "coder", "name": "Coder", "role": "coder", "model_id": "openai:gpt-4o"}
                    ],
                },
            },
            "enabled": True,
        })
        pending_auto = await auto_svc.create_automation({
            "name": "Pending Review",
            "prompt": "pending matrix",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "execution_policy": "ask_approval",
            "output_save_path": str(tmp_path / "pending.md"),
            "enabled": True,
        })

        async def _fake_stream(model_id, messages, **kwargs):
            text = messages[-1]["content"]
            if "Break the coding task below" in text:
                yield {
                    "type": "delta",
                    "content": (
                        '[{"id": "m-sub-1", "title": "S1", "description": "add mode_b_1.py", '
                        '"assigned_agent_id": "coder", "assigned_model_id": "openai:gpt-4o"},'
                        '{"id": "m-sub-2", "title": "S2", "description": "add mode_b_2.py", '
                        '"assigned_agent_id": "coder", "assigned_model_id": "openai:gpt-4o"}]'
                    ),
                }
            else:
                await asyncio.sleep(0.02)
                yield {"type": "delta", "content": "matrix ok"}
            yield _done_event()

        with patch("services.automation_service.stream_chat", side_effect=_fake_stream), \
             patch("services.code_orchestrator_service.stream_chat", side_effect=_fake_stream), \
             patch("services.code_orchestrator_service.CodeOrchestratorService", side_effect=_make_orch):
            pending_run = await auto_svc.run_automation(pending_auto["id"], dry_run=False)
            assert pending_run["status"] == "awaiting_approval"

            # Foreground Mode A with permission.asked -> allow
            fg_perm_orch = real_orch_cls(
                db_proxy,
                engine_factory=lambda tid, wt, cfg, doc: _PermissionGateAdapter(
                    wt,
                    session_id="sess-fg-perm",
                    perm_id="perm-fg-1",
                    filename="fg_perm.py",
                    content="FG = True\n",
                ),
            )
            fg_perm_task = await fg_perm_orch.create_task(
                CodeTaskCreate(
                    title="FG Perm",
                    prompt="fg perm",
                    workspace_root=str(repo),
                    team={"orchestrator_model_id": "local:qwen3.5-9b", "orchestration_mode": "delegated"},
                ),
                auto_start=True,
            )

            # Foreground Mode A aborted mid-flight
            block_adapter = _BlockingAdapter(session_id="sess-fg-abort")
            fg_abort_orch = real_orch_cls(
                db_proxy,
                engine_factory=lambda tid, wt, cfg, doc: block_adapter,
            )
            fg_abort_task = await fg_abort_orch.create_task(
                CodeTaskCreate(
                    title="FG Abort",
                    prompt="fg abort",
                    workspace_root=str(repo),
                    team={"orchestrator_model_id": "openai:gpt-4o", "orchestration_mode": "delegated"},
                ),
                auto_start=True,
            )

            async def _drive_fg_perm() -> None:
                for _ in range(150):
                    cur = await fg_perm_orch.get_task(fg_perm_task["id"])
                    if cur["status"] == "awaiting_permission":
                        await fg_perm_orch.resolve_permission(
                            fg_perm_task["id"], "perm-fg-1", "allow"
                        )
                        break
                    await asyncio.sleep(0.02)
                bg = cos._ACTIVE_TASKS.get(fg_perm_task["id"])
                if bg is not None:
                    await bg

            async def _drive_fg_abort() -> None:
                for _ in range(150):
                    if block_adapter.started.is_set():
                        await fg_abort_orch.abort_task(fg_abort_task["id"])
                        return
                    await asyncio.sleep(0.02)
                raise AssertionError("Blocking foreground task never started")

            async def _chat_churn() -> None:
                for _ in range(8):
                    local_model_service.begin_interactive()
                    await asyncio.sleep(0.015)
                    local_model_service.end_interactive()
                    await asyncio.sleep(0.01)

            async def _race_pending() -> List[Any]:
                return await asyncio.gather(
                    auto_svc.approve_run(pending_run["id"], note="go"),
                    auto_svc.reject_run(pending_run["id"], note="no"),
                    return_exceptions=True,
                )

            results = await asyncio.gather(
                auto_svc.run_automation(local_prompt["id"], trigger_source="schedule", interactive_wait_seconds=2.0),
                auto_svc.run_automation(cloud_prompt["id"], trigger_source="schedule"),
                auto_svc.run_automation(mode_a_auto["id"], trigger_source="schedule"),
                auto_svc.run_automation(mode_b_auto["id"], trigger_source="schedule"),
                _drive_fg_perm(),
                _drive_fg_abort(),
                _chat_churn(),
                _race_pending(),
                return_exceptions=True,
            )

            for idx, res in enumerate(results):
                assert not isinstance(res, BaseException), f"Branch {idx} raised: {res!r}"

            review_outcomes = results[7]
            successes = [o for o in review_outcomes if isinstance(o, dict)]
            errors = [o for o in review_outcomes if isinstance(o, ValueError)]
            assert len(successes) == 1
            assert len(errors) == 1

            assert (await fg_perm_orch.get_task(fg_perm_task["id"]))["status"] == "ready_to_apply"
            assert (await fg_abort_orch.get_task(fg_abort_task["id"]))["status"] == "aborted"

            assert not cos._get_local_coding_lock().locked()
            assert not local_model_service.is_interactive_busy()
            assert not local_model_service.is_foreground_coding_busy()
            assert local_model_service._active_inferences == 0

            git_status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            )
            assert git_status.stdout.strip() == ""

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 6. TOCTOU approve/reject race & coding lifecycle guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_toctou_approve_reject_race_and_coding_lifecycle_guards(
    db_proxy, tmp_path: Path
):
    async def _body() -> None:
        import database

        repo = _init_temp_git_repo(tmp_path / "repo_toctou")
        svc = AutomationService(db_proxy)
        real_orch_cls = cos.CodeOrchestratorService

        async def _ok_stream(model_id, messages, **kwargs):
            yield {"type": "delta", "content": "approved draft"}
            yield _done_event()

        # 1. Prompt automation: approve vs reject race + double approve race
        p_auto = await svc.create_automation({
            "name": "Prompt Race",
            "prompt": "Draft",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "execution_policy": "ask_approval",
            "output_save_path": str(tmp_path / "draft.md"),
            "enabled": True,
        })
        with patch("services.automation_service.stream_chat", side_effect=_ok_stream):
            r1 = await svc.run_automation(p_auto["id"], dry_run=False)
            r2 = await svc.run_automation(p_auto["id"], dry_run=False)

        outcomes_1 = await asyncio.gather(
            svc.approve_run(r1["id"]),
            svc.reject_run(r1["id"]),
            return_exceptions=True,
        )
        assert sum(isinstance(x, dict) for x in outcomes_1) == 1
        assert sum(isinstance(x, ValueError) for x in outcomes_1) == 1

        outcomes_2 = await asyncio.gather(
            svc.approve_run(r2["id"]),
            svc.approve_run(r2["id"]),
            return_exceptions=True,
        )
        assert sum(isinstance(x, dict) for x in outcomes_2) == 1
        assert sum(isinstance(x, ValueError) for x in outcomes_2) == 1

        # 2. Code task automation: approve vs reject race leaves repo consistent
        c_auto = await svc.create_automation({
            "name": "Code Race",
            "prompt": "Create race_file.py",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "execution_policy": "ask_approval",
            "target_type": "code_task",
            "code_task_config": {
                "workspace_root": str(repo),
                "team": {
                    "orchestrator_model_id": "openai:gpt-4o",
                    "orchestration_mode": "delegated",
                },
            },
            "enabled": True,
        })
        with patch(
            "services.code_orchestrator_service.CodeOrchestratorService",
            side_effect=lambda db: real_orch_cls(
                db,
                engine_factory=lambda tid, wt, cfg, doc: _SimpleWriterAdapter(
                    wt, "race_file.py", "RACE = 1\n"
                ),
            ),
        ):
            cr = await svc.run_automation(c_auto["id"], dry_run=False)
        assert cr["status"] == "awaiting_approval"

        c_outcomes = await asyncio.gather(
            svc.approve_run(cr["id"]),
            svc.reject_run(cr["id"]),
            return_exceptions=True,
        )
        assert sum(isinstance(x, dict) for x in c_outcomes) == 1
        assert sum(isinstance(x, ValueError) for x in c_outcomes) == 1
        c_task = await real_orch_cls(db_proxy).get_task(cr["code_task_id"])
        assert c_task["status"] in ("applied", "discarded")

        # 3. Coding lifecycle guards & HTTP 409 mapping
        orch = real_orch_cls(
            db_proxy,
            engine_factory=lambda tid, wt, cfg, doc: _BlockingAdapter(session_id="sess-life"),
        )
        plan_task = await orch.create_task(
            CodeTaskCreate(
                title="Plan Guard",
                prompt="Plan",
                workspace_root=str(repo),
                team={
                    "orchestrator_model_id": "openai:gpt-4o",
                    "orchestration_mode": "decomposed",
                    "auto_approve_plan": False,
                },
            ),
            auto_start=False,
        )
        await orch.repo.update_task(plan_task["id"], {"status": "awaiting_plan_approval"})
        sub_payload = [
            {
                "id": "s1",
                "title": "Sub 1",
                "description": "Do it",
                "assigned_agent_id": "coder",
                "assigned_model_id": "openai:gpt-4o",
            }
        ]
        await orch.approve_and_execute_plan(plan_task["id"], sub_payload, execute_now=True)
        with pytest.raises(RuntimeError):
            await orch.approve_and_execute_plan(plan_task["id"], sub_payload, execute_now=True)

        # HTTP 409 checks via coding_router
        mini_app = FastAPI()
        mini_app.include_router(coding_router.router)

        async def _get_db():
            return db_proxy

        mini_app.dependency_overrides[coding_router.get_db] = _get_db
        mini_app.dependency_overrides[database.get_db] = _get_db
        client = TestClient(mini_app)

        r_plan_409 = client.post(
            f"/api/v1/code/tasks/{plan_task['id']}/plan/approve",
            json={"subtasks": sub_payload, "execute_now": True},
        )
        assert r_plan_409.status_code == 409

        # apply_task on running task -> RuntimeError & HTTP 409
        with pytest.raises(RuntimeError):
            await orch.apply_task(plan_task["id"])
        r_apply_run_409 = client.post(f"/api/v1/code/tasks/{plan_task['id']}/apply")
        assert r_apply_run_409.status_code == 409

        # Clean up running plan task as discarded, then apply_task -> RuntimeError & HTTP 409
        await orch.discard_task(plan_task["id"])
        with pytest.raises(RuntimeError):
            await orch.apply_task(plan_task["id"])
        r_apply_disc_409 = client.post(f"/api/v1/code/tasks/{plan_task['id']}/apply")
        assert r_apply_disc_409.status_code == 409

        # discard_task on active running run_delegated stays "discarded" (not "aborted")
        blocker = _BlockingAdapter(session_id="sess-discard-live")
        disc_orch = real_orch_cls(
            db_proxy,
            engine_factory=lambda tid, wt, cfg, doc: blocker,
        )
        disc_task = await disc_orch.create_task(
            CodeTaskCreate(
                title="Discard Live",
                prompt="Run forever",
                workspace_root=str(repo),
                team={"orchestrator_model_id": "openai:gpt-4o", "orchestration_mode": "delegated"},
            ),
            auto_start=True,
        )
        for _ in range(100):
            if blocker.started.is_set():
                break
            await asyncio.sleep(0.02)
        assert blocker.started.is_set()
        disc_bg = cos._ACTIVE_TASKS.get(disc_task["id"])
        discarded = await disc_orch.discard_task(disc_task["id"])
        if disc_bg is not None:
            await asyncio.gather(disc_bg, return_exceptions=True)
        final = await disc_orch.get_task(disc_task["id"])
        assert discarded["status"] == "discarded"
        assert final["status"] == "discarded"

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 7. Unattended code_task never deadlocks on permission ask
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unattended_code_task_never_deadlocks_on_permission_ask(
    db_proxy, tmp_path: Path
):
    async def _body() -> None:
        team = {
            "orchestrator_model_id": "openai:gpt-4o",
            "orchestration_mode": "delegated",
            "sub_agents": [
                {"id": "coder-1", "name": "Coder", "role": "coder", "model_id": "openai:gpt-4o", "allow_edit": True, "allow_shell": True},
                {"id": "rev-1", "name": "Reviewer", "role": "reviewer", "model_id": "openai:gpt-4o", "allow_edit": True, "allow_shell": True},
                {"id": "res-1", "name": "Researcher", "role": "researcher", "model_id": "openai:gpt-4o", "allow_edit": True, "allow_shell": True},
            ],
        }

        cfg_no_shell = build_isolated_opencode_config(
            team,
            v1_base_url="http://127.0.0.1:18741/v1",
            internal_token="tok",
            policy={"code_agent_allow_shell": True, "require_code_approval": True},
            airplane_lock=False,
            unattended=True,
            unattended_allow_shell=False,
            background=True,
        )
        assert cfg_no_shell["provider"]["vesper"]["options"]["headers"]["X-Vesper-Background"] == "1"
        assert "ask" not in cfg_no_shell["permission"].values()
        for agent_cfg in cfg_no_shell["agents"].values():
            for rule in agent_cfg["permissions"]:
                assert rule["action"] != "ask"
            assert _perm_action(agent_cfg, "bash") == "deny"
            assert _perm_action(agent_cfg, "webfetch") == "deny"
        for ro_key in ("rev-1", "res-1"):
            assert _perm_action(cfg_no_shell["agents"][ro_key], "edit") == "deny"
            assert _perm_action(cfg_no_shell["agents"][ro_key], "bash") == "deny"

        cfg_allow_shell = build_isolated_opencode_config(
            team,
            v1_base_url="http://127.0.0.1:18741/v1",
            internal_token="tok",
            policy={"code_agent_allow_shell": True, "require_code_approval": True},
            airplane_lock=False,
            unattended=True,
            unattended_allow_shell=True,
            background=True,
        )
        assert _perm_action(cfg_allow_shell["agents"]["orchestrator"], "bash") == "allow"
        assert _perm_action(cfg_allow_shell["agents"]["coder-1"], "bash") == "allow"
        assert _perm_action(cfg_allow_shell["agents"]["orchestrator"], "webfetch") == "deny"
        for ro_key in ("rev-1", "res-1"):
            assert _perm_action(cfg_allow_shell["agents"][ro_key], "edit") == "deny"
            assert _perm_action(cfg_allow_shell["agents"][ro_key], "bash") == "deny"

        # Runtime test: unattended code_task auto-denies permission.asked and never stalls.
        repo = _init_temp_git_repo(tmp_path / "repo_unattended")
        real_orch_cls = cos.CodeOrchestratorService
        adapters: List[_PermissionGateAdapter] = []

        def _make_orch(db):
            def _factory(tid: str, wt: Path, cfg: Path, doc: Dict[str, Any]):
                ad = _PermissionGateAdapter(
                    wt,
                    session_id="sess-unatt",
                    perm_id="perm-unatt-1",
                    filename="unatt.py",
                    content="UNATT = True\n",
                )
                adapters.append(ad)
                return ad

            return real_orch_cls(db, engine_factory=_factory)

        svc = AutomationService(db_proxy)
        auto = await svc.create_automation({
            "name": "Unattended Auto",
            "prompt": "Try bash",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "execution_policy": "read_only",
            "target_type": "code_task",
            "code_task_config": {
                "workspace_root": str(repo),
                "team": {"orchestrator_model_id": "openai:gpt-4o", "orchestration_mode": "delegated"},
            },
            "enabled": True,
        })

        with patch("services.code_orchestrator_service.CodeOrchestratorService", side_effect=_make_orch):
            run = await svc.run_automation(auto["id"], trigger_source="schedule")

        assert run["status"] == "completed"
        assert adapters[0].decisions == [("sess-unatt", "perm-unatt-1", "deny")]
        task_doc = await real_orch_cls(db_proxy).get_task(run["code_task_id"])
        assert task_doc["status"] != "awaiting_permission"
        event_types = [e.get("type") for e in task_doc.get("events") or []]
        assert "permission_auto_denied_unattended" in event_types

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 8. SSE control event preservation, scheduler.stop(), runtime cancel reap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_control_event_preservation_and_scheduler_stop_and_runtime_cancel(
    db_proxy, tmp_path: Path
):
    async def _body() -> None:
        # 1. Queue backpressure preserves critical control events.
        q = cos.subscribe("sse-test")
        try:
            for i in range(100):
                cos._publish("sse-test", {"type": "delta", "seq": i})
            cos._publish("sse-test", {"type": "permission_asked", "id": "p-crit"})
            for i in range(100, 209):
                cos._publish("sse-test", {"type": "delta", "seq": i})
            cos._publish("sse-test", {"type": "task_completed", "status": "completed"})

            drained = []
            while not q.empty():
                drained.append(q.get_nowait())
            types = [e["type"] for e in drained]
            assert "permission_asked" in types
            assert "task_completed" in types
        finally:
            cos.unsubscribe("sse-test", q)

        # 2. AutomationScheduler.stop() cancels in-flight runs and marks them failed/Cancelled.
        svc = AutomationService(db_proxy)
        past = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        slow_auto = await svc.create_automation({
            "name": "Stop Me",
            "prompt": "Sleep forever",
            "model_id": "openai:gpt-4o",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "enabled": True,
        })
        await svc.repo.update_automation(slow_auto["id"], {"next_run_at": past})
        started = asyncio.Event()

        async def _hang_stream(model_id, messages, **kwargs):
            started.set()
            await asyncio.sleep(60.0)
            yield _done_event()

        scheduler = AutomationScheduler(db_proxy, tick_seconds=60)
        with patch("services.automation_service.stream_chat", side_effect=_hang_stream):
            await scheduler.tick_once(wait=False)
            await asyncio.wait_for(started.wait(), timeout=2.0)
            t0 = time.monotonic()
            await asyncio.wait_for(scheduler.stop(), timeout=2.0)
            assert time.monotonic() - t0 < 2.0

        assert scheduler._in_flight == set()
        assert scheduler._running_tasks == {}
        runs = await svc.list_runs(automation_id=slow_auto["id"])
        assert len(runs) == 1
        assert runs[0]["status"] == "failed"
        assert "Cancelled" in (runs[0]["error_message"] or "")

        # 3. Cancelling OpenCodeRuntimeManager.start_server() kills & reaps fake subprocess.
        shim = tmp_path / "fake_opencode"
        shim.write_text(
            f"#!{sys.executable}\nimport time\ntime.sleep(60)\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)
        cfg_path = tmp_path / "cfg.json"
        cfg_path.write_text("{}", encoding="utf-8")

        mgr = OpenCodeRuntimeManager()
        with patch.dict(os.environ, {"VESPER_OPENCODE_BINARY_PATH": str(shim)}):
            start_task = asyncio.create_task(
                mgr.start_server("cancel-test-1", str(tmp_path), cfg_path, timeout_seconds=30.0)
            )
            for _ in range(100):
                if "cancel-test-1" in mgr._handles:
                    break
                await asyncio.sleep(0.02)
            assert "cancel-test-1" in mgr._handles
            proc = mgr._handles["cancel-test-1"]["proc"]
            assert proc.poll() is None

            start_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await start_task

        assert proc.poll() is not None
        assert "cancel-test-1" not in mgr._handles

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 9. SQLite & Audit concurrent write storm
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sqlite_and_audit_concurrent_write_storm(
    sqlite_adapter, db_proxy, tmp_path: Path
):
    async def _body() -> None:
        # Verify WAL/busy_timeout/synchronous PRAGMAs.
        async with sqlite_adapter._db.execute("PRAGMA busy_timeout") as cur:
            busy_timeout = (await cur.fetchone())[0]
        async with sqlite_adapter._db.execute("PRAGMA synchronous") as cur:
            synchronous = (await cur.fetchone())[0]
        assert int(busy_timeout) >= 15000
        assert int(synchronous) == 1  # NORMAL

        auto_repo = AutomationRepository(db_proxy)
        run_repo = AutomationRunRepository(db_proxy)
        code_repo = CodingTaskRepository(db_proxy)
        audit_db_path = str(tmp_path / "storm_audit.db")
        audit_repo = AuditRepository(db_path=audit_db_path)

        auto_doc = await auto_repo.create_automation({"name": "Storm", "prompt": "p", "enabled": True})
        aid = str(auto_doc.get("_id") or auto_doc.get("id"))
        task_doc = await code_repo.create_task({"title": "Storm Task", "status": "running"})
        tid = task_doc["id"]

        n_meta = 25
        n_perm = 15

        async def _hammer_meta(i: int) -> None:
            await auto_repo.record_run_metadata(
                aid,
                status="completed",
                last_run_at=f"2026-01-01T00:00:{i:02d}+00:00",
                next_run_at=None,
                increment_count=True,
            )

        async def _hammer_runs(i: int) -> None:
            rd = await run_repo.create_run({"automation_id": aid, "status": "running", "seq": i})
            rid = str(rd.get("_id") or rd.get("id"))
            await run_repo.update_run(rid, {"status": "completed"})

        async def _hammer_code_events(i: int) -> None:
            await code_repo.append_event(tid, {"type": "log", "seq": i})

        async def _hammer_perms(i: int) -> None:
            pid = f"perm-{i}"
            await code_repo.upsert_permission(tid, {"id": pid, "permission": "bash"})
            await code_repo.resolve_permission(tid, pid, "allow")

        async def _hammer_audit_sync(i: int) -> None:
            await asyncio.to_thread(
                audit_service.audit_log_sync,
                "storm.sync",
                resource_type="test",
                resource_id=f"s-{i}",
                repo=audit_repo,
            )

        async def _hammer_audit_async(i: int) -> None:
            await audit_service.audit_log(
                "storm.async",
                resource_type="test",
                resource_id=f"a-{i}",
                repo=audit_repo,
            )

        async def _hammer_audit_reads() -> None:
            for _ in range(10):
                await asyncio.to_thread(audit_repo.query_sync, page=1, page_size=20)
                await asyncio.to_thread(audit_repo.summary_counts_sync)

        jobs = (
            [_hammer_meta(i) for i in range(n_meta)]
            + [_hammer_runs(i) for i in range(15)]
            + [_hammer_code_events(i) for i in range(20)]
            + [_hammer_perms(i) for i in range(n_perm)]
            + [_hammer_audit_sync(i) for i in range(15)]
            + [_hammer_audit_async(i) for i in range(15)]
            + [_hammer_audit_reads(), _hammer_audit_reads()]
        )
        await asyncio.gather(*jobs)

        final_auto = await auto_repo.get_by_id(aid)
        assert int(final_auto["run_count"]) == n_meta

        runs = await run_repo.list_runs(automation_id=aid, limit=50)
        assert len(runs) == 15
        assert all(r["status"] == "completed" for r in runs)

        final_task = await code_repo.get_by_id(tid)
        assert len(final_task["events"]) == 20
        assert len(final_task["permission_history"]) == n_perm
        assert {p["id"] for p in final_task["permission_history"]} == {
            f"perm-{i}" for i in range(n_perm)
        }

        summary = audit_repo.summary_counts_sync()
        assert summary["total"] == 30

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 10. Deep features: RAG, DLP, Airplane Lock, policy, cron, folder, API smoke
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deep_automation_features_rag_dlp_airplane_cron_folder_policies(
    db_proxy, tmp_path: Path, monkeypatch
):
    async def _body() -> None:
        import database

        svc = AutomationService(db_proxy)

        # --- RAG Local Docs grounding ---
        kb = await KnowledgeBaseRepository(db_proxy).create({"name": "Exec KB"})
        kb_id = str(kb.get("_id") or kb.get("id"))
        doc = await DocumentRepository(db_proxy).create({
            "kb_id": kb_id,
            "filename": "quarterly_report.md",
            "status": "ready",
        })
        doc_id = str(doc.get("_id") or doc.get("id"))
        await ChunkRepository(db_proxy).create({
            "kb_id": kb_id,
            "doc_id": doc_id,
            "doc_filename": "quarterly_report.md",
            "chunk_index": 0,
            "page": 2,
            "text": "Revenue grew 42% in Q4.",
            "embedding": [1.0, 0.0, 0.0, 0.0],
        })

        captured_prompts: List[str] = []

        async def _rag_dlp_stream(model_id, messages, **kwargs):
            captured_prompts.append(messages[-1]["content"])
            yield {
                "type": "dlp_redacted",
                "summary": {
                    "total_redactions": 2,
                    "categories": ["api_keys", "emails"],
                },
            }
            yield {"type": "delta", "content": "Grounded summary"}
            yield _done_event()

        rag_auto = await svc.create_automation({
            "name": "RAG Brief",
            "prompt": "Summarize Q4 revenue",
            "model_id": "openai:gpt-4o",
            "knowledge_base_id": kb_id,
            "trigger_type": "manual",
            "enabled": True,
        })
        with patch("services.rag_service.embedding_service.embed", return_value=[1.0, 0.0, 0.0, 0.0]), \
             patch("services.automation_service.stream_chat", side_effect=_rag_dlp_stream):
            rag_run = await svc.run_automation(rag_auto["id"])

        assert rag_run["status"] == "completed"
        assert "Revenue grew 42% in Q4." in captured_prompts[-1]
        assert rag_run["citations"][0]["source"] == "quarterly_report.md"
        assert rag_run["dlp_redactions"] == 2
        assert set(rag_run["dlp_categories"]) == {"api_keys", "emails"}

        # --- Airplane Lock blocks cloud while allowing local in same tick ---
        past = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        cloud_air = await svc.create_automation({
            "name": "Cloud Airplane",
            "prompt": "Try cloud",
            "model_id": "openai:gpt-4o",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "enabled": True,
        })
        local_air = await svc.create_automation({
            "name": "Local Airplane",
            "prompt": "Try local",
            "model_id": "local:qwen3.5-9b",
            "trigger_type": "interval",
            "interval_minutes": 10,
            "enabled": True,
        })
        await svc.repo.update_automation(cloud_air["id"], {"next_run_at": past})
        await svc.repo.update_automation(local_air["id"], {"next_run_at": past})

        async def _fake_local_stream(*args, **kwargs):
            yield {"type": "delta", "content": "Local ok"}
            yield _done_event()

        net_guard._AIRPLANE_LOCK = True
        try:
            air_sched = AutomationScheduler(db_proxy, tick_seconds=60)
            with patch(
                "services.cloud_provider_service.CloudProviderService.get_credentials",
                new=AsyncMock(return_value={"api_key": "sk-fake"}),
            ), patch("services.model_dispatcher._local_stream", side_effect=_fake_local_stream):
                fired_air = await air_sched.tick_once(wait=True)
            assert set(fired_air) == {cloud_air["id"], local_air["id"]}
        finally:
            net_guard._AIRPLANE_LOCK = False

        c_air_runs = await svc.list_runs(automation_id=cloud_air["id"])
        l_air_runs = await svc.list_runs(automation_id=local_air["id"])
        assert c_air_runs[0]["status"] == "failed"
        assert "Airplane Lock" in (c_air_runs[0]["error_message"] or "")
        assert l_air_runs[0]["status"] == "completed"
        assert "Local ok" in l_air_runs[0]["output_text"]

        # --- Policy hot-toggle ---
        await svc.repo.update_automation(local_air["id"], {"next_run_at": past})
        monkeypatch.setenv("VESPER_ALLOW_AUTOMATIONS", "false")
        assert await AutomationScheduler(db_proxy).tick_once(wait=True) == []

        monkeypatch.setenv("VESPER_ALLOW_AUTOMATIONS", "true")
        monkeypatch.setenv("VESPER_ALLOW_CODE_AGENT", "false")
        repo = _init_temp_git_repo(tmp_path / "repo_pol")
        code_pol_auto = await svc.create_automation({
            "name": "Code Blocked",
            "prompt": "edit",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "target_type": "code_task",
            "code_task_config": {
                "workspace_root": str(repo),
                "team": {"orchestrator_model_id": "openai:gpt-4o", "orchestration_mode": "delegated"},
            },
            "enabled": True,
        })
        with pytest.raises(PermissionError):
            await svc.run_automation(code_pol_auto["id"])
        pol_runs = await svc.list_runs(automation_id=code_pol_auto["id"])
        assert pol_runs[0]["status"] == "blocked_policy"

        with patch("services.rag_service.embedding_service.embed", return_value=[1.0, 0.0, 0.0, 0.0]), \
             patch("services.automation_service.stream_chat", side_effect=_rag_dlp_stream):
            ok_pol = await svc.run_automation(rag_auto["id"])
        assert ok_pol["status"] == "completed"
        monkeypatch.delenv("VESPER_ALLOW_CODE_AGENT", raising=False)
        # Clear local_air's overdue schedule so later ticks only test no_catchup/folder_watch.
        await svc.repo.update_automation(local_air["id"], {"enabled": False})

        # --- Cron & misfire_catchup=False edge cases ---
        no_catchup = await svc.create_automation({
            "name": "No Catchup",
            "prompt": "skip me",
            "model_id": "openai:gpt-4o",
            "trigger_type": "cron",
            "cron_expression": "*/10 * * * *",
            "misfire_catchup": False,
            "enabled": True,
        })
        overdue = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        await svc.repo.update_automation(no_catchup["id"], {"next_run_at": overdue})
        now = datetime.now(timezone.utc)
        assert await AutomationScheduler(db_proxy).tick_once(now=now, wait=True) == []
        refreshed_nc = await svc.get_automation(no_catchup["id"])
        adv_dt = datetime.fromisoformat(refreshed_nc["next_run_at"].replace("Z", "+00:00"))
        assert adv_dt > now

        with pytest.raises(ValueError):
            await svc.update_automation(no_catchup["id"], {"cron_expression": "invalid cron"})

        # --- Folder watch edge cases ---
        fw_dir = tmp_path / "fw_edge"
        fw_dir.mkdir()
        fw_auto = await svc.create_automation({
            "name": "FW Edge",
            "prompt": "{folder_changes}",
            "model_id": "openai:gpt-4o",
            "trigger_type": "folder_watch",
            "watch_folder_path": str(fw_dir),
            "enabled": True,
        })
        fw_sched = AutomationScheduler(db_proxy, tick_seconds=60)
        with patch("services.automation_service.stream_chat", side_effect=_rag_dlp_stream):
            assert await fw_sched.tick_once(wait=True) == []
            # Ignored paths
            (fw_dir / ".env").write_text("SECRET=1", encoding="utf-8")
            (fw_dir / ".git").mkdir()
            (fw_dir / ".git" / "HEAD").write_text("ref", encoding="utf-8")
            (fw_dir / "node_modules" / "pkg").mkdir(parents=True)
            (fw_dir / "node_modules" / "pkg" / "index.js").write_text("x", encoding="utf-8")
            (fw_dir / "a" / "b" / "c").mkdir(parents=True)
            (fw_dir / "a" / "b" / "c" / "deep.txt").write_text("depth3", encoding="utf-8")
            assert await fw_sched.tick_once(wait=True) == []

            # Depth-2 file triggers once
            target_d2 = fw_dir / "a" / "b" / "note.txt"
            target_d2.write_text("depth2", encoding="utf-8")
            assert await fw_sched.tick_once(wait=True) == [fw_auto["id"]]
            assert await fw_sched.tick_once(wait=True) == []

            # mtime bump triggers once
            st = target_d2.stat()
            os.utime(target_d2, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
            assert await fw_sched.tick_once(wait=True) == [fw_auto["id"]]
            assert await fw_sched.tick_once(wait=True) == []

        # --- Trusted atomic markdown write & timeout cleanup ---
        md_out = tmp_path / "trusted_out.md"
        trusted_auto = await svc.create_automation({
            "name": "Trusted MD",
            "prompt": "write md",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "execution_policy": "trusted",
            "output_save_path": str(md_out),
            "enabled": True,
        })
        with patch("services.automation_service.stream_chat", side_effect=_rag_dlp_stream):
            tr = await svc.run_automation(trusted_auto["id"])
        assert tr["status"] == "completed"
        assert tr["artifact_written"] is True
        assert md_out.read_text(encoding="utf-8") == "Grounded summary"
        assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]

        hung_auto = await svc.create_automation({
            "name": "Timeout Auto",
            "prompt": "hang",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "enabled": True,
        })
        await svc.repo.update_automation(hung_auto["id"], {"timeout_seconds": 0.15})

        async def _slow_timeout_stream(*args, **kwargs):
            await asyncio.sleep(5.0)
            yield _done_event()

        with patch("services.automation_service.stream_chat", side_effect=_slow_timeout_stream):
            t_run = await svc.run_automation(hung_auto["id"])
        assert t_run["status"] == "failed"
        assert hung_auto["id"] not in automation_service._ACTIVE_AUTOMATION_IDS

        # --- REST API smoke ---
        mini_app = FastAPI()
        mini_app.include_router(automations_router.router)
        api_sched = AutomationScheduler(db_proxy, tick_seconds=60, max_concurrent_runs=4)
        mini_app.state.automation_scheduler = api_sched

        async def _get_db():
            return db_proxy

        mini_app.dependency_overrides[automations_router.get_db] = _get_db
        mini_app.dependency_overrides[database.get_db] = _get_db
        client = TestClient(mini_app)

        assert client.get("/api/v1/automations").status_code == 200
        s_resp = client.get("/api/v1/automations/scheduler-status")
        assert s_resp.status_code == 200
        s_body = s_resp.json()
        for key in ("in_flight_count", "active_task_ids", "max_concurrent_runs", "pending_approvals"):
            assert key in s_body

        api_auto = await svc.create_automation({
            "name": "API Approve",
            "prompt": "api run",
            "model_id": "openai:gpt-4o",
            "trigger_type": "manual",
            "execution_policy": "ask_approval",
            "output_save_path": str(tmp_path / "api_out.md"),
            "enabled": True,
        })
        with patch("services.automation_service.stream_chat", side_effect=_rag_dlp_stream):
            r_run_1 = client.post(f"/api/v1/automations/{api_auto['id']}/run", json={"dry_run": False})
            assert r_run_1.status_code == 200
            run_id_1 = r_run_1.json()["id"]
            r_app = client.post(f"/api/v1/automations/runs/{run_id_1}/approve", json={"note": "ok"})
            assert r_app.status_code == 200
            assert r_app.json()["status"] == "approved"

            r_run_2 = client.post(f"/api/v1/automations/{api_auto['id']}/run", json={"dry_run": False})
            assert r_run_2.status_code == 200
            run_id_2 = r_run_2.json()["id"]
            r_rej = client.post(f"/api/v1/automations/runs/{run_id_2}/reject", json={"note": "no"})
            assert r_rej.status_code == 200
            assert r_rej.json()["status"] == "rejected"

        # --- Forbidden system path check (kept last so all prior checks run) ---
        with pytest.raises(ValueError, match="Refusing to write"):
            safe_write_markdown("/etc/vesper-evil.md", "evil")

    await asyncio.wait_for(_body(), timeout=10.0)


# ---------------------------------------------------------------------------
# 11. app.py shutdown ordering & startup orphan reconciliation contract
# ---------------------------------------------------------------------------


def test_app_shutdown_order_and_orphan_reset_source_contract():
    app_py = Path(__file__).resolve().parent.parent / "app.py"
    source = app_py.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_py))

    funcs = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "startup_event" in funcs
    assert "shutdown_event" in funcs

    lines = source.splitlines()

    def _func_body(name: str) -> str:
        node = funcs[name]
        return "\n".join(lines[node.lineno - 1 : node.end_lineno])

    shutdown_src = _func_body("shutdown_event")
    close_db_idx = shutdown_src.index("close_database_adapter()")
    for marker in (
        "automation_scheduler",
        "personal_docs_scheduler",
        "stop_scheduler_adapter",
        "shutdown_active_tasks",
        "opencode_runtime_manager.stop_all",
        "local_model_service.unload_model",
    ):
        marker_idx = shutdown_src.index(marker)
        assert marker_idx < close_db_idx, (
            f"{marker!r} must run before close_database_adapter() in shutdown_event()"
        )

    startup_src = _func_body("startup_event")
    assert "automation_runs" in startup_src
    assert "code_tasks" in startup_src
    assert "Interrupted by backend restart" in startup_src
