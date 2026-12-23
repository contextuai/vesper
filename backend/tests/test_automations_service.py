"""
Tests for Governed Background Automations service, scheduler, policy gating,
dry-run isolation, approval queue, folder watching, misfire catch-up, and
interactive GPU yielding.
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


async def _mock_stream_chat(model_id, messages, **kwargs):
    yield {"type": "delta", "content": "# Briefing\n"}
    yield {"type": "delta", "content": "All systems nominal."}
    yield {
        "type": "done",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


@pytest.mark.asyncio
async def test_automation_crud_and_invalid_cron_rejected():
    from models.automation_models import AutomationCreate
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AutomationCreate(
            name="Bad Cron",
            prompt="Run",
            trigger_type="cron",
            cron_expression="not-a-cron",
        )

    valid = AutomationCreate(
        name="Good Cron",
        prompt="Run {date}",
        trigger_type="cron",
        cron_expression="0 9 * * 1-5",
    )
    assert valid.cron_expression == "0 9 * * 1-5"


@pytest.mark.asyncio
async def test_policy_disabled_blocks_create_and_run(db_proxy, monkeypatch):
    from services.automation_service import AutomationService

    svc = AutomationService(db_proxy)
    created = await svc.create_automation({
        "name": "Morning Brief",
        "prompt": "Summarize {date}",
        "model_id": "local:qwen3.5-9b",
        "trigger_type": "manual",
        "execution_policy": "read_only",
        "enabled": True,
    })

    monkeypatch.setenv("VESPER_ALLOW_AUTOMATIONS", "false")
    with pytest.raises(PermissionError):
        await svc.create_automation({
            "name": "Blocked",
            "prompt": "Nope",
            "trigger_type": "manual",
        })

    with pytest.raises(PermissionError):
        await svc.run_automation(created["id"])

    runs = await svc.list_runs(automation_id=created["id"])
    assert len(runs) == 1
    assert runs[0]["status"] == "blocked_policy"


@pytest.mark.asyncio
async def test_dry_run_never_writes_and_approval_gates_disk_write(db_proxy, tmp_path: Path):
    from services.automation_service import AutomationService

    target_file = tmp_path / "briefing.md"
    svc = AutomationService(db_proxy)
    created = await svc.create_automation({
        "name": "Approval Brief",
        "prompt": "Draft briefing for {date}",
        "model_id": "local:qwen3.5-9b",
        "trigger_type": "manual",
        "execution_policy": "ask_approval",
        "output_save_path": str(target_file),
        "enabled": True,
    })

    with patch("services.automation_service.stream_chat", side_effect=_mock_stream_chat):
        # 1. Dry-run never writes disk and completes directly
        dry = await svc.run_automation(created["id"], dry_run=True, interactive_wait_seconds=0)
        assert dry["status"] == "completed"
        assert dry["dry_run"] is True
        assert dry["artifact_written"] is False
        assert not target_file.exists()

        # 2. Real run under ask_approval holds output until approved
        pending = await svc.run_automation(created["id"], dry_run=False, interactive_wait_seconds=0)
        assert pending["status"] == "awaiting_approval"
        assert pending["artifact_written"] is False
        assert not target_file.exists()

        # Reject path leaves disk untouched
        rejected = await svc.reject_run(pending["id"], note="Needs edits")
        assert rejected["status"] == "rejected"
        assert rejected["artifact_written"] is False
        assert not target_file.exists()

        # Re-run and approve writes file
        pending2 = await svc.run_automation(created["id"], dry_run=False, interactive_wait_seconds=0)
        approved = await svc.approve_run(pending2["id"], note="LGTM")
        assert approved["status"] == "approved"
        assert approved["artifact_written"] is True
        assert target_file.exists()
        assert "All systems nominal." in target_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_folder_watch_triggers_once_per_file_change(db_proxy, tmp_path: Path):
    from services.automation_service import AutomationScheduler, AutomationService

    watch_dir = tmp_path / "inbox"
    watch_dir.mkdir()
    svc = AutomationService(db_proxy)
    created = await svc.create_automation({
        "name": "Watch Inbox",
        "prompt": "Changed:\n{folder_changes}",
        "model_id": "local:qwen3.5-9b",
        "trigger_type": "folder_watch",
        "watch_folder_path": str(watch_dir),
        "execution_policy": "read_only",
        "enabled": True,
    })

    scheduler = AutomationScheduler(db_proxy, tick_seconds=60)
    with patch("services.automation_service.stream_chat", side_effect=_mock_stream_chat):
        # No changes yet -> no trigger
        assert await scheduler.tick_once() == []

        # Drop new file -> triggers exactly once
        (watch_dir / "contract.txt").write_text("hello", encoding="utf-8")
        fired = await scheduler.tick_once()
        assert fired == [created["id"]]

        # Next tick without further edits -> no duplicate trigger
        assert await scheduler.tick_once() == []

    runs = await svc.list_runs(automation_id=created["id"])
    assert len(runs) == 1
    assert "contract.txt" in runs[0]["folder_changes"]


@pytest.mark.asyncio
async def test_misfire_catchup_coalesces_missed_ticks(db_proxy):
    from services.automation_service import AutomationScheduler, AutomationService

    svc = AutomationService(db_proxy)
    created = await svc.create_automation({
        "name": "Hourly Check",
        "prompt": "Ping {date}",
        "model_id": "local:qwen3.5-9b",
        "trigger_type": "interval",
        "interval_minutes": 60,
        "execution_policy": "read_only",
        "misfire_catchup": True,
        "enabled": True,
    })

    # Simulate laptop asleep for 5 hours
    past = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
    await svc.repo.update_automation(created["id"], {"next_run_at": past})

    scheduler = AutomationScheduler(db_proxy, tick_seconds=60)
    with patch("services.automation_service.stream_chat", side_effect=_mock_stream_chat):
        now = datetime.now(timezone.utc)
        assert await scheduler.tick_once(now=now) == [created["id"]]
        # Immediately ticking again does NOT fire a storm of missed runs
        assert await scheduler.tick_once(now=now + timedelta(seconds=10)) == []

    runs = await svc.list_runs(automation_id=created["id"])
    assert len(runs) == 1
    assert runs[0]["trigger_source"] == "catchup"


@pytest.mark.asyncio
async def test_background_local_run_yields_to_interactive_chat(db_proxy):
    from services.automation_service import AutomationService
    from services.local_model_service import local_model_service

    svc = AutomationService(db_proxy)
    created = await svc.create_automation({
        "name": "Yield Test",
        "prompt": "Quick check",
        "model_id": "local:qwen3.5-9b",
        "trigger_type": "manual",
        "execution_policy": "read_only",
        "enabled": True,
    })

    observed_busy_at_infer = []

    async def _checking_stream(model_id, messages, **kwargs):
        observed_busy_at_infer.append(local_model_service.is_interactive_busy())
        async for ev in _mock_stream_chat(model_id, messages, **kwargs):
            yield ev

    local_model_service.begin_interactive()

    async def _release():
        await asyncio.sleep(0.25)
        local_model_service.end_interactive()

    release_task = asyncio.create_task(_release())
    try:
        with patch("services.automation_service.stream_chat", side_effect=_checking_stream):
            res = await svc.run_automation(
                created["id"], interactive_wait_seconds=2.0
            )
    finally:
        await release_task

    assert res["status"] == "completed"
    assert observed_busy_at_infer == [False]
