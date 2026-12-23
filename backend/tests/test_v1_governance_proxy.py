"""
Tests for `/v1` governance proxy hooks (Airplane Lock, DLP redaction, audit log,
and recent request inspector recording).
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import AsyncIterator
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


async def _fake_cloud_stream(tokens: list[str]) -> AsyncIterator[dict]:
    for tok in tokens:
        yield {"type": "delta", "content": tok}
    yield {
        "type": "done",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 12, "completion_tokens": len(tokens)},
    }


@pytest.fixture
def client_with_anthropic(db_proxy):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import database
    from database import get_db, get_database
    from routers.openai_compat import router as openai_compat_router

    async def _seed():
        await db_proxy["cloud_providers"].insert_one({
            "_id": "gov-ant-1",
            "provider_type": "anthropic",
            "display_name": "Anthropic Test",
            "config": {"api_key": "sk-ant-dummy-config-key"},
            "connected": True,
        })

    asyncio.get_event_loop().run_until_complete(_seed())

    mini_app = FastAPI()
    mini_app.include_router(openai_compat_router)

    async def _get_db():
        return db_proxy

    mini_app.dependency_overrides[get_db] = _get_db
    mini_app.dependency_overrides[get_database] = _get_db
    database._async_db = db_proxy
    mini_app.state.db = db_proxy

    yield TestClient(mini_app)

    database._async_db = None
    mini_app.dependency_overrides.clear()


def test_v1_cloud_blocked_when_airplane_lock_active(client_with_anthropic):
    from services import net_guard

    prev = net_guard._AIRPLANE_LOCK
    net_guard._AIRPLANE_LOCK = True
    try:
        resp = client_with_anthropic.post(
            "/v1/chat/completions",
            json={
                "model": "anthropic:claude-sonnet-4-20250514",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            },
        )
        assert resp.status_code == 403
        assert "Airplane Lock" in resp.json()["detail"] or "egress" in resp.json()["detail"].lower()
    finally:
        net_guard._AIRPLANE_LOCK = prev


def test_v1_cloud_redacts_secrets_emits_audit_and_records_inspector(client_with_anthropic):
    from routers.openai_compat import _RECENT_V1_REQUESTS, get_recent_v1_requests
    from services import net_guard

    _RECENT_V1_REQUESTS.clear()
    captured_messages = {}
    audit_calls = []
    secret_key = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"

    async def _fake_iter(messages, api_key, **kwargs):
        captured_messages["messages"] = messages
        async for ev in _fake_cloud_stream(["ok"]):
            yield ev

    def _capture_audit(action, **kwargs):
        audit_calls.append((str(action), kwargs))

    mock_svc = MagicMock()
    mock_svc.stream_chat = _fake_iter

    prev = net_guard._AIRPLANE_LOCK
    net_guard._AIRPLANE_LOCK = False
    try:
        with patch("services.anthropic_direct_service.AnthropicDirectService", return_value=mock_svc), \
             patch("services.audit_service.audit_log_sync", side_effect=_capture_audit):
            resp = client_with_anthropic.post(
                "/v1/chat/completions",
                headers={"X-Vesper-Client": "opencode-test"},
                json={
                    "model": "anthropic:claude-sonnet-4-20250514",
                    "messages": [{"role": "user", "content": f"Use key {secret_key} and email me at alice@example.com"}],
                    "stream": False,
                },
            )
    finally:
        net_guard._AIRPLANE_LOCK = prev

    assert resp.status_code == 200
    assert int(resp.headers["X-Vesper-DLP-Redactions"]) >= 2

    forwarded = captured_messages["messages"][0]["content"]
    assert secret_key not in forwarded
    assert "alice@example.com" not in forwarded
    assert "[REDACTED:" in forwarded

    # Audit events emitted without leaking raw secret
    actions = [a for a, _ in audit_calls]
    assert any("dlp.redacted" in a or "DLP_REDACTED" in a for a in actions)
    assert any("v1.completion.served" in a or "V1_COMPLETION_SERVED" in a for a in actions)
    assert secret_key not in str(audit_calls)

    recent = get_recent_v1_requests()
    assert len(recent) >= 1
    assert recent[0]["provider"] == "anthropic"
    assert recent[0]["dlp_redactions"] >= 2
