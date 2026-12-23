"""
Tests for internal `/v1` ephemeral auth, cloud streaming tool-call forwarding
(OpenAI, Anthropic, Google), `openai_compat` tool_call accumulation/streaming,
and DLP redaction inside tool messages and assistant tool_call arguments.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List
from unittest.mock import patch

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from routers import openai_compat
from services import dlp_service
from services.anthropic_direct_service import AnthropicDirectService
from services.google_direct_service import GoogleDirectService
from services.internal_v1_auth import (
    get_internal_v1_token,
    is_valid_internal_v1_token,
)
from services.openai_direct_service import OpenAIDirectService


SAMPLE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }
]


class _FakeStreamResp:
    def __init__(self, status_code: int, lines: List[str], err: bytes = b""):
        self.status_code = status_code
        self._lines = lines
        self._err = err

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aread(self) -> bytes:
        return self._err

    async def aiter_lines(self) -> AsyncIterator[str]:
        for line in self._lines:
            yield line


class _FakeAsyncClient:
    def __init__(self, lines: List[str]):
        self._lines = lines
        self.requests: List[Dict[str, Any]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def stream(self, method: str, url: str, headers=None, params=None, json=None):
        self.requests.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers or {}),
                "params": dict(params or {}),
                "json": copy.deepcopy(json),
            }
        )
        return _FakeStreamResp(200, self._lines)


def _parse_sse_events(chunks: List[str]) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for raw in chunks:
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            events.append(json.loads(payload))
    return events


# ---------------------------------------------------------------------------
# Internal ephemeral token & _require_v1_access
# ---------------------------------------------------------------------------


def test_internal_v1_token_validation():
    token = get_internal_v1_token()
    assert isinstance(token, str)
    assert token.startswith("vsp_int_")
    assert len(token) > len("vsp_int_")

    assert is_valid_internal_v1_token(token) is True
    assert is_valid_internal_v1_token(token + "x") is False
    assert is_valid_internal_v1_token("wrong-token") is False
    assert is_valid_internal_v1_token("") is False
    assert is_valid_internal_v1_token(None) is False


def test_require_v1_access_allows_internal_and_blocks_external_when_disabled():
    internal_req = SimpleNamespace(state=SimpleNamespace(vesper_internal_client=True))
    external_req = SimpleNamespace(state=SimpleNamespace(vesper_internal_client=False))
    unset_req = SimpleNamespace(state=SimpleNamespace())

    with patch("routers.local_models.is_local_server_enabled", return_value=False):
        # Internal client bypasses the disabled local-server toggle.
        openai_compat._require_v1_access(internal_req)

        # External callers are rejected with HTTP 503.
        for req in (external_req, unset_req):
            with pytest.raises(HTTPException) as exc_info:
                openai_compat._require_v1_access(req)
            assert exc_info.value.status_code == 503


def test_v1_router_access_gate_with_internal_token_middleware(db_proxy, monkeypatch):
    import database

    mini_app = FastAPI()

    @mini_app.middleware("http")
    async def _internal_auth(request: Request, call_next):
        auth = request.headers.get("Authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        request.state.vesper_internal_client = is_valid_internal_v1_token(bearer)
        return await call_next(request)

    mini_app.include_router(openai_compat.router)

    async def _get_db():
        return db_proxy

    mini_app.dependency_overrides[openai_compat.get_database] = _get_db
    mini_app.dependency_overrides[database.get_database] = _get_db
    mini_app.dependency_overrides[database.get_db] = _get_db

    client = TestClient(mini_app)
    token = get_internal_v1_token()

    with patch("routers.local_models.is_local_server_enabled", return_value=False), \
         patch("services.model_manager.model_manager.list_installed", return_value=[]), \
         patch("services.model_manager.model_manager.is_installed", return_value=False), \
         patch("services.cloud_provider_service.CloudProviderService.get_credentials", return_value=None), \
         patch("services.ollama_direct_service.OllamaDirectService.list_models", return_value=[]):
        r_ext = client.get("/v1/models")
        assert r_ext.status_code == 503

        r_bad = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
        assert r_bad.status_code == 503

        r_int = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
        assert r_int.status_code == 200
        assert r_int.json()["object"] == "list"


def test_v1_router_override_survives_polluted_database_globals(db_proxy, monkeypatch):
    import database

    async def _broken_db():
        raise AssertionError("polluted database dependency should not be called")

    # Simulate test_app teardown leaving stale/monkeypatched database.get_database/get_db
    monkeypatch.setattr(database, "get_database", _broken_db)
    monkeypatch.setattr(database, "get_db", _broken_db)

    mini_app = FastAPI()

    @mini_app.middleware("http")
    async def _internal_auth(request: Request, call_next):
        auth = request.headers.get("Authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        request.state.vesper_internal_client = is_valid_internal_v1_token(bearer)
        return await call_next(request)

    mini_app.include_router(openai_compat.router)

    async def _get_db():
        return db_proxy

    mini_app.dependency_overrides[openai_compat.get_database] = _get_db
    mini_app.dependency_overrides[database.get_database] = _get_db
    mini_app.dependency_overrides[database.get_db] = _get_db

    client = TestClient(mini_app)
    token = get_internal_v1_token()

    with patch("routers.local_models.is_local_server_enabled", return_value=False), \
         patch("services.model_manager.model_manager.list_installed", return_value=[]), \
         patch("services.model_manager.model_manager.is_installed", return_value=False), \
         patch("services.cloud_provider_service.CloudProviderService.get_credentials", return_value=None), \
         patch("services.ollama_direct_service.OllamaDirectService.list_models", return_value=[]):
        r_int = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
        assert r_int.status_code == 200
        assert r_int.json()["object"] == "list"


# ---------------------------------------------------------------------------
# Cloud stream_chat tool forwarding (OpenAI, Anthropic, Google)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_stream_chat_forwards_tools_and_yields_tool_calls(monkeypatch):
    lines = [
        "data: " + json.dumps({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_oa_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"pa'},
                    }]
                },
                "finish_reason": None,
            }]
        }),
        "data: " + json.dumps({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {"arguments": 'th": "README.md"}'},
                    }]
                },
                "finish_reason": "tool_calls",
            }]
        }),
        "data: " + json.dumps({
            "choices": [],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8},
        }),
        "data: [DONE]",
    ]
    fake_client = _FakeAsyncClient(lines)
    monkeypatch.setattr(
        "services.openai_direct_service.httpx.AsyncClient",
        lambda *a, **kw: fake_client,
    )

    messages = [
        {"role": "user", "content": "Open README.md"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_prev",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "call_prev", "name": "read_file", "content": "ok"},
    ]

    events = [
        ev async for ev in OpenAIDirectService().stream_chat(
            messages,
            model_id="openai:gpt-4o",
            api_key="sk-test",
            tools=SAMPLE_TOOLS,
            tool_choice="required",
        )
    ]

    sent = fake_client.requests[0]["json"]
    assert sent["model"] == "gpt-4o"
    assert sent["tools"] == SAMPLE_TOOLS
    assert sent["tool_choice"] == "required"
    assert sent["messages"][1]["tool_calls"][0]["id"] == "call_prev"
    assert sent["messages"][2]["tool_call_id"] == "call_prev"
    assert sent["messages"][2]["name"] == "read_file"

    tc_events = [e for e in events if e["type"] == "tool_calls"]
    assert len(tc_events) == 2
    assert tc_events[0]["tool_calls"][0]["id"] == "call_oa_1"
    assert tc_events[0]["tool_calls"][0]["function"]["name"] == "read_file"
    assert tc_events[1]["tool_calls"][0]["function"]["arguments"] == 'th": "README.md"}'
    assert events[-1] == {
        "type": "done",
        "finish_reason": "tool_calls",
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
    }


@pytest.mark.asyncio
async def test_anthropic_stream_chat_forwards_tools_and_yields_tool_calls(monkeypatch):
    lines = [
        "event: message_start",
        "data: " + json.dumps({
            "type": "message_start",
            "message": {"usage": {"input_tokens": 15}},
        }),
        "event: content_block_start",
        "data: " + json.dumps({
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_123",
                "name": "read_file",
                "input": {},
            },
        }),
        "event: content_block_delta",
        "data: " + json.dumps({
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"path": "app.py"}'},
        }),
        "event: content_block_stop",
        "data: " + json.dumps({"type": "content_block_stop", "index": 1}),
        "event: message_delta",
        "data: " + json.dumps({
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 11},
        }),
        "event: message_stop",
        "data: " + json.dumps({"type": "message_stop"}),
    ]
    fake_client = _FakeAsyncClient(lines)
    monkeypatch.setattr(
        "services.anthropic_direct_service.httpx.AsyncClient",
        lambda *a, **kw: fake_client,
    )

    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Read app.py"},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [{
                "id": "toolu_prev",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "prev.py"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "toolu_prev", "content": "print(1)"},
    ]

    events = [
        ev async for ev in AnthropicDirectService().stream_chat(
            messages,
            model_id="anthropic:claude-sonnet-4-20250514",
            api_key="sk-ant-test",
            tools=SAMPLE_TOOLS,
            tool_choice={"type": "function", "function": {"name": "read_file"}},
        )
    ]

    sent = fake_client.requests[0]["json"]
    assert sent["model"] == "claude-sonnet-4-20250514"
    assert sent["system"] == "Be concise."
    assert sent["tools"][0]["name"] == "read_file"
    assert "input_schema" in sent["tools"][0]
    assert sent["tool_choice"] == {"type": "tool", "name": "read_file"}
    assert sent["messages"][1]["content"][1]["type"] == "tool_use"
    assert sent["messages"][2]["content"][0]["type"] == "tool_result"

    tc_events = [e for e in events if e["type"] == "tool_calls"]
    assert tc_events == [
        {
            "type": "tool_calls",
            "tool_calls": [{
                "index": 1,
                "id": "toolu_123",
                "type": "function",
                "function": {"name": "read_file", "arguments": ""},
            }],
        },
        {
            "type": "tool_calls",
            "tool_calls": [{
                "index": 1,
                "function": {"arguments": '{"path": "app.py"}'},
            }],
        },
    ]
    assert events[-1] == {
        "type": "done",
        "finish_reason": "tool_calls",
        "usage": {"prompt_tokens": 15, "completion_tokens": 11, "total_tokens": 26},
    }


@pytest.mark.asyncio
async def test_google_stream_chat_forwards_tools_and_yields_tool_calls(monkeypatch):
    lines = [
        "data: " + json.dumps({
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {
                            "name": "read_file",
                            "args": {"path": "main.py"},
                        }
                    }]
                },
                "finishReason": "STOP",
            }],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 6},
        }),
    ]
    fake_client = _FakeAsyncClient(lines)
    monkeypatch.setattr(
        "services.google_direct_service.httpx.AsyncClient",
        lambda *a, **kw: fake_client,
    )

    messages = [
        {"role": "system", "content": "Helper"},
        {"role": "user", "content": "Inspect main.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_g_prev",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "old.py"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "call_g_prev", "content": "old contents"},
    ]

    events = [
        ev async for ev in GoogleDirectService().stream_chat(
            messages,
            model_id="google:gemini-2.0-flash",
            api_key="AIza-test",
            tools=SAMPLE_TOOLS,
            tool_choice="required",
        )
    ]

    sent = fake_client.requests[0]["json"]
    assert sent["systemInstruction"] == {"parts": [{"text": "Helper"}]}
    decl = sent["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "read_file"
    assert "additionalProperties" not in decl["parameters"]
    assert sent["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}
    assert sent["contents"][1]["parts"][0]["functionCall"]["name"] == "read_file"
    assert sent["contents"][2]["parts"][0]["functionResponse"]["name"] == "read_file"

    tc_events = [e for e in events if e["type"] == "tool_calls"]
    assert len(tc_events) == 1
    tc = tc_events[0]["tool_calls"][0]
    assert tc["index"] == 0
    assert tc["id"].startswith("call_")
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "read_file"
    assert json.loads(tc["function"]["arguments"]) == {"path": "main.py"}
    assert events[-1] == {
        "type": "done",
        "finish_reason": "tool_calls",
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }


# ---------------------------------------------------------------------------
# openai_compat _sync_cloud_chat & _stream_cloud_chat
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sync_cloud_chat_merges_tool_call_deltas_by_index():
    async def _stream() -> AsyncIterator[Dict[str, Any]]:
        yield {
            "type": "tool_calls",
            "tool_calls": [{
                "index": 0,
                "id": "call_0",
                "type": "function",
                "function": {"name": "read_", "arguments": '{"path": '},
            }],
        }
        yield {
            "type": "tool_calls",
            "tool_calls": [{
                "index": 1,
                "function": {"name": "list_dir", "arguments": '{"dir": "."}'},
            }],
        }
        yield {
            "type": "tool_calls",
            "tool_calls": [{
                "index": 0,
                "function": {"name": "file", "arguments": '"README.md"}'},
            }],
        }
        yield {
            "type": "done",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 7},
        }

    with patch("routers.openai_compat._emit_v1_audit"):
        resp = await openai_compat._sync_cloud_chat(
            _stream(),
            "chatcmpl-test",
            "openai:gpt-4o",
            1700000000,
            provider="openai",
        )

    choice = resp["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] is None
    calls = choice["message"]["tool_calls"]
    assert len(calls) == 2

    assert calls[0] == {
        "id": "call_0",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "README.md"}'},
    }
    assert calls[1]["type"] == "function"
    assert calls[1]["id"].startswith("call_")
    assert calls[1]["function"] == {"name": "list_dir", "arguments": '{"dir": "."}'}


@pytest.mark.asyncio
async def test_stream_cloud_chat_emits_delta_tool_calls_chunks():
    async def _stream() -> AsyncIterator[Dict[str, Any]]:
        yield {"type": "delta", "content": "Working"}
        yield {
            "type": "tool_calls",
            "tool_calls": [{
                "index": 0,
                "id": "call_s1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "x.py"}'},
            }],
        }
        yield {
            "type": "done",
            "finish_reason": "tool_calls",
            "usage": {"prompt_tokens": 8, "completion_tokens": 4},
        }

    with patch("routers.openai_compat._emit_v1_audit"):
        raw_chunks = [
            chunk
            async for chunk in openai_compat._stream_cloud_chat(
                _stream(),
                "chatcmpl-stream",
                "anthropic:claude-sonnet-4-20250514",
                1700000001,
                provider="anthropic",
            )
        ]

    assert raw_chunks[-1] == "data: [DONE]\n\n"
    events = _parse_sse_events(raw_chunks)
    assert events[0]["choices"][0]["delta"] == {"content": "Working"}
    assert events[1]["choices"][0]["delta"]["tool_calls"][0]["id"] == "call_s1"
    assert events[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "read_file"
    assert events[2]["choices"][0]["finish_reason"] == "tool_calls"


# ---------------------------------------------------------------------------
# DLP redaction inside tool messages & assistant tool_calls arguments
# ---------------------------------------------------------------------------


def test_redact_messages_including_tools_does_not_mutate_input():
    openai_secret = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
    anthropic_secret = "sk-ant-api03-" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4"
    email = "alice@example.com"

    original = [
        {"role": "user", "content": "Run config check"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "write_env",
                        "arguments": json.dumps({"token": anthropic_secret}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "write_env",
            "content": f"Found {openai_secret} belonging to {email}",
        },
    ]
    snapshot = copy.deepcopy(original)

    policy = {"enabled": True, "categories": {"api_keys": True, "emails": True}}
    redacted, summary = openai_compat._redact_messages_including_tools(
        original, dlp_service, policy
    )

    # Original list and nested dicts remain untouched.
    assert original == snapshot

    # Assistant tool_calls arguments redacted.
    redacted_args = redacted[1]["tool_calls"][0]["function"]["arguments"]
    assert anthropic_secret not in redacted_args
    assert "[REDACTED:" in redacted_args

    # Tool role content redacted.
    redacted_tool_content = redacted[2]["content"]
    assert openai_secret not in redacted_tool_content
    assert email not in redacted_tool_content
    assert "[REDACTED:" in redacted_tool_content

    assert summary["total_redactions"] >= 3
    assert summary["total"] == summary["total_redactions"]
    assert "api_keys" in summary["categories"]
    assert "emails" in summary["categories"]
