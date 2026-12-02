"""Tests for OpenAI /v1 tools, tool_calls, GBNF grammar forwarding, telemetry, and Bearer auth."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List
from unittest.mock import AsyncMock, patch

import pytest


@pytest.fixture
def isolated_dev_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("VESPER_DEVELOPER_SETTINGS_PATH", str(tmp_path / "developer_settings.json"))
    monkeypatch.delenv("CONTEXTUAI_SIDECAR_TOKEN", raising=False)
    yield tmp_path


_SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def test_sync_chat_forwards_tools_without_conflicting_grammar_and_falls_back_to_gbnf(
    test_app, isolated_dev_settings
):
    from services.local_model_service import LocalModelService

    # Guardrail: _build_chat_payload must never emit both tools and grammar
    payload = LocalModelService._build_chat_payload(
        "qwen2.5-coder-7b",
        [{"role": "user", "content": "hi"}],
        stream=False,
        max_tokens=128,
        temperature=0.1,
        top_p=1.0,
        tools=_SAMPLE_TOOLS,
        tool_choice="required",
        grammar="root ::= object",
    )
    assert "tools" in payload
    assert "grammar" not in payload

    calls: List[Dict[str, Any]] = []

    async def _fake_chat_completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            # First call uses native tools (no grammar alongside tools), returns plain text
            return {
                "id": "cmpl-local",
                "object": "chat.completion",
                "created": 1,
                "model": "qwen2.5-coder-7b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Let me check."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            }
        # Second call is GBNF fallback (tools=None, grammar=...)
        return {
            "id": "cmpl-local-retry",
            "object": "chat.completion",
            "created": 2,
            "model": "qwen2.5-coder-7b",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": '{"tool": "get_weather", "arguments": {"city": "Boston"}}',
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 10},
        }

    with patch(
        "routers.openai_compat._resolve_model_and_load",
        new=AsyncMock(return_value=({"id": "qwen2.5-coder-7b"}, {"model_metadata": {"runtime": "llama-server"}})),
    ), patch(
        "services.local_model_service.local_model_service.chat_completion",
        side_effect=_fake_chat_completion,
    ):
        resp = test_app.post(
            "/v1/chat/completions",
            json={
                "model": "qwen2.5-coder-7b",
                "messages": [
                    {"role": "user", "content": "Weather in Boston?"},
                ],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": "required",
                "stop": ["END"],
                "frequency_penalty": 0.2,
                "presence_penalty": 0.1,
                "response_format": {"type": "json_object"},
                "stream": False,
            },
        )

    assert resp.status_code == 200, resp.text
    assert len(calls) == 2
    assert calls[0]["tools"] == _SAMPLE_TOOLS
    assert calls[0]["tool_choice"] == "required"
    assert calls[0]["grammar"] is None
    assert calls[0]["stop"] == ["END"]
    assert calls[0]["frequency_penalty"] == 0.2
    assert calls[0]["presence_penalty"] == 0.1
    assert calls[0]["response_format"] == {"type": "json_object"}

    assert calls[1].get("tools") is None
    assert calls[1]["grammar"] is not None
    assert "get_weather" in calls[1]["grammar"]

    body = resp.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert len(choice["message"]["tool_calls"]) == 1
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Boston"}


def test_sync_chat_auto_passes_tools_without_forced_grammar_and_repairs_tool_call_tag(
    test_app, isolated_dev_settings
):
    captured: Dict[str, Any] = {}

    async def _fake_chat_completion(**kwargs):
        captured.update(kwargs)
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "get_weather", "arguments": {"city": "Seattle"}}</tool_call>',
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 9},
        }

    with patch(
        "routers.openai_compat._resolve_model_and_load",
        new=AsyncMock(return_value=({"id": "qwen2.5-coder-7b"}, {"model_metadata": {"runtime": "llama-server"}})),
    ), patch(
        "services.local_model_service.local_model_service.chat_completion",
        side_effect=_fake_chat_completion,
    ):
        resp = test_app.post(
            "/v1/chat/completions",
            json={
                "model": "qwen2.5-coder-7b",
                "messages": [
                    {"role": "user", "content": "Weather?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_prev",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_prev", "name": "get_weather", "content": "sunny"},
                ],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": "auto",
                "parallel_tool_calls": True,
                "stream": False,
            },
        )

    assert resp.status_code == 200, resp.text
    assert captured["grammar"] is None
    assert captured["messages"][1]["tool_calls"][0]["id"] == "call_prev"
    assert captured["messages"][2]["tool_call_id"] == "call_prev"

    body = resp.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"


def test_stream_chat_emits_native_and_fallback_tool_calls(test_app, isolated_dev_settings):
    async def _native_stream(**kwargs) -> AsyncIterator[Dict[str, Any]]:
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

    with patch(
        "routers.openai_compat._resolve_model_and_load",
        new=AsyncMock(return_value=({"id": "qwen2.5-coder-7b"}, {"model_metadata": {"runtime": "llama-server"}})),
    ), patch(
        "services.local_model_service.local_model_service.stream_chat_completion",
        side_effect=_native_stream,
    ):
        resp = test_app.post(
            "/v1/chat/completions",
            json={
                "model": "qwen2.5-coder-7b",
                "messages": [{"role": "user", "content": "NYC weather"}],
                "tools": _SAMPLE_TOOLS,
                "stream": True,
            },
        )

    assert resp.status_code == 200
    assert "data: [DONE]" in resp.text
    assert '"tool_calls"' in resp.text
    assert '"finish_reason": "tool_calls"' in resp.text

    # Fallback streaming when small model emits <tool_call> in delta.content
    async def _fallback_stream(**kwargs) -> AsyncIterator[Dict[str, Any]]:
        yield {"choices": [{"delta": {"content": "<tool_call>"}, "finish_reason": None}]}
        yield {"choices": [{"delta": {"content": '{"name":"get_weather","arguments":{"city":"LA"}}'}, "finish_reason": None}]}
        yield {"choices": [{"delta": {"content": "</tool_call>"}, "finish_reason": "stop"}]}

    with patch(
        "routers.openai_compat._resolve_model_and_load",
        new=AsyncMock(return_value=({"id": "qwen2.5-coder-7b"}, {"model_metadata": {"runtime": "llama-server"}})),
    ), patch(
        "services.local_model_service.local_model_service.stream_chat_completion",
        side_effect=_fallback_stream,
    ):
        resp2 = test_app.post(
            "/v1/chat/completions",
            json={
                "model": "qwen2.5-coder-7b",
                "messages": [{"role": "user", "content": "LA weather"}],
                "tools": _SAMPLE_TOOLS,
                "stream": True,
            },
        )

    assert resp2.status_code == 200
    assert '"tool_calls"' in resp2.text
    assert '"finish_reason": "tool_calls"' in resp2.text
    assert "<tool_call>" not in resp2.text


def test_v1_models_gated_and_telemetry_has_both_tps_fields(test_app, isolated_dev_settings):
    from routers.openai_compat import get_recent_v1_requests, record_v1_request

    record_v1_request("/v1/chat/completions", "qwen2.5-7b", prompt_tokens=10, completion_tokens=20, latency_ms=500)
    latest = get_recent_v1_requests()[0]
    assert "tps" in latest
    assert "tokens_per_second" in latest
    assert latest["tps"] == latest["tokens_per_second"]

    off = test_app.post("/api/v1/local-models/server-config", json={"enabled": False})
    assert off.status_code == 200
    models_blocked = test_app.get("/v1/models")
    assert models_blocked.status_code == 503

    on = test_app.post("/api/v1/local-models/server-config", json={"enabled": True})
    assert on.status_code == 200


def test_optional_v1_bearer_auth_flow(test_app, isolated_dev_settings):
    # Open by default
    with patch("services.ollama_direct_service.OllamaDirectService.list_models", side_effect=Exception("skip")):
        open_resp = test_app.get("/v1/models")
    assert open_resp.status_code == 200

    # Rotate key & enable require_auth
    rot = test_app.post("/api/v1/local-models/server-config/rotate-key")
    assert rot.status_code == 200
    full_key = rot.json()["api_key"]
    assert full_key.startswith("vsp_")
    assert len(full_key) == 36

    cfg_on = test_app.post("/api/v1/local-models/server-config", json={"require_auth": True})
    assert cfg_on.status_code == 200
    cfg_data = cfg_on.json()
    assert cfg_data["require_auth"] is True
    assert cfg_data["has_api_key"] is True
    assert cfg_data["api_key_masked"] != full_key
    assert "api_key" not in cfg_data

    key_get = test_app.get("/api/v1/local-models/server-config/key")
    assert key_get.status_code == 200
    assert key_get.json()["api_key"] == full_key

    # Unauthenticated or wrong Bearer token rejected with 401
    r_missing = test_app.get("/v1/models")
    assert r_missing.status_code == 401
    assert r_missing.json()["error"]["type"] == "authentication_error"

    r_wrong = test_app.get("/v1/models", headers={"Authorization": "Bearer wrong-key"})
    assert r_wrong.status_code == 401

    # Valid Bearer token succeeds
    with patch("services.ollama_direct_service.OllamaDirectService.list_models", side_effect=Exception("skip")):
        r_ok = test_app.get("/v1/models", headers={"Authorization": f"Bearer {full_key}"})
    assert r_ok.status_code == 200

    # Disable require_auth restores open loopback access
    test_app.post("/api/v1/local-models/server-config", json={"require_auth": False})
    with patch("services.ollama_direct_service.OllamaDirectService.list_models", side_effect=Exception("skip")):
        r_open_again = test_app.get("/v1/models")
    assert r_open_again.status_code == 200
