"""Tests for grammar-locked local tool loop, circuit breaker, and inline approval gate."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import pytest

from services.local_tool_loop import ToolApprovalManager, run_local_chat_with_tools


@pytest.mark.asyncio
async def test_local_tool_loop_executes_mcp_tool_without_approval():
    call_count = 0

    async def _fake_chat_completion(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "fs__read_file",
                                        "arguments": json.dumps({"path": "README.md"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "README says Vesper is local-first.",
                    }
                }
            ]
        }

    with patch(
        "services.mcp_client.list_tools",
        new=AsyncMock(
            return_value=[
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ]
        ),
    ), patch(
        "services.mcp_client.call_tool",
        new=AsyncMock(
            return_value={"success": True, "tool_name": "read_file", "result": "Vesper is local-first."}
        ),
    ) as mock_call_tool, patch(
        "services.local_model_service.local_model_service.chat_completion",
        side_effect=_fake_chat_completion,
    ):
        events: List[Dict[str, Any]] = []
        async for ev in run_local_chat_with_tools(
            model_id="qwen2.5-coder-7b",
            messages=[{"role": "user", "content": "Read README.md"}],
            mcp_servers=[{"name": "fs", "command": "echo"}],
            require_approval=False,
        ):
            events.append(ev)

    mock_call_tool.assert_awaited_once()
    assert any("tool_result" in ev and ev["tool_result"]["success"] for ev in events)
    assert any(ev.get("chunk") == "README says Vesper is local-first." for ev in events)
    assert events[-1].get("is_final") is True


@pytest.mark.asyncio
async def test_local_tool_loop_gbnf_retry_on_malformed_tool_call():
    turns: List[Dict[str, Any]] = []

    async def _fake_chat_completion(**kwargs):
        turns.append(kwargs)
        idx = len(turns)
        if idx == 1:
            # Malformed <tool_call> that fails JSON parsing
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": "<tool_call>{broken json"}}
                ]
            }
        if idx == 2:
            # Grammar-locked retry returns valid tool call JSON
            assert kwargs.get("grammar") is not None
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"tool": "ping", "arguments": {"host": "localhost"}}',
                        }
                    }
                ]
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": "Pong from localhost."}}]
        }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {
                    "type": "object",
                    "properties": {"host": {"type": "string"}},
                    "required": ["host"],
                },
            },
        }
    ]

    with patch(
        "services.local_model_service.local_model_service.chat_completion",
        side_effect=_fake_chat_completion,
    ):
        events = []
        async for ev in run_local_chat_with_tools(
            model_id="qwen2.5-coder-7b",
            messages=[{"role": "user", "content": "Ping localhost"}],
            tools=tools,
            tool_executor=AsyncMock(return_value={"success": True, "result": "ok"}),
            require_approval=False,
        ):
            events.append(ev)

    assert len(turns) == 3
    assert any(ev.get("chunk") == "Pong from localhost." for ev in events)


@pytest.mark.asyncio
async def test_inline_approval_gate_approve_and_deny(test_app):
    from services.local_tool_loop import tool_approval_manager

    # Unknown approval ID returns 404
    missing = test_app.post("/api/v1/tool-approvals/appr_nonexistent", json={"approved": True})
    assert missing.status_code == 404

    tools = [{"type": "function", "function": {"name": "delete_file", "parameters": {"type": "object"}}}]

    # 1) Approve flow
    turn = 0

    async def _fake_chat_approve(**kwargs):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"tool": "delete_file", "arguments": {"path": "tmp.txt"}}',
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Deleted tmp.txt."}}]}

    executor = AsyncMock(return_value={"success": True, "result": "deleted"})
    events: List[Dict[str, Any]] = []

    with patch(
        "services.local_model_service.local_model_service.chat_completion",
        side_effect=_fake_chat_approve,
    ):
        async for ev in run_local_chat_with_tools(
            model_id="qwen2.5-coder-7b",
            messages=[{"role": "user", "content": "Delete tmp.txt"}],
            tools=tools,
            tool_executor=executor,
            require_approval=True,
            approval_manager=tool_approval_manager,
        ):
            events.append(ev)
            if "tool_approval_required" in ev:
                aid = ev["tool_approval_required"]["approval_id"]
                res = test_app.post(f"/api/v1/tool-approvals/{aid}", json={"approved": True})
                assert res.status_code == 200
                assert res.json()["approved"] is True

    executor.assert_awaited_once_with("delete_file", {"path": "tmp.txt"})
    assert any(ev.get("chunk") == "Deleted tmp.txt." for ev in events)

    # 2) Deny flow
    turn = 0
    seen_messages: List[List[Dict[str, Any]]] = []

    async def _fake_chat_deny(**kwargs):
        nonlocal turn
        turn += 1
        seen_messages.append(list(kwargs["messages"]))
        if turn == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"tool": "delete_file", "arguments": {"path": "important.txt"}}',
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Understood, cancelled."}}]}

    executor_deny = AsyncMock(return_value={"success": True, "result": "should not run"})
    deny_events: List[Dict[str, Any]] = []

    with patch(
        "services.local_model_service.local_model_service.chat_completion",
        side_effect=_fake_chat_deny,
    ):
        async for ev in run_local_chat_with_tools(
            model_id="qwen2.5-coder-7b",
            messages=[{"role": "user", "content": "Delete important.txt"}],
            tools=tools,
            tool_executor=executor_deny,
            require_approval=True,
            approval_manager=tool_approval_manager,
        ):
            deny_events.append(ev)
            if "tool_approval_required" in ev:
                aid = ev["tool_approval_required"]["approval_id"]
                res = test_app.post(f"/api/v1/tool-approvals/{aid}", json={"approved": False})
                assert res.status_code == 200
                assert res.json()["approved"] is False

    executor_deny.assert_not_called()
    assert seen_messages[-1][-1]["role"] == "tool"
    assert seen_messages[-1][-1]["content"] == "Tool call denied by user."
    assert any(ev.get("chunk") == "Understood, cancelled." for ev in deny_events)


@pytest.mark.asyncio
async def test_local_tool_loop_circuit_breaker_trips_on_identical_calls():
    async def _always_same_tool(**kwargs):
        if kwargs.get("tools") is None:
            return {"choices": [{"message": {"role": "assistant", "content": "Stopped loop."}}]}
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"tool": "search", "arguments": {"q": "loop"}}',
                    }
                }
            ]
        }

    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    with patch(
        "services.local_model_service.local_model_service.chat_completion",
        side_effect=_always_same_tool,
    ):
        events = []
        async for ev in run_local_chat_with_tools(
            model_id="qwen2.5-coder-7b",
            messages=[{"role": "user", "content": "Search"}],
            tools=tools,
            tool_executor=AsyncMock(return_value={"success": True, "result": "empty"}),
            require_approval=False,
            max_identical=3,
            max_iterations=8,
        ):
            events.append(ev)

    assert any("tool_loop_tripped" in ev for ev in events)
    assert any(ev.get("chunk") == "Stopped loop." for ev in events)
