"""
Grammar-Locked Local Tool Loop & Inline Approval Gate.

Orchestrates multi-turn tool calling for local GGUF models (``llama-server --jinja``)
with:
- Native OpenAI ``tools`` + automatic ``parse_and_repair_tool_calls()`` fallback
- GBNF grammar retry via ``schema_to_gbnf()`` if a small model emits malformed JSON
- ``ToolLoopCircuitBreaker`` (``max_identical=3, max_total=8``) with ``AuditAction.TOOL_EXECUTED``
- Synchronous inline human-in-the-loop approval gate via ``ToolApprovalManager``
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple

from services import mcp_client
from services.local_model_service import local_model_service
from services.think_tag_parser import parse_think_tags
from services.tool_call_guard import (
    ToolLoopCircuitBreaker,
    _extract_tool_name,
    _try_parse_dict,
    parse_and_repair_tool_calls,
    schema_to_gbnf,
)

logger = logging.getLogger(__name__)


class ToolApprovalManager:
    """Manages pending inline tool execution approvals keyed by ``approval_id``."""

    def __init__(self) -> None:
        self._pending: Dict[str, Tuple[asyncio.Future, Dict[str, Any]]] = {}

    def create_pending(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        server_name: str = "",
    ) -> Tuple[str, asyncio.Future]:
        """Register a pending approval and return ``(approval_id, future)``."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        approval_id = f"appr_{uuid.uuid4().hex[:16]}"
        self._pending[approval_id] = (
            future,
            {
                "approval_id": approval_id,
                "tool_name": tool_name,
                "arguments": arguments,
                "server_name": server_name,
                "created_at": time.time(),
            },
        )
        return approval_id, future

    def resolve(self, approval_id: str, approved: bool) -> bool:
        """Resolve a pending approval future with ``approved``. Returns False if missing/done."""
        entry = self._pending.get(approval_id)
        if entry is None:
            return False
        future, _meta = entry
        if future.done():
            return False
        future.set_result(bool(approved))
        return True

    def get_pending(self, approval_id: str) -> Optional[Dict[str, Any]]:
        """Return metadata for a pending approval if it exists."""
        entry = self._pending.get(approval_id)
        if entry is None:
            return None
        future, meta = entry
        return {**meta, "done": future.done()}

    def list_pending(self) -> List[Dict[str, Any]]:
        """Return all currently tracked pending approvals."""
        return [{**meta, "done": fut.done()} for fut, meta in self._pending.values()]

    def cleanup(self, approval_id: str) -> None:
        """Remove an approval entry after completion or timeout."""
        self._pending.pop(approval_id, None)


tool_approval_manager = ToolApprovalManager()


def _audit_tool_execution(
    tool_name: str,
    *,
    success: bool,
    server_name: str = "",
    approved: Optional[bool] = None,
    error: Optional[str] = None,
) -> None:
    try:
        from models.audit_models import AuditAction, AuditSeverity
        from services.audit_service import audit_log_sync

        audit_log_sync(
            AuditAction.TOOL_EXECUTED,
            resource_type="tool",
            resource_id=tool_name,
            severity=AuditSeverity.INFO if success else AuditSeverity.WARNING,
            details={
                "phase": "execution",
                "success": success,
                "server_name": server_name,
                "approved": approved,
                "error": error,
            },
        )
    except Exception:
        pass


def _looks_like_malformed_tool_call(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    lower = s.lower()
    if "<tool_call" in lower or "</tool_call>" in lower:
        return True
    if s.startswith("{") and any(k in lower for k in ('"tool"', '"name"', '"arguments"', '"parameters"')):
        return True
    return False


def _normalize_native_tool_calls(raw_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or tc.get("name") or tc.get("tool") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments") if fn else tc.get("arguments")
        if isinstance(raw_args, str):
            parsed = _try_parse_dict(raw_args)
            args = parsed if isinstance(parsed, dict) else {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:24]}")
        normalized.append({
            "id": call_id,
            "tool": name,
            "arguments": args,
        })
    return normalized


def _format_tool_result(exec_res: Any) -> Tuple[bool, str]:
    if isinstance(exec_res, dict):
        success = bool(exec_res.get("success", not exec_res.get("is_error", False)))
        if not success and exec_res.get("error"):
            return False, str(exec_res["error"])
        val = exec_res.get("result")
        if val is None:
            return success, json.dumps(exec_res, default=str)
        if isinstance(val, str):
            return success, val
        return success, json.dumps(val, default=str)
    if isinstance(exec_res, str):
        return True, exec_res
    return True, json.dumps(exec_res, default=str)


async def run_local_chat_with_tools(
    *,
    model_id: str,
    messages: List[Dict[str, Any]],
    mcp_servers: Optional[List[Dict[str, Any]]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_executor: Optional[Callable[[str, Dict[str, Any]], Awaitable[Any]]] = None,
    model_config: Optional[Dict[str, Any]] = None,
    require_approval: bool = True,
    approval_timeout: float = 120.0,
    max_iterations: int = 8,
    max_identical: int = 3,
    max_tokens: int = 2048,
    temperature: float = 0.7,
    approval_manager: Optional[ToolApprovalManager] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """Run a local GGUF chat turn with MCP tool discovery, GBNF fallback, circuit breaker, and inline approval."""
    mgr = approval_manager or tool_approval_manager

    # 1. Discover MCP tools and build OpenAI schemas + routing table
    openai_tools: List[Dict[str, Any]] = list(tools or [])
    tool_route: Dict[str, Tuple[Dict[str, Any], str, str]] = {}
    unprefixed_candidates: Dict[str, List[Tuple[Dict[str, Any], str, str]]] = {}

    for idx, srv in enumerate(mcp_servers or []):
        server_name = str(srv.get("name") or srv.get("server_name") or f"mcp_{idx}").strip()
        srv_policy = srv.get("tool_policy")
        try:
            discovered = await mcp_client.list_tools(srv)
        except Exception as exc:
            logger.warning("Failed to list MCP tools for server %s: %s", server_name, exc)
            yield {
                "tool_discovery_error": {
                    "server_name": server_name,
                    "error": str(exc),
                }
            }
            continue

        from services.connector_auth import is_tool_allowed

        for t in discovered:
            raw_name = str(t.get("name") or "").strip()
            if not raw_name:
                continue
            if not is_tool_allowed(raw_name, srv_policy, server_name=server_name):
                logger.info("Skipping blocked MCP tool '%s' on server '%s'", raw_name, server_name)
                continue
            schema = mcp_client.mcp_tool_to_openai_schema(t, server_name=server_name)
            fn_name = schema["function"]["name"]
            openai_tools.append(schema)
            route_entry = (srv, raw_name, server_name)
            tool_route[fn_name] = route_entry
            unprefixed_candidates.setdefault(raw_name, []).append(route_entry)

    # Register unambiguous unprefixed aliases
    for raw_name, entries in unprefixed_candidates.items():
        if len(entries) == 1 and raw_name not in tool_route:
            tool_route[raw_name] = entries[0]

    allowed_names = [
        name for name in (_extract_tool_name(t) for t in openai_tools) if name
    ]
    breaker = ToolLoopCircuitBreaker(max_identical=max_identical, max_total=max_iterations)
    working_messages: List[Dict[str, Any]] = [dict(m) for m in messages]

    for _turn in range(max(1, max_iterations) + 1):
        response = await local_model_service.chat_completion(
            model_id=model_id,
            messages=working_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=openai_tools or None,
            tool_choice="auto" if openai_tools else None,
            model_config=model_config,
        )

        choice = (response.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        parsed_think = parse_think_tags(raw_content)
        reasoning = parsed_think.reasoning or msg.get("reasoning_content") or ""
        clean_content = parsed_think.content

        if reasoning:
            yield {
                "chunk": "",
                "thinking": reasoning,
                "model_id": model_id,
                "is_final": False,
                "status": "streaming",
            }

        native_calls = msg.get("tool_calls") or []
        calls_to_run: List[Dict[str, Any]] = []

        if native_calls:
            calls_to_run = _normalize_native_tool_calls(native_calls)
        elif openai_tools and clean_content:
            repaired = parse_and_repair_tool_calls(
                clean_content,
                allowed_tools=allowed_names or None,
            )
            if repaired:
                calls_to_run = [
                    {
                        "id": f"call_{uuid.uuid4().hex[:24]}",
                        "tool": tc["tool"],
                        "arguments": tc.get("arguments") or {},
                    }
                    for tc in repaired
                ]
            elif _looks_like_malformed_tool_call(clean_content):
                # Retry once grammar-locked with schema_to_gbnf
                gbnf = schema_to_gbnf(openai_tools, allow_text=True, tool_choice="auto")
                retry_resp = await local_model_service.chat_completion(
                    model_id=model_id,
                    messages=working_messages,
                    max_tokens=max_tokens,
                    temperature=min(temperature, 0.2),
                    grammar=gbnf,
                    model_config=model_config,
                )
                retry_msg = ((retry_resp.get("choices") or [{}])[0]).get("message") or {}
                retry_content = parse_think_tags(retry_msg.get("content") or "").content
                retry_repaired = parse_and_repair_tool_calls(
                    retry_content,
                    allowed_tools=allowed_names or None,
                )
                if retry_repaired:
                    calls_to_run = [
                        {
                            "id": f"call_{uuid.uuid4().hex[:24]}",
                            "tool": tc["tool"],
                            "arguments": tc.get("arguments") or {},
                        }
                        for tc in retry_repaired
                    ]
                else:
                    clean_content = retry_content or clean_content

        # No tool calls — emit final answer and finish
        if not calls_to_run:
            if clean_content:
                yield {
                    "chunk": clean_content,
                    "model_id": model_id,
                    "is_final": False,
                    "status": "streaming",
                }
            yield {
                "chunk": "",
                "model_id": model_id,
                "is_final": True,
                "status": "complete",
            }
            return

        # Record assistant tool_calls turn in working history
        working_messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["tool"],
                        "arguments": json.dumps(tc["arguments"]),
                    },
                }
                for tc in calls_to_run
            ],
        })

        tripped = False
        for idx_call, tc in enumerate(calls_to_run):
            tool_name = tc["tool"]
            arguments = tc["arguments"]
            call_id = tc["id"]
            server_name = tool_route[tool_name][2] if tool_name in tool_route else ""

            cb_res = breaker.record_call(tool_name, arguments)
            if not cb_res["allowed"]:
                tripped = True
                # Append matching tool-result messages for this and remaining calls
                # so working_messages keeps valid assistant/tool pairing.
                for rem_tc in calls_to_run[idx_call:]:
                    working_messages.append({
                        "role": "tool",
                        "tool_call_id": rem_tc["id"],
                        "name": rem_tc["tool"],
                        "content": cb_res["reason"],
                    })
                yield {
                    "tool_loop_tripped": {
                        "reason": cb_res["reason"],
                        "tool_name": tool_name,
                        "total_count": cb_res["total_count"],
                    }
                }
                break

            if require_approval:
                approval_id, future = mgr.create_pending(
                    tool_name=tool_name,
                    arguments=arguments,
                    server_name=server_name,
                )
                yield {
                    "tool_approval_required": {
                        "approval_id": approval_id,
                        "tool_name": tool_name,
                        "arguments": arguments,
                        "server_name": server_name,
                    }
                }
                try:
                    approved = bool(
                        await asyncio.wait_for(future, timeout=approval_timeout)
                    )
                except asyncio.TimeoutError:
                    approved = False
                finally:
                    mgr.cleanup(approval_id)

                yield {
                    "tool_approval_resolved": {
                        "approval_id": approval_id,
                        "tool_name": tool_name,
                        "approved": approved,
                    }
                }

                if not approved:
                    denial = "Tool call denied by user."
                    _audit_tool_execution(
                        tool_name,
                        success=False,
                        server_name=server_name,
                        approved=False,
                        error=denial,
                    )
                    working_messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": denial,
                    })
                    yield {
                        "tool_result": {
                            "tool_name": tool_name,
                            "call_id": call_id,
                            "approved": False,
                            "success": False,
                            "result": denial,
                        }
                    }
                    continue

            yield {
                "tool_executing": {
                    "tool_name": tool_name,
                    "arguments": arguments,
                    "server_name": server_name,
                }
            }

            try:
                if tool_executor is not None:
                    if allowed_names and tool_name not in allowed_names:
                        raw_res = {
                            "success": False,
                            "error": f"Tool '{tool_name}' is not in the allowed tool list.",
                        }
                    else:
                        raw_res = await tool_executor(tool_name, arguments)
                elif tool_name in tool_route:
                    srv_cfg, raw_mcp_name, srv_label = tool_route[tool_name]
                    from services.connector_auth import is_tool_allowed
                    if not is_tool_allowed(raw_mcp_name, srv_cfg.get("tool_policy"), server_name=srv_label):
                        raw_res = {
                            "success": False,
                            "error": f"Tool '{raw_mcp_name}' is blocked by connector policy.",
                        }
                    else:
                        raw_res = await mcp_client.call_tool(srv_cfg, raw_mcp_name, arguments)
                else:
                    raw_res = {"success": False, "error": f"Unknown tool '{tool_name}'"}

                success, result_str = _format_tool_result(raw_res)
                _audit_tool_execution(
                    tool_name,
                    success=success,
                    server_name=server_name,
                    approved=True if require_approval else None,
                    error=None if success else result_str,
                )
            except Exception as exc:
                success = False
                result_str = f"Tool execution failed: {exc}"
                _audit_tool_execution(
                    tool_name,
                    success=False,
                    server_name=server_name,
                    approved=True if require_approval else None,
                    error=result_str,
                )

            working_messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": tool_name,
                "content": result_str,
            })
            yield {
                "tool_result": {
                    "tool_name": tool_name,
                    "call_id": call_id,
                    "approved": True,
                    "success": success,
                    "result": result_str,
                }
            }

        if tripped:
            break

    # Circuit breaker tripped or max iterations reached — produce final text-only answer
    final_resp = await local_model_service.chat_completion(
        model_id=model_id,
        messages=working_messages,
        max_tokens=max_tokens,
        temperature=temperature,
        tools=None,
        model_config=model_config,
    )
    final_msg = ((final_resp.get("choices") or [{}])[0]).get("message") or {}
    final_text = parse_think_tags(final_msg.get("content") or "").content
    if final_text:
        yield {
            "chunk": final_text,
            "model_id": model_id,
            "is_final": False,
            "status": "streaming",
        }
    yield {
        "chunk": "",
        "model_id": model_id,
        "is_final": True,
        "status": "complete",
    }
