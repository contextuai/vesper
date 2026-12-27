"""
Anthropic Direct Service — call the Anthropic Messages API directly.

Used by inference paths (automation_executor, chat) when the user has saved
an Anthropic API key under Settings -> Models -> Cloud. Bypasses Bedrock and
talks to ``https://api.anthropic.com/v1/messages``.

The model_id arrives prefixed with ``"anthropic:"`` (e.g.
``"anthropic:claude-sonnet-4-6"``) — strip the prefix before sending.
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_TIMEOUT_SECONDS = 60.0
_MAX_PARAM_RETRIES = 3


def _detect_anthropic_param_fix(error_text: str, body: dict) -> Optional[str]:
    """Detect a param incompatibility we can adapt to and retry.

    Claude models differ on sampling params: some reject temperature+top_p
    together ("use only one"), and the newest (e.g. sonnet-5) deprecate
    temperature entirely. Adapt at runtime instead of hardcoding per-model.
    """
    t = error_text.lower()
    if "temperature" in t and "temperature" in body and (
        "deprecat" in t or "not supported" in t or "unsupported" in t
        or "cannot both" in t or "only one" in t
    ):
        return "drop_temperature"
    if "top_p" in t and "top_p" in body and (
        "deprecat" in t or "not supported" in t or "unsupported" in t
        or "cannot both" in t or "only one" in t
    ):
        return "drop_top_p"
    return None


def _extract_system_text(content: Any) -> str:
    """Normalize string or list-of-blocks system prompt content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _translate_anthropic_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Translate OpenAI function tool definitions to Anthropic Messages API format."""
    translated: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            name = fn.get("name")
            if not name:
                continue
            entry: Dict[str, Any] = {
                "name": name,
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
            if fn.get("description"):
                entry["description"] = fn["description"]
            translated.append(entry)
        elif tool.get("name") and "input_schema" in tool:
            translated.append(tool)
    return translated


def _translate_anthropic_tool_choice(tool_choice: Any) -> Optional[Dict[str, Any]]:
    """Map OpenAI tool_choice values to Anthropic Messages API tool_choice objects."""
    if tool_choice is None:
        return None
    if tool_choice == "auto":
        return {"type": "auto"}
    if tool_choice == "required":
        return {"type": "any"}
    if isinstance(tool_choice, dict):
        tc_type = tool_choice.get("type")
        if tc_type == "function" and isinstance(tool_choice.get("function"), dict):
            name = tool_choice["function"].get("name")
            if name:
                return {"type": "tool", "name": name}
        elif tc_type in ("auto", "any", "tool", "none"):
            return tool_choice
    return None


def _parse_tool_args_dict(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _translate_anthropic_messages(
    messages: List[Dict[str, Any]],
) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """Split system prompts and translate OpenAI tool messages to Anthropic format."""
    system_parts: List[str] = []
    converted: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "system":
            text = _extract_system_text(content)
            if text:
                system_parts.append(text)
            continue

        if role == "tool":
            if isinstance(content, str):
                tool_content: Any = content
            elif isinstance(content, list):
                tool_content = content
            elif content is None:
                tool_content = ""
            else:
                tool_content = json.dumps(content)
            result_block: Dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id") or "",
                "content": tool_content,
            }
            if (
                converted
                and converted[-1]["role"] == "user"
                and isinstance(converted[-1]["content"], list)
                and all(
                    isinstance(b, dict) and b.get("type") == "tool_result"
                    for b in converted[-1]["content"]
                )
            ):
                converted[-1]["content"].append(result_block)
            else:
                converted.append({"role": "user", "content": [result_block]})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, str) and item:
                        blocks.append({"type": "text", "text": item})
                    elif isinstance(item, dict):
                        blocks.append(item)
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = tc.get("id") or ""
                tc_name = fn.get("name") or tc.get("name") or ""
                tc_input = _parse_tool_args_dict(fn.get("arguments", tc.get("arguments")))
                blocks.append({
                    "type": "tool_use",
                    "id": tc_id,
                    "name": tc_name,
                    "input": tc_input,
                })
            converted.append({"role": "assistant", "content": blocks})
            continue

        converted.append({"role": role, "content": "" if content is None else content})

    system_text = "\n\n".join(system_parts) if system_parts else None
    return system_text, converted


class AnthropicDirectService:
    """Thin async client for the Anthropic Messages API."""

    async def call_model(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model_id: str = "claude-sonnet-4-6",
        max_tokens: int = 2048,
        temperature: float = 0.7,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not api_key:
            raise RuntimeError(
                "Anthropic API key not configured. "
                "Save one in Settings → Models → Cloud."
            )

        # Strip the "anthropic:" namespace before sending to Anthropic.
        clean_model = model_id
        if clean_model.startswith("anthropic:"):
            clean_model = clean_model[len("anthropic:"):]

        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        body: Dict[str, Any] = {
            "model": clean_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            body["system"] = system_prompt

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
                resp = await client.post(
                    ANTHROPIC_API_URL, headers=headers, json=body
                )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Anthropic API call failed: {exc}") from exc

        if resp.status_code < 200 or resp.status_code >= 300:
            body_text = ""
            try:
                body_text = resp.text
            except Exception:
                pass
            raise RuntimeError(
                f"Anthropic API call failed: HTTP {resp.status_code} {body_text[:500]}"
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise RuntimeError(
                f"Anthropic API call failed: invalid JSON response — {exc}"
            ) from exc

        # content is a list of blocks; concatenate text blocks.
        content_blocks = data.get("content") or []
        text_parts = []
        for block in content_blocks:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))
        text = "".join(text_parts)

        usage = data.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)

        return {
            "content": text,
            "model_id": model_id,
            "tokens_used": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "stop_reason": data.get("stop_reason"),
        }

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model_id: str,
        api_key: str,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream tokens from the Anthropic Messages SSE API.

        Yields normalized event dicts:
        - ``{"type": "delta", "content": "..."}``
        - ``{"type": "tool_calls", "tool_calls": [...]}``
        - ``{"type": "done", "finish_reason": "...", "usage": {...}}``
        """
        clean_model = model_id
        if clean_model.startswith("anthropic:"):
            clean_model = clean_model[len("anthropic:"):]

        # Split system message(s) and translate tool messages to Anthropic blocks.
        system_text, user_messages = _translate_anthropic_messages(messages)

        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        # Anthropic rejects temperature + top_p together ("use only one") on
        # newer models — send just temperature (the primary control).
        body: Dict[str, Any] = {
            "model": clean_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "messages": user_messages,
        }
        if system_text is not None:
            body["system"] = system_text
        if stop:
            body["stop_sequences"] = stop
        if tools and tool_choice != "none":
            anthropic_tools = _translate_anthropic_tools(tools)
            if anthropic_tools:
                body["tools"] = anthropic_tools
                mapped_choice = _translate_anthropic_tool_choice(tool_choice)
                if mapped_choice is not None:
                    body["tool_choice"] = mapped_choice

        input_tokens = 0
        output_tokens = 0
        finish_reason = "stop"
        active_tool_blocks: Dict[int, str] = {}

        async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS * 2) as client:
            attempt = 0
            while True:
                async with client.stream("POST", ANTHROPIC_API_URL, headers=headers, json=body) as resp:
                    if resp.status_code < 200 or resp.status_code >= 300:
                        err_body = await resp.aread()
                        fix = (
                            _detect_anthropic_param_fix(err_body.decode(errors="replace"), body)
                            if attempt < _MAX_PARAM_RETRIES
                            else None
                        )
                        if fix:
                            body.pop("temperature" if fix == "drop_temperature" else "top_p", None)
                            attempt += 1
                            continue  # retry with adjusted params
                        raise RuntimeError(
                            f"Anthropic stream failed: HTTP {resp.status_code} "
                            f"{err_body[:500].decode(errors='replace')}"
                        )
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            evt = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        evt_type = evt.get("type", "")
                        if evt_type == "message_start":
                            usage = evt.get("message", {}).get("usage") or {}
                            input_tokens = int(usage.get("input_tokens") or 0)
                        elif evt_type == "content_block_start":
                            block = evt.get("content_block") or {}
                            if isinstance(block, dict) and block.get("type") == "tool_use":
                                idx = int(evt.get("index", 0) or 0)
                                block_id = block.get("id") or ""
                                name = block.get("name") or ""
                                active_tool_blocks[idx] = block_id
                                yield {
                                    "type": "tool_calls",
                                    "tool_calls": [{
                                        "index": idx,
                                        "id": block_id,
                                        "type": "function",
                                        "function": {"name": name, "arguments": ""},
                                    }],
                                }
                        elif evt_type == "content_block_delta":
                            delta = evt.get("delta") or {}
                            delta_type = delta.get("type")
                            if delta_type == "text_delta":
                                text = delta.get("text") or ""
                                if text:
                                    yield {"type": "delta", "content": text}
                            elif delta_type == "input_json_delta":
                                idx = int(evt.get("index", 0) or 0)
                                partial_json = delta.get("partial_json") or ""
                                if idx in active_tool_blocks and partial_json:
                                    yield {
                                        "type": "tool_calls",
                                        "tool_calls": [{
                                            "index": idx,
                                            "function": {"arguments": partial_json},
                                        }],
                                    }
                        elif evt_type == "content_block_stop":
                            idx = int(evt.get("index", 0) or 0)
                            active_tool_blocks.pop(idx, None)
                        elif evt_type == "message_delta":
                            usage = evt.get("usage") or {}
                            output_tokens = int(usage.get("output_tokens") or 0)
                            stop_reason = evt.get("delta", {}).get("stop_reason") or "stop"
                            finish_reason = "tool_calls" if stop_reason == "tool_use" else stop_reason
                        elif evt_type == "message_stop":
                            break
                break  # streamed successfully

        if finish_reason == "tool_use":
            finish_reason = "tool_calls"

        yield {
            "type": "done",
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        }
