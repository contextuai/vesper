"""
Google Direct Service — call the Google Generative Language API directly.

Used by inference paths when the user has saved a Google AI / Gemini API key.
We use raw httpx rather than the ``google-genai`` SDK to avoid a new dep.

The model_id arrives prefixed with ``"google:"`` (e.g.
``"google:gemini-2.0-flash"``) — strip the prefix before sending.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

GOOGLE_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_TIMEOUT_SECONDS = 60.0
_MAX_PARAM_RETRIES = 3


def _detect_google_param_fix(error_text: str, generation_config: dict) -> Optional[str]:
    """Detect a generationConfig param the model rejected so we can retry.

    Gemini models differ on sampling params — some thinking/preview variants
    reject ``temperature`` or ``topP`` (INVALID_ARGUMENT on a 400). Adapt at
    runtime instead of hardcoding per-model, mirroring the Anthropic/OpenAI
    param-retry behaviour.
    """
    t = error_text.lower()
    if "temperature" in t and "temperature" in generation_config and (
        "not supported" in t or "unsupported" in t or "invalid" in t
        or "deprecat" in t or "not allowed" in t
    ):
        return "drop_temperature"
    if ("topp" in t or "top_p" in t or "top-p" in t) and "topP" in generation_config and (
        "not supported" in t or "unsupported" in t or "invalid" in t
        or "deprecat" in t or "not allowed" in t
    ):
        return "drop_topP"
    return None


def _strip_unsupported_schema_keys(value: Any) -> Any:
    """Recursively omit keys (such as ``additionalProperties``) rejected by Gemini."""
    if isinstance(value, dict):
        return {
            k: _strip_unsupported_schema_keys(v)
            for k, v in value.items()
            if k != "additionalProperties"
        }
    if isinstance(value, list):
        return [_strip_unsupported_schema_keys(item) for item in value]
    return value


def _translate_google_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Translate OpenAI function tool definitions to Gemini functionDeclarations."""
    declarations: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            name = fn.get("name")
            if not name:
                continue
            decl: Dict[str, Any] = {"name": name}
            if fn.get("description"):
                decl["description"] = fn["description"]
            params = fn.get("parameters")
            if isinstance(params, dict) and params:
                decl["parameters"] = _strip_unsupported_schema_keys(params)
            declarations.append(decl)
    if not declarations:
        return []
    return [{"functionDeclarations": declarations}]


def _translate_google_tool_choice(tool_choice: Any) -> Optional[Dict[str, Any]]:
    """Map OpenAI tool_choice values to Gemini toolConfig."""
    if tool_choice is None:
        return None
    if tool_choice == "none":
        return {"functionCallingConfig": {"mode": "NONE"}}
    if tool_choice == "required":
        return {"functionCallingConfig": {"mode": "ANY"}}
    if tool_choice == "auto":
        return {"functionCallingConfig": {"mode": "AUTO"}}
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function") or {}
        name = fn.get("name") if isinstance(fn, dict) else None
        if name:
            return {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [name]}}
    return None


def _content_to_text(content: Any) -> str:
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


def _parse_google_args_dict(raw_args: Any) -> Dict[str, Any]:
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


def _translate_google_messages(
    messages: List[Dict[str, Any]],
) -> tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split system instruction and convert OpenAI chat/tool messages for Gemini."""
    system_texts: List[str] = []
    contents: List[Dict[str, Any]] = []
    tool_call_names: Dict[str, str] = {}

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "system":
            text = _content_to_text(content)
            if text:
                system_texts.append(text)
            continue

        if role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            fn_name = msg.get("name") or tool_call_names.get(call_id) or "tool"
            fr_part: Dict[str, Any] = {
                "functionResponse": {
                    "name": fn_name,
                    "response": {"result": "" if content is None else content},
                }
            }
            if (
                contents
                and contents[-1]["role"] == "user"
                and all(isinstance(p, dict) and "functionResponse" in p for p in contents[-1]["parts"])
            ):
                contents[-1]["parts"].append(fr_part)
            else:
                contents.append({"role": "user", "parts": [fr_part]})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            parts: List[Dict[str, Any]] = []
            text = _content_to_text(content)
            if text:
                parts.append({"text": text})
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fc_name = fn.get("name") or tc.get("name") or ""
                if tc.get("id") and fc_name:
                    tool_call_names[str(tc["id"])] = fc_name
                fc_args = _parse_google_args_dict(fn.get("arguments", tc.get("arguments")))
                parts.append({"functionCall": {"name": fc_name, "args": fc_args}})
            contents.append({"role": "model", "parts": parts})
            continue

        google_role = "model" if role == "assistant" else "user"
        contents.append({"role": google_role, "parts": [{"text": _content_to_text(content)}]})

    system_instruction = (
        {"parts": [{"text": "\n\n".join(system_texts)}]}
        if system_texts
        else None
    )
    return system_instruction, contents


class GoogleDirectService:
    """Thin async client for the Google generateContent endpoint."""

    async def call_model(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model_id: str = "gemini-2.0-flash",
        max_tokens: int = 2048,
        temperature: float = 0.7,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not api_key:
            raise RuntimeError(
                "Google AI API key not configured. "
                "Save one in Settings → Models → Cloud."
            )

        clean_model = model_id
        if clean_model.startswith("google:"):
            clean_model = clean_model[len("google:"):]

        url = f"{GOOGLE_API_BASE}/{clean_model}:generateContent"
        params = {"key": api_key}
        body: Dict[str, Any] = {
            "contents": [
                {"parts": [{"text": prompt}]},
            ],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
                resp = await client.post(url, params=params, json=body)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Google API call failed: {exc}") from exc

        if resp.status_code < 200 or resp.status_code >= 300:
            body_text = ""
            try:
                body_text = resp.text
            except Exception:
                pass
            raise RuntimeError(
                f"Google API call failed: HTTP {resp.status_code} {body_text[:500]}"
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise RuntimeError(
                f"Google API call failed: invalid JSON response — {exc}"
            ) from exc

        text = ""
        stop_reason = None
        candidates = data.get("candidates") or []
        if candidates:
            first = candidates[0] or {}
            stop_reason = first.get("finishReason")
            content = first.get("content") or {}
            parts = content.get("parts") or []
            text_parts = []
            for part in parts:
                if isinstance(part, dict) and "text" in part:
                    text_parts.append(part.get("text") or "")
            text = "".join(text_parts)

        usage = data.get("usageMetadata") or {}
        input_tokens = int(usage.get("promptTokenCount") or 0)
        output_tokens = int(usage.get("candidatesTokenCount") or 0)
        total_tokens = int(usage.get("totalTokenCount") or (input_tokens + output_tokens))

        return {
            "content": text,
            "model_id": model_id,
            "tokens_used": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            },
            "stop_reason": stop_reason,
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
        """Stream tokens from the Google Gemini SSE endpoint.

        Yields normalized event dicts:
        - ``{"type": "delta", "content": "..."}``
        - ``{"type": "tool_calls", "tool_calls": [...]}``
        - ``{"type": "done", "finish_reason": "...", "usage": {...}}``
        """
        clean_model = model_id
        if clean_model.startswith("google:"):
            clean_model = clean_model[len("google:"):]

        # Split system message(s) and convert roles/tool messages.
        system_instruction, contents = _translate_google_messages(messages)

        url = f"{GOOGLE_API_BASE}/{clean_model}:streamGenerateContent"
        params = {"alt": "sse", "key": api_key}

        body: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
                "topP": top_p,
            },
        }
        if system_instruction:
            body["systemInstruction"] = system_instruction
        if stop:
            body["generationConfig"]["stopSequences"] = stop
        if tools:
            google_tools = _translate_google_tools(tools)
            if google_tools:
                body["tools"] = google_tools
                tool_config = _translate_google_tool_choice(tool_choice)
                if tool_config is not None:
                    body["toolConfig"] = tool_config

        input_tokens = 0
        output_tokens = 0
        finish_reason = "stop"
        saw_tool_calls = False
        fc_index = 0
        gen_cfg = body["generationConfig"]

        async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS * 2) as client:
            attempt = 0
            streamed = False
            while True:
                async with client.stream("POST", url, params=params, json=body) as resp:
                    if resp.status_code < 200 or resp.status_code >= 300:
                        err_body = await resp.aread()
                        err_text = err_body.decode(errors="replace")
                        fix = (
                            _detect_google_param_fix(err_text, gen_cfg)
                            if attempt < _MAX_PARAM_RETRIES
                            else None
                        )
                        if fix:
                            gen_cfg.pop(
                                "temperature" if fix == "drop_temperature" else "topP",
                                None,
                            )
                            attempt += 1
                            continue  # retry with adjusted params
                        # Some credentials (ephemeral / method-restricted keys)
                        # permit unary generateContent but 403 on the streaming
                        # method. Fall back to a single unary call below rather
                        # than failing the whole request.
                        if resp.status_code == 403:
                            break
                        raise RuntimeError(
                            f"Google stream failed: HTTP {resp.status_code} "
                            f"{err_text[:500]}"
                        )
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        try:
                            evt = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        candidates = evt.get("candidates") or []
                        if candidates:
                            first = candidates[0] or {}
                            finish_reason = first.get("finishReason") or finish_reason
                            parts = (first.get("content") or {}).get("parts") or []
                            for part in parts:
                                if not isinstance(part, dict):
                                    continue
                                text = part.get("text") or ""
                                if text:
                                    yield {"type": "delta", "content": text}
                                fc = part.get("functionCall")
                                if isinstance(fc, dict):
                                    fc_name = fc.get("name") or ""
                                    fc_args = fc.get("args")
                                    yield {
                                        "type": "tool_calls",
                                        "tool_calls": [{
                                            "index": fc_index,
                                            "id": f"call_{uuid.uuid4().hex[:24]}",
                                            "type": "function",
                                            "function": {
                                                "name": fc_name,
                                                "arguments": json.dumps(fc_args or {}),
                                            },
                                        }],
                                    }
                                    fc_index += 1
                                    saw_tool_calls = True
                                    finish_reason = "tool_calls"

                        usage = evt.get("usageMetadata") or {}
                        if usage:
                            input_tokens = int(usage.get("promptTokenCount") or input_tokens)
                            output_tokens = int(usage.get("candidatesTokenCount") or output_tokens)
                streamed = True
                break  # streamed successfully

            if not streamed:
                # Unary fallback: the streaming method was forbidden (403) but
                # the key may still allow generateContent. Emit the whole reply
                # as a single delta so the normalized stream contract holds.
                unary_url = f"{GOOGLE_API_BASE}/{clean_model}:generateContent"
                r = await client.post(unary_url, params={"key": api_key}, json=body)
                if r.status_code < 200 or r.status_code >= 300:
                    raise RuntimeError(
                        f"Google request failed: HTTP {r.status_code} {r.text[:500]}"
                    )
                data = r.json()
                candidates = data.get("candidates") or []
                if candidates:
                    first = candidates[0] or {}
                    finish_reason = first.get("finishReason") or finish_reason
                    parts = (first.get("content") or {}).get("parts") or []
                    text = "".join(
                        p.get("text") or "" for p in parts if isinstance(p, dict)
                    )
                    if text:
                        yield {"type": "delta", "content": text}
                    for part in parts:
                        if not isinstance(part, dict):
                            continue
                        fc = part.get("functionCall")
                        if isinstance(fc, dict):
                            fc_name = fc.get("name") or ""
                            fc_args = fc.get("args")
                            yield {
                                "type": "tool_calls",
                                "tool_calls": [{
                                    "index": fc_index,
                                    "id": f"call_{uuid.uuid4().hex[:24]}",
                                    "type": "function",
                                    "function": {
                                        "name": fc_name,
                                        "arguments": json.dumps(fc_args or {}),
                                    },
                                }],
                            }
                            fc_index += 1
                            saw_tool_calls = True
                            finish_reason = "tool_calls"
                usage = data.get("usageMetadata") or {}
                input_tokens = int(usage.get("promptTokenCount") or input_tokens)
                output_tokens = int(usage.get("candidatesTokenCount") or output_tokens)

        if saw_tool_calls:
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
