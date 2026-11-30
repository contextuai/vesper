"""
Grammar-Locked Local Tool Calling & Loop Circuit Breaker (SPEC-29).

Provides:
1. ``schema_to_gbnf(tools, allow_text=False, tool_choice=None)``: Compiles a list
   of OpenAI-style tool schemas into a GBNF grammar that constrains local GGUF
   generation to valid JSON tool calls (with per-tool ``tool_<i>_args`` rules),
   optionally allowing text/final_answer branches when ``allow_text=True`` or
   ``tool_choice="auto"``.
2. ``parse_and_repair_tool_calls(raw_text, allowed_tools=None)`` and
   ``parse_and_repair_tool_call(raw_text, allowed_tools=None)``: Extracts and
   repairs malformed tool call JSON (markdown fences, ``<tool_call>`` tags,
   trailing commas, single quotes, sequential JSON objects) and normalizes to
   ``{"tool": ..., "arguments": {...}}``.
3. ``ToolLoopCircuitBreaker``: Detects repeated identical ``(tool_name, canonical_args)``
   invocations or runaway tool turns and trips cleanly before infinite loops occur.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _extract_tool_name(tool_def: Dict[str, Any]) -> str:
    if "function" in tool_def and isinstance(tool_def["function"], dict):
        return str(tool_def["function"].get("name") or "").strip()
    return str(tool_def.get("name") or tool_def.get("tool") or "").strip()


def _extract_tool_parameters(tool_def: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if "function" in tool_def and isinstance(tool_def["function"], dict):
        params = tool_def["function"].get("parameters")
        return params if isinstance(params, dict) else None
    params = tool_def.get("parameters") or tool_def.get("input_schema") or tool_def.get("inputSchema")
    return params if isinstance(params, dict) else None


def _json_str_to_gbnf_literal(value: str) -> str:
    """Encode a Python string as a GBNF literal matching its JSON string representation."""
    json_lit = json.dumps(value, ensure_ascii=True).replace("\x7f", "\\u007f")
    escaped = json_lit.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _json_literal_to_gbnf(value: Any) -> str:
    """Encode an arbitrary JSON scalar/value as an exact GBNF literal."""
    if isinstance(value, str):
        return _json_str_to_gbnf_literal(value)
    if isinstance(value, bool):
        return '"true"' if value else '"false"'
    if value is None:
        return '"null"'
    if isinstance(value, (int, float)):
        return f'"{json.dumps(value)}"'
    json_lit = json.dumps(value, ensure_ascii=True).replace("\x7f", "\\u007f")
    escaped = json_lit.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


class _SchemaGBNFCompiler:
    """Compiles JSON Schema parameter definitions into per-tool GBNF rules."""

    def __init__(self) -> None:
        self.rules: Dict[str, str] = {}

    def _resolve_ref(self, ref: str, root_schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return None
        parts = ref[2:].split("/")
        cur: Any = root_schema
        for part in parts:
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return cur if isinstance(cur, dict) else None

    def compile_tool_args(self, tool_idx: int, parameters: Optional[Dict[str, Any]]) -> str:
        """Compile a tool's parameters schema into ``tool-<idx>-args`` and return its rule name."""
        rule_name = f"tool-{tool_idx}-args"
        if not isinstance(parameters, dict) or not parameters:
            self.rules[rule_name] = "object"
            return rule_name

        has_combinator = any(k in parameters for k in ("properties", "enum", "anyOf", "oneOf", "$ref"))
        ptype = parameters.get("type")
        if ptype in (None, "object") and not has_combinator:
            self.rules[rule_name] = "object"
            return rule_name

        compiled = self._compile_schema(parameters, rule_name, parameters, depth=0)
        if compiled != rule_name:
            self.rules[rule_name] = compiled
        elif rule_name not in self.rules:
            self.rules[rule_name] = "object"
        return rule_name

    def _compile_schema(
        self,
        schema: Any,
        rule_prefix: str,
        root_schema: Dict[str, Any],
        depth: int = 0,
    ) -> str:
        if depth > 8 or not isinstance(schema, dict) or not schema:
            return "value"

        if "$ref" in schema:
            resolved = self._resolve_ref(schema["$ref"], root_schema)
            if resolved is not None:
                return self._compile_schema(resolved, rule_prefix, root_schema, depth + 1)
            return "value"

        if isinstance(schema.get("enum"), list) and schema["enum"]:
            alts = [_json_literal_to_gbnf(v) for v in schema["enum"]]
            self.rules[rule_prefix] = " | ".join(alts)
            return rule_prefix

        for comb in ("anyOf", "oneOf"):
            variants = schema.get(comb)
            if isinstance(variants, list) and variants:
                sub_rules = [
                    self._compile_schema(v, f"{rule_prefix}-v{i}", root_schema, depth + 1)
                    for i, v in enumerate(variants)
                    if isinstance(v, dict)
                ]
                if sub_rules:
                    self.rules[rule_prefix] = " | ".join(sub_rules)
                    return rule_prefix

        stype = schema.get("type")
        if isinstance(stype, list):
            sub_rules = [
                self._compile_type(t, schema, f"{rule_prefix}-t{i}", root_schema, depth + 1)
                for i, t in enumerate(stype)
                if isinstance(t, str)
            ]
            if sub_rules:
                self.rules[rule_prefix] = " | ".join(sub_rules)
                return rule_prefix
            return "value"

        if stype is None and isinstance(schema.get("properties"), dict):
            stype = "object"

        return self._compile_type(stype, schema, rule_prefix, root_schema, depth)

    def _compile_type(
        self,
        stype: Any,
        schema: Dict[str, Any],
        rule_prefix: str,
        root_schema: Dict[str, Any],
        depth: int,
    ) -> str:
        if stype == "string":
            return "string"
        if stype == "integer":
            return "integer"
        if stype == "number":
            return "number"
        if stype == "boolean":
            return "boolean"
        if stype == "null":
            return '"null"'
        if stype == "array":
            items = schema.get("items")
            if isinstance(items, dict) and items:
                item_rule = self._compile_schema(items, f"{rule_prefix}-item", root_schema, depth + 1)
                self.rules[rule_prefix] = f'"[" ws ( {item_rule} ( ws "," ws {item_rule} )* )? ws "]"'
                return rule_prefix
            return "array"
        if stype == "object":
            props = schema.get("properties")
            if not isinstance(props, dict) or not props:
                return "object"

            raw_req = schema.get("required")
            required_set = set(raw_req) if isinstance(raw_req, list) else set()
            req_pairs: List[str] = []
            opt_pairs: List[str] = []

            for idx, (prop_name, prop_schema) in enumerate(props.items()):
                val_rule = self._compile_schema(
                    prop_schema, f"{rule_prefix}-p{idx}", root_schema, depth + 1
                )
                kv_rule = f"{rule_prefix}-kv{idx}"
                key_lit = _json_str_to_gbnf_literal(str(prop_name))
                self.rules[kv_rule] = f'{key_lit} ws ":" ws {val_rule}'
                if prop_name in required_set:
                    req_pairs.append(kv_rule)
                else:
                    opt_pairs.append(kv_rule)

            if req_pairs:
                body_parts = [' ws "," ws '.join(req_pairs)]
                for okv in opt_pairs:
                    body_parts.append(f'( ws "," ws {okv} )?')
                self.rules[rule_prefix] = f'"{{" ws {" ".join(body_parts)} ws "}}"'
            else:
                opt_names = [f"{rule_prefix}-opt{i}" for i in range(len(opt_pairs))]
                for i in range(len(opt_pairs) - 1, -1, -1):
                    if i == len(opt_pairs) - 1:
                        self.rules[opt_names[i]] = opt_pairs[i]
                    else:
                        self.rules[opt_names[i]] = (
                            f'{opt_pairs[i]} ( ws "," ws {opt_names[i + 1]} )? | {opt_names[i + 1]}'
                        )
                self.rules[rule_prefix] = f'"{{" ws ( {opt_names[0]} )? ws "}}"'
            return rule_prefix

        return "value"


_BASE_GBNF_RULES = (
    'object ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"\n'
    'pair ::= string ws ":" ws value\n'
    'array ::= "[" ws ( value ( ws "," ws value )* )? ws "]"\n'
    'value ::= string | number | object | array | boolean | "null"\n'
    'boolean ::= "true" | "false"\n'
    'integer ::= "-"? ([0-9] | [1-9] [0-9]*)\n'
    r'string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F] ) )* "\""'
    "\n"
    'number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?\n'
    r"ws ::= ([ \t\n\r])*"
)


def _resolve_forced_tool_name(tool_choice: Any) -> Optional[str]:
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return str(fn["name"]).strip()
        if tool_choice.get("name"):
            return str(tool_choice["name"]).strip()
    elif isinstance(tool_choice, str):
        cleaned = tool_choice.strip()
        if cleaned and cleaned not in ("auto", "required", "none"):
            return cleaned
    return None


def schema_to_gbnf(
    tools: List[Dict[str, Any]],
    allow_text: Optional[bool] = None,
    tool_choice: Optional[Any] = None,
) -> str:
    """Generate a GBNF grammar constraining output to valid ``{"tool": "<name>", "arguments": {...}}`` JSON.

    Parameters
    ----------
    tools:
        List of OpenAI-compatible or flat tool definitions.
    allow_text:
        When ``True``, permits either a tool call, ``{"final_answer": "..."}``,
        or plain text. Defaults to ``False`` (forced tool-only grammar), or
        ``True`` when ``tool_choice="auto"`` and ``allow_text`` is omitted.
    tool_choice:
        Optional OpenAI ``tool_choice`` (``"auto"``, ``"required"``, ``"none"``,
        or ``{"type": "function", "function": {"name": "..."}}``).
    """
    forced_name = _resolve_forced_tool_name(tool_choice)

    selected_tools: List[Dict[str, Any]] = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        name = _extract_tool_name(t)
        if not name:
            continue
        if forced_name is not None and name != forced_name:
            continue
        selected_tools.append(t)

    if forced_name is not None and not selected_tools:
        selected_tools = [{"function": {"name": forced_name}}]

    if forced_name is not None or tool_choice == "required":
        effective_allow_text = False
    elif allow_text is not None:
        effective_allow_text = bool(allow_text)
    elif tool_choice == "auto":
        effective_allow_text = True
    else:
        effective_allow_text = False

    compiler = _SchemaGBNFCompiler()
    tool_rule_names: List[str] = []
    tool_dispatch_lines: List[str] = []

    for idx, tdef in enumerate(selected_tools):
        name = _extract_tool_name(tdef)
        params = _extract_tool_parameters(tdef)
        args_rule = compiler.compile_tool_args(idx, params)
        t_rule = f"tool-{idx}"
        tool_lit = _json_str_to_gbnf_literal(name)
        tool_rule_names.append(t_rule)
        tool_dispatch_lines.append(
            f'{t_rule} ::= ws "{{" ws "\\"tool\\"" ws ":" ws {tool_lit} '
            f'ws "," ws "\\"arguments\\"" ws ":" ws {args_rule} ws "}}" ws'
        )

    lines: List[str] = []
    if effective_allow_text:
        lines.append("root ::= tool-call | final-answer | text-response")
    else:
        lines.append("root ::= tool-call")

    if tool_rule_names:
        lines.append("tool-call ::= " + " | ".join(tool_rule_names))
        lines.extend(tool_dispatch_lines)
    else:
        lines.append(
            'tool-call ::= ws "{" ws "\\"tool\\"" ws ":" ws string '
            'ws "," ws "\\"arguments\\"" ws ":" ws object ws "}" ws'
        )

    if effective_allow_text:
        lines.append(
            'final-answer ::= ws "{" ws "\\"final_answer\\"" ws ":" ws string ws "}" ws'
        )
        lines.append(
            r"text-response ::= [^{\x00-\x08\x0B\x0C\x0E-\x1F\x7F] [^\x00-\x08\x0B\x0C\x0E-\x1F\x7F]*"
        )

    for rname, rbody in compiler.rules.items():
        lines.append(f"{rname} ::= {rbody}")

    lines.append(_BASE_GBNF_RULES)
    return "\n".join(lines).strip()


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _scan_balanced_objects(text: str) -> List[str]:
    """Scan balanced ``{...}`` or ``[...]`` blocks without spanning across adjacent objects."""
    blocks: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch not in ("{", "["):
            i += 1
            continue

        open_ch = ch
        close_ch = "}" if open_ch == "{" else "]"
        depth = 0
        in_string: Optional[str] = None
        escape = False
        j = i

        while j < n:
            c = text[j]
            if escape:
                escape = False
            elif in_string is not None:
                if c == "\\":
                    escape = True
                elif c == in_string:
                    in_string = None
            else:
                if c in ('"', "'"):
                    in_string = c
                elif c == open_ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
                    if depth == 0:
                        blocks.append(text[i : j + 1])
                        i = j
                        break
            j += 1
        else:
            # Unclosed at EOF: include tail so single truncated object fallback still runs
            blocks.append(text[i:].strip())
            break
        i += 1
    return blocks


def _extract_candidate_blocks(raw_text: str) -> List[str]:
    text = (raw_text or "").strip()
    if not text:
        return []

    tag_matches = _TOOL_CALL_TAG_RE.findall(text)
    if tag_matches:
        candidates: List[str] = []
        for inner in tag_matches:
            inner_s = inner.strip()
            scanned = _scan_balanced_objects(inner_s)
            candidates.extend(scanned if scanned else ([inner_s] if inner_s else []))
        return candidates

    fence_matches = _CODE_FENCE_RE.findall(text)
    if fence_matches:
        candidates = []
        for inner in fence_matches:
            inner_s = inner.strip()
            scanned = _scan_balanced_objects(inner_s)
            candidates.extend(scanned if scanned else ([inner_s] if inner_s else []))
        if candidates:
            return candidates

    scanned = _scan_balanced_objects(text)
    return scanned if scanned else [text]


def _try_parse_json_or_literal(candidate: str) -> Optional[Any]:
    if not candidate:
        return None

    # 1. Direct JSON parse
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass

    # 2. Repair trailing commas
    repaired = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    try:
        parsed = json.loads(repaired)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass

    # 3. Python literal eval for single-quoted dicts/lists
    try:
        parsed = ast.literal_eval(repaired)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass

    return None


def _try_parse_dict(candidate: str) -> Optional[Dict[str, Any]]:
    parsed = _try_parse_json_or_literal(candidate)
    return parsed if isinstance(parsed, dict) else None


def _normalize_tool_dict(
    obj: Dict[str, Any],
    allowed_tools: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    fn_block = obj.get("function") if isinstance(obj.get("function"), dict) else None
    tool_name = obj.get("tool") or obj.get("name") or (fn_block.get("name") if fn_block else None)
    if not tool_name or not isinstance(tool_name, str):
        return None
    tool_name = tool_name.strip()
    if not tool_name:
        return None

    if allowed_tools is not None and tool_name not in allowed_tools:
        logger.warning(
            "Rejected tool call %r (not in allowed_tools=%s)", tool_name, allowed_tools
        )
        return None

    args = obj.get("arguments")
    if args is None and fn_block is not None:
        args = fn_block.get("arguments")
    if args is None:
        args = obj.get("parameters")
    if args is None:
        args = {}

    if isinstance(args, str):
        parsed_args = _try_parse_dict(args)
        args = parsed_args if isinstance(parsed_args, dict) else {}
    elif not isinstance(args, dict):
        args = {}

    return {
        "tool": tool_name,
        "arguments": args,
    }


def parse_and_repair_tool_calls(
    raw_text: str,
    allowed_tools: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Extract, repair, and validate one or more tool calls from local model output.

    Supports multiple ``<tool_call>`` tags, multiple sequential ``{...}`` JSON
    objects, markdown code fences, JSON arrays of tool calls, trailing commas,
    and single-quoted Python literals.
    """
    if not raw_text or not isinstance(raw_text, str):
        return []

    results: List[Dict[str, Any]] = []
    for candidate in _extract_candidate_blocks(raw_text):
        parsed = _try_parse_json_or_literal(candidate)
        if isinstance(parsed, dict):
            normalized = _normalize_tool_dict(parsed, allowed_tools=allowed_tools)
            if normalized is not None:
                results.append(normalized)
        elif isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    normalized = _normalize_tool_dict(item, allowed_tools=allowed_tools)
                    if normalized is not None:
                        results.append(normalized)
    return results


def parse_and_repair_tool_call(
    raw_text: str,
    allowed_tools: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Extract, repair, and validate the first structured tool call from local model output (SPEC-29).

    Returns ``{"tool": "<name>", "arguments": {...}}`` or ``None`` if no valid
    tool call is present or if the tool is not in ``allowed_tools``.
    """
    calls = parse_and_repair_tool_calls(raw_text, allowed_tools=allowed_tools)
    return calls[0] if calls else None


class ToolLoopCircuitBreaker:
    """Prevents infinite tool-calling loops on small local models (SPEC-29)."""

    def __init__(self, max_identical: int = 3, max_total: int = 8):
        self.max_identical = max(1, int(max_identical))
        self.max_total = max(1, int(max_total))
        self._counts: Counter = Counter()
        self.total_calls: int = 0
        self.is_tripped: bool = False
        self.trip_reason: Optional[str] = None

    @staticmethod
    def _canonical_key(tool_name: str, arguments: Any) -> str:
        try:
            canonical_args = json.dumps(arguments or {}, sort_keys=True, default=str)
        except Exception:
            canonical_args = str(arguments)
        return f"{tool_name.strip()}::{canonical_args}"

    def record_call(self, tool_name: str, arguments: Any = None) -> Dict[str, Any]:
        """Record a tool call and return whether execution is allowed or tripped."""
        key = self._canonical_key(tool_name, arguments)
        self._counts[key] += 1
        self.total_calls += 1
        identical_count = self._counts[key]

        if identical_count >= self.max_identical:
            self.is_tripped = True
            self.trip_reason = (
                f"Tool '{tool_name}' called {identical_count} times with identical arguments"
            )
            result = {
                "allowed": False,
                "tripped": True,
                "reason": self.trip_reason,
                "identical_count": identical_count,
                "total_count": self.total_calls,
            }
        elif self.total_calls >= self.max_total:
            self.is_tripped = True
            self.trip_reason = (
                f"Exceeded maximum tool calls per turn ({self.max_total})"
            )
            result = {
                "allowed": False,
                "tripped": True,
                "reason": self.trip_reason,
                "identical_count": identical_count,
                "total_count": self.total_calls,
            }
        else:
            result = {
                "allowed": True,
                "tripped": False,
                "reason": None,
                "identical_count": identical_count,
                "total_count": self.total_calls,
            }

        try:
            from models.audit_models import AuditAction, AuditSeverity
            from services.audit_service import audit_log_sync

            audit_log_sync(
                AuditAction.TOOL_EXECUTED,
                resource_type="tool",
                resource_id=tool_name,
                severity=AuditSeverity.WARNING if result["tripped"] else AuditSeverity.INFO,
                details={
                    "allowed": result["allowed"],
                    "tripped": result["tripped"],
                    "reason": result["reason"],
                    "identical_count": result["identical_count"],
                    "total_count": result["total_count"],
                },
            )
        except Exception:
            pass

        return result

    def check(self, tool_name: str, arguments: Any = None) -> bool:
        """Record call and return True if allowed, False if circuit breaker tripped."""
        return bool(self.record_call(tool_name, arguments)["allowed"])

    def reset(self) -> None:
        """Reset all recorded call counts and trip state."""
        self._counts.clear()
        self.total_calls = 0
        self.is_tripped = False
        self.trip_reason = None
