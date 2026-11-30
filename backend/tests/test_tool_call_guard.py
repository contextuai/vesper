"""SPEC-29: Grammar-Locked Local Tool Calling & Loop Guard (`backend/services/tool_call_guard.py`) tests."""
from services.tool_call_guard import (
    ToolLoopCircuitBreaker,
    parse_and_repair_tool_call,
    parse_and_repair_tool_calls,
    schema_to_gbnf,
)


def test_schema_to_gbnf_contains_tool_names():
    tools = [
        {"function": {"name": "web_search", "description": "Search the web"}},
        {"function": {"name": "read_document", "description": "Read a KB doc"}},
    ]
    grammar = schema_to_gbnf(tools)
    assert "root ::=" in grammar
    assert "web_search" in grammar
    assert "read_document" in grammar


def test_schema_to_gbnf_has_no_raw_control_bytes():
    tools = [
        {
            "type": "function",
            "function": {
                "name": 'weird\x00"tool',
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    grammar = schema_to_gbnf(tools, allow_text=True)
    assert "\x00" not in grammar
    assert "\x7f" not in grammar
    for ch in grammar:
        code = ord(ch)
        if code < 0x20:
            assert ch in ("\n", "\r", "\t"), f"Unexpected raw control byte {code:#x}"


def test_schema_to_gbnf_compiles_parameter_schemas_and_fallbacks():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                        "min_score": {"type": "number"},
                        "recursive": {"type": "boolean"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "mode": {"type": "string", "enum": ["fast", "deep"]},
                        "meta": {
                            "type": "object",
                            "properties": {"owner": {"type": "string"}},
                        },
                    },
                    "required": ["query", "limit"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object"},
            },
        },
    ]
    grammar = schema_to_gbnf(tools)
    assert "tool-0-args ::=" in grammar
    assert "tool-1-args ::= object" in grammar
    for line in grammar.splitlines():
        if "::=" in line:
            lhs = line.split("::=", 1)[0].strip()
            assert lhs and all(c.isalnum() or c == "-" for c in lhs), f"Invalid GBNF rule name: {lhs!r}"
    assert '"\\"query\\""' in grammar
    assert '"\\"limit\\""' in grammar
    assert '"\\"fast\\""' in grammar
    assert '"\\"deep\\""' in grammar
    assert "integer" in grammar
    assert "boolean" in grammar


def test_schema_to_gbnf_allow_text_and_tool_choice():
    tools = [
        {"function": {"name": "web_search", "parameters": {"type": "object"}}},
        {"function": {"name": "read_document", "parameters": {"type": "object"}}},
    ]

    forced = schema_to_gbnf(tools)
    assert "final-answer" not in forced
    assert "text-response" not in forced

    auto_grammar = schema_to_gbnf(tools, tool_choice="auto")
    assert "final-answer" in auto_grammar
    assert "text-response" in auto_grammar

    req_grammar = schema_to_gbnf(tools, allow_text=True, tool_choice="required")
    assert "final-answer" not in req_grammar
    assert "text-response" not in req_grammar

    named_grammar = schema_to_gbnf(
        tools,
        allow_text=True,
        tool_choice={"type": "function", "function": {"name": "read_document"}},
    )
    assert "final-answer" not in named_grammar
    assert "read_document" in named_grammar
    assert "web_search" not in named_grammar


def test_parse_and_repair_tool_call_handles_fences_and_trailing_commas():
    # 1. Markdown fenced JSON with trailing comma
    raw1 = """Here is the tool call:
```json
{
  "tool": "web_search",
  "arguments": {"query": "contextuai local gguf",},
}
```"""
    parsed1 = parse_and_repair_tool_call(raw1, allowed_tools=["web_search"])
    assert parsed1 == {
        "tool": "web_search",
        "arguments": {"query": "contextuai local gguf"},
    }

    # 2. <tool_call> XML tags with name/parameters keys
    raw2 = '<tool_call>{"name": "read_document", "parameters": {"doc_id": "123"}}</tool_call>'
    parsed2 = parse_and_repair_tool_call(raw2, allowed_tools=["read_document"])
    assert parsed2 == {
        "tool": "read_document",
        "arguments": {"doc_id": "123"},
    }

    # 3. Disallowed tool is rejected
    assert parse_and_repair_tool_call(raw2, allowed_tools=["web_search"]) is None


def test_parse_and_repair_tool_calls_multiple_and_sequential():
    # Multiple <tool_call> blocks
    multi_tags = (
        '<tool_call>{"name": "tool_a", "arguments": {"x": 1}}</tool_call>\n'
        '<tool_call>{"name": "tool_b", "arguments": {"y": 2}}</tool_call>'
    )
    res_tags = parse_and_repair_tool_calls(multi_tags)
    assert res_tags == [
        {"tool": "tool_a", "arguments": {"x": 1}},
        {"tool": "tool_b", "arguments": {"y": 2}},
    ]

    # Sequential JSON objects without tags (verifies balanced scanner doesn't span across them)
    seq = (
        '{"tool": "tool_a", "arguments": {"code": "{ return 1; }"}} '
        '{"tool": "tool_b", "arguments": {"path": "foo.py",},}'
    )
    res_seq = parse_and_repair_tool_calls(seq)
    assert res_seq == [
        {"tool": "tool_a", "arguments": {"code": "{ return 1; }"}},
        {"tool": "tool_b", "arguments": {"path": "foo.py"}},
    ]

    # OpenAI function object style inside JSON array
    arr = '[{"type": "function", "function": {"name": "tool_a", "arguments": "{\\"k\\": 9}"}}]'
    res_arr = parse_and_repair_tool_calls(arr, allowed_tools=["tool_a"])
    assert res_arr == [{"tool": "tool_a", "arguments": {"k": 9}}]


def test_tool_loop_circuit_breaker_trips_on_identical_or_max_calls():
    breaker = ToolLoopCircuitBreaker(max_identical=3, max_total=8)

    assert breaker.record_call("web_search", {"q": "same"})["tripped"] is False
    assert breaker.record_call("web_search", {"q": "same"})["tripped"] is False
    third = breaker.record_call("web_search", {"q": "same"})
    assert third["tripped"] is True
    assert "identical" in third["reason"]

    breaker.reset()
    for i in range(7):
        assert breaker.record_call("tool_a", {"step": i})["tripped"] is False
    eighth = breaker.record_call("tool_a", {"step": 7})
    assert eighth["tripped"] is True
    assert "maximum" in eighth["reason"] or "8" in eighth["reason"]
