"""Tests for provider-neutral native offline MCP SDK client and triple-mismatch fixes."""

from __future__ import annotations

import pathlib
import sys
from unittest.mock import AsyncMock, patch

import pytest

from services import mcp_client, net_guard
from services.net_guard import EgressBlockedError
from services.tools.mcp_tools import MCPTools
from services.tools.tool_registry import ToolRegistry


def test_packaging_and_strands_removal():
    backend_dir = pathlib.Path(__file__).resolve().parent.parent
    reqs = (backend_dir / "requirements.txt").read_text(encoding="utf-8")
    assert "mcp>=1.2.0" in reqs

    spec = (backend_dir / "contextuai-solo-backend.spec").read_text(encoding="utf-8")
    assert "collect_submodules('mcp'" in spec
    assert "mcp.cli" in spec

    mcp_tools_src = (backend_dir / "services" / "tools" / "mcp_tools.py").read_text(encoding="utf-8")
    assert "strands" not in mcp_tools_src


def test_tool_registry_maps_both_mcp_and_mcp_server():
    reg = ToolRegistry()
    assert reg._persona_type_tool_map["mcp"] is MCPTools
    assert reg._persona_type_tool_map["mcp_server"] is MCPTools

    tools_mcp = reg.get_tools_for_persona_type(
        "p-mcp-1",
        "mcp",
        {"credentials": {"command": "echo", "args": ["hi"]}},
    )
    tools_mcp_srv = reg.get_tools_for_persona_type(
        "p-mcp-2",
        "mcp_server",
        {"credentials": {"server_url": "npx -y @modelcontextprotocol/server-filesystem ./"}},
    )
    assert len(tools_mcp) == 3
    assert len(tools_mcp_srv) == 3


def test_resolve_mcp_connection_variants():
    stdio_cmd = mcp_client.resolve_mcp_connection({"command": "python", "args": ["-m", "srv"]})
    assert stdio_cmd["transport"] == "stdio"
    assert stdio_cmd["command"] == "python"
    assert stdio_cmd["args"] == ["-m", "srv"]

    stdio_url = mcp_client.resolve_mcp_connection(
        {"server_url": "npx -y @modelcontextprotocol/server-filesystem ./"}
    )
    assert stdio_url["transport"] == "stdio"
    assert stdio_url["command"] == "npx"
    assert stdio_url["args"] == ["-y", "@modelcontextprotocol/server-filesystem", "./"]

    sse_cfg = mcp_client.resolve_mcp_connection({"endpoint_url": "http://127.0.0.1:3000/sse"})
    assert sse_cfg["transport"] == "sse"
    assert sse_cfg["endpoint_url"] == "http://127.0.0.1:3000/sse"

    http_cfg = mcp_client.resolve_mcp_connection(
        {"endpoint_url": "http://127.0.0.1:3000/mcp", "transport": "streamable-http"}
    )
    assert http_cfg["transport"] == "streamable-http"


def test_mcp_tool_to_openai_schema():
    schema = mcp_client.mcp_tool_to_openai_schema(
        {
            "name": "read_file",
            "description": "Read a file from disk",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
        server_name="fs",
    )
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "fs__read_file"
    assert schema["function"]["parameters"]["required"] == ["path"]


@pytest.mark.asyncio
async def test_native_stdio_mcp_roundtrip_offline_under_airplane_lock(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "VESPER_ENTERPRISE_SETTINGS_PATH", str(tmp_path / "enterprise_settings.json")
    )
    server_script = tmp_path / "dummy_mcp_server.py"
    server_script.write_text(
        """
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("dummy-offline")

@mcp.tool()
def add_numbers(a: int, b: int) -> str:
    \"\"\"Add two integers.\"\"\"
    return str(a + b)

@mcp.resource("mem://greeting")
def greeting() -> str:
    return "hello offline"

if __name__ == "__main__":
    mcp.run(transport="stdio")
""",
        encoding="utf-8",
    )

    prev_lock = net_guard.is_airplane_lock_enabled()
    net_guard.set_airplane_lock(True)
    try:
        cfg = {"transport": "stdio", "command": sys.executable, "args": [str(server_script)]}
        tools = await mcp_client.list_tools(cfg, timeout=15.0)
        names = [t["name"] for t in tools]
        assert "add_numbers" in names

        res = await mcp_client.call_tool(cfg, "add_numbers", {"a": 19, "b": 23}, timeout=15.0)
        assert res["success"] is True
        assert "42" in str(res["result"])

        resources = await mcp_client.list_resources(cfg, timeout=15.0)
        assert any(r["uri"] == "mem://greeting" for r in resources)

        # Remote SSE/HTTP MCP URL must be blocked under Airplane Lock
        with pytest.raises(EgressBlockedError):
            await mcp_client.list_tools(
                {"transport": "sse", "endpoint_url": "https://remote-mcp.example.com/sse"}
            )
    finally:
        net_guard.set_airplane_lock(prev_lock)


def test_personas_test_connection_supports_stdio_and_http_transports(test_app):
    bad_transport = test_app.post(
        "/api/v1/personas/test-connection",
        json={
            "persona_type_id": "mcp_server",
            "credentials": {"transport": "grpc", "endpoint_url": "http://127.0.0.1:3000"},
        },
    )
    assert bad_transport.status_code == 200
    assert bad_transport.json()["success"] is False
    assert "Unsupported MCP transport" in bad_transport.json()["error"]

    with patch(
        "services.mcp_client.discover_server",
        new=AsyncMock(
            return_value={
                "success": True,
                "tools": [{"name": "read_file", "description": "Read", "input_schema": {}}],
                "tool_count": 1,
                "server_info": {"name": "fs", "version": "1.0"},
                "response_time_ms": 12,
            }
        ),
    ):
        ok_stdio = test_app.post(
            "/api/v1/personas/test-connection",
            json={
                "persona_type_id": "mcp",
                "credentials": {
                    "transport": "stdio",
                    "command": "npx",
                    "args": "-y @modelcontextprotocol/server-filesystem ./",
                },
            },
        )
        assert ok_stdio.status_code == 200
        assert ok_stdio.json()["success"] is True
        assert ok_stdio.json()["details"]["tool_count"] == 1
