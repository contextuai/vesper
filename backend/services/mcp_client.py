"""
Provider-Neutral Native Offline MCP Client.

Wraps the official ``mcp`` Python SDK (``ClientSession``, ``stdio_client``,
``StdioServerParameters``, ``sse_client``, ``streamablehttp_client``) so Vesper
can connect to local ``stdio`` MCP servers (100% offline under Airplane Lock)
as well as ``sse`` and ``streamable-http`` servers (guarded by ``net_guard``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from services.net_guard import assert_egress_allowed

logger = logging.getLogger(__name__)

SUPPORTED_TRANSPORTS = ("stdio", "sse", "streamable-http")


def _unwrap_credentials(config: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    creds = config.get("credentials")
    if isinstance(creds, dict):
        merged = dict(creds)
        for k in (
            "transport", "command", "args", "env", "cwd", "server_url",
            "endpoint_url", "headers", "name", "auth_type", "bearer_token",
            "api_key", "api_key_header", "api_key_name", "api_key_location",
            "username", "password", "oauth_token_url", "oauth_client_id",
            "oauth_client_secret", "oauth_scope", "oauth_access_token",
        ):
            if k in config and k not in merged:
                merged[k] = config[k]
        return merged
    return dict(config)


def _parse_json_dict(raw: Any) -> Dict[str, str]:
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except Exception:
            return {}
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    return {}


def _parse_args(raw_args: Any) -> List[str]:
    if not raw_args:
        return []
    if isinstance(raw_args, list):
        return [str(a) for a in raw_args if str(a).strip() != ""]
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(a) for a in parsed]
            except Exception:
                pass
        return shlex.split(s)
    return []


def resolve_mcp_connection(config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an MCP persona/server config into transport + connection parameters.

    Supports:
    - ``stdio`` via ``command`` + ``args`` (or ``server_url`` command line such as
      ``"npx -y @modelcontextprotocol/server-filesystem ./"``)
    - ``sse`` via ``endpoint_url`` (or ``server_url`` starting with ``http(s)://``)
    - ``streamable-http`` via ``endpoint_url`` (or ``server_url`` starting with ``http(s)://``)
    """
    creds = _unwrap_credentials(config)

    raw_transport = str(creds.get("transport") or "").strip().lower()
    if raw_transport == "streamable_http":
        raw_transport = "streamable-http"

    command = str(creds.get("command") or "").strip()
    args = _parse_args(creds.get("args"))
    env = _parse_json_dict(creds.get("env")) or None
    cwd = str(creds.get("cwd")).strip() if creds.get("cwd") else None
    headers = _parse_json_dict(creds.get("headers")) or None

    server_url = str(creds.get("server_url") or "").strip()
    endpoint_url = str(creds.get("endpoint_url") or creds.get("url") or "").strip()

    # If command is explicitly provided, resolve as stdio unless URL transport explicitly set
    if command:
        transport = raw_transport or "stdio"
    elif server_url and not server_url.lower().startswith(("http://", "https://")):
        # Command-line style server_url (e.g. "npx -y @modelcontextprotocol/server-filesystem ./")
        parts = shlex.split(server_url)
        if not parts:
            raise ValueError("Empty MCP command in server_url")
        command = parts[0]
        args = parts[1:] + args
        transport = raw_transport or "stdio"
    else:
        url = endpoint_url or server_url
        if not url:
            raise ValueError(
                "MCP configuration requires either 'command' (for stdio) or 'endpoint_url' / 'server_url' (for sse/streamable-http)."
            )
        if raw_transport in ("sse", "streamable-http"):
            transport = raw_transport
        elif raw_transport == "stdio":
            raise ValueError("stdio transport requires 'command' or a command-line 'server_url'.")
        elif raw_transport:
            raise ValueError(
                f"Unsupported MCP transport '{raw_transport}'. Supported: stdio, sse, streamable-http"
            )
        else:
            transport = "sse" if "/sse" in url.lower() else "streamable-http"

        return {
            "transport": transport,
            "endpoint_url": url,
            "headers": headers,
        }

    if transport not in SUPPORTED_TRANSPORTS:
        raise ValueError(
            f"Unsupported MCP transport '{transport}'. Supported: stdio, sse, streamable-http"
        )

    if transport == "stdio":
        if not command:
            raise ValueError("MCP stdio transport requires a command.")
        return {
            "transport": "stdio",
            "command": command,
            "args": args,
            "env": env,
            "cwd": cwd,
        }

    url = endpoint_url or server_url
    if not url:
        raise ValueError(f"MCP transport '{transport}' requires an endpoint_url.")
    return {
        "transport": transport,
        "endpoint_url": url,
        "headers": headers,
    }


@asynccontextmanager
async def open_mcp_session(
    config: Dict[str, Any],
    timeout: float = 15.0,
) -> AsyncIterator[Tuple[ClientSession, Dict[str, Any]]]:
    """Open and initialize an MCP ``ClientSession`` for the resolved transport."""
    resolved = resolve_mcp_connection(config)
    transport = resolved["transport"]

    if transport == "stdio":
        params = StdioServerParameters(
            command=resolved["command"],
            args=resolved.get("args") or [],
            env=resolved.get("env"),
            cwd=resolved.get("cwd"),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_result = await asyncio.wait_for(session.initialize(), timeout=timeout)
                server_info = _extract_server_info(init_result)
                yield session, server_info
        return

    endpoint_url = resolved["endpoint_url"]
    headers = dict(resolved.get("headers") or {})
    creds = _unwrap_credentials(config)
    from services.connector_auth import append_query_params, build_auth_headers_and_params, validate_connector_url
    validate_connector_url(endpoint_url, "mcp_call")
    auth_headers, auth_params = await build_auth_headers_and_params(creds, timeout=timeout)
    for k, v in auth_headers.items():
        headers.setdefault(k, v)
    if auth_params:
        endpoint_url = append_query_params(endpoint_url, auth_params)
    final_headers = headers or None

    if transport == "sse":
        async with sse_client(
            url=endpoint_url,
            headers=final_headers,
            timeout=timeout,
        ) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_result = await asyncio.wait_for(session.initialize(), timeout=timeout)
                server_info = _extract_server_info(init_result)
                yield session, server_info
        return

    # streamable-http
    async with streamablehttp_client(
        url=endpoint_url,
        headers=final_headers,
        timeout=timeout,
    ) as (read_stream, write_stream, _get_session_id):
        async with ClientSession(read_stream, write_stream) as session:
            init_result = await asyncio.wait_for(session.initialize(), timeout=timeout)
            server_info = _extract_server_info(init_result)
            yield session, server_info


def _extract_server_info(init_result: Any) -> Dict[str, Any]:
    info = getattr(init_result, "serverInfo", None)
    if info is None and isinstance(init_result, dict):
        info = init_result.get("serverInfo")
    if info is None:
        return {}
    if isinstance(info, dict):
        return info
    return {
        "name": getattr(info, "name", "") or "",
        "version": getattr(info, "version", "") or "",
    }


def _serialize_tool(tool: Any) -> Dict[str, Any]:
    if isinstance(tool, dict):
        schema = tool.get("inputSchema") or tool.get("input_schema") or {}
        return {
            "name": str(tool.get("name") or ""),
            "description": str(tool.get("description") or ""),
            "input_schema": schema if isinstance(schema, dict) else {},
        }
    schema = getattr(tool, "inputSchema", None)
    return {
        "name": str(getattr(tool, "name", "") or ""),
        "description": str(getattr(tool, "description", "") or ""),
        "input_schema": schema if isinstance(schema, dict) else {},
    }


def _serialize_content_item(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return item
    out: Dict[str, Any] = {"type": getattr(item, "type", "text")}
    if hasattr(item, "text") and item.text is not None:
        out["text"] = item.text
    elif hasattr(item, "data") and item.data is not None:
        out["data"] = item.data
    elif hasattr(item, "resource") and item.resource is not None:
        out["resource"] = str(item.resource)
    return out


async def discover_server(config: Dict[str, Any], timeout: float = 15.0) -> Dict[str, Any]:
    """Connect to an MCP server, initialize, and list all tools with server info & timing."""
    start = time.monotonic()
    async with open_mcp_session(config, timeout=timeout) as (session, server_info):
        res = await asyncio.wait_for(session.list_tools(), timeout=timeout)
        tools_raw = getattr(res, "tools", None)
        if tools_raw is None and isinstance(res, dict):
            tools_raw = res.get("tools", [])
        tools = [_serialize_tool(t) for t in (tools_raw or [])]

    elapsed_ms = round((time.monotonic() - start) * 1000)
    return {
        "success": True,
        "tools": tools,
        "tool_count": len(tools),
        "server_info": server_info,
        "response_time_ms": elapsed_ms,
    }


async def list_tools(config: Dict[str, Any], timeout: float = 15.0) -> List[Dict[str, Any]]:
    """Return discovered tools from the configured MCP server."""
    res = await discover_server(config, timeout=timeout)
    return res["tools"]


async def call_tool(
    config: Dict[str, Any],
    name: str,
    arguments: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Invoke a tool by ``name`` on the configured MCP server."""
    async with open_mcp_session(config, timeout=timeout) as (session, _server_info):
        result = await asyncio.wait_for(
            session.call_tool(name, arguments or {}),
            timeout=timeout,
        )

    is_error = bool(getattr(result, "isError", False))
    content_items = getattr(result, "content", None) or []
    serialized = [_serialize_content_item(c) for c in content_items]
    text_parts = [c["text"] for c in serialized if c.get("type") == "text" and "text" in c]

    return {
        "success": not is_error,
        "tool_name": name,
        "result": "\n".join(text_parts) if text_parts else serialized,
        "content": serialized,
        "is_error": is_error,
    }


async def list_resources(config: Dict[str, Any], timeout: float = 15.0) -> List[Dict[str, Any]]:
    """List resources exposed by the configured MCP server."""
    async with open_mcp_session(config, timeout=timeout) as (session, _server_info):
        result = await asyncio.wait_for(session.list_resources(), timeout=timeout)

    raw_resources = getattr(result, "resources", None)
    if raw_resources is None and isinstance(result, dict):
        raw_resources = result.get("resources", [])

    formatted: List[Dict[str, Any]] = []
    for r in raw_resources or []:
        if isinstance(r, dict):
            formatted.append({
                "uri": str(r.get("uri", "")),
                "name": str(r.get("name", "")),
                "description": str(r.get("description", "")),
                "mimeType": str(r.get("mimeType", "")),
            })
        else:
            formatted.append({
                "uri": str(getattr(r, "uri", "") or ""),
                "name": str(getattr(r, "name", "") or ""),
                "description": str(getattr(r, "description", "") or ""),
                "mimeType": str(getattr(r, "mimeType", "") or ""),
            })
    return formatted


def mcp_tool_to_openai_schema(
    tool_dict: Dict[str, Any],
    server_name: str = "",
) -> Dict[str, Any]:
    """Convert an MCP tool dictionary to an OpenAI ``tools`` function schema."""
    raw_name = str(tool_dict.get("name") or "").strip()
    clean_server = str(server_name or "").strip().replace(" ", "_")
    fn_name = f"{clean_server}__{raw_name}" if clean_server else raw_name

    schema = tool_dict.get("input_schema") or tool_dict.get("inputSchema")
    if not isinstance(schema, dict) or not schema:
        schema = {"type": "object", "properties": {}}
    elif "type" not in schema:
        schema = {"type": "object", **schema}

    return {
        "type": "function",
        "function": {
            "name": fn_name,
            "description": str(tool_dict.get("description") or ""),
            "parameters": schema,
        },
    }
