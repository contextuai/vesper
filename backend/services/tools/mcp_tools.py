"""
Provider-Neutral MCP (Model Context Protocol) Server tools.

Delegates connection lifecycle, tool discovery, resource listing, and tool
invocation to ``services.mcp_client`` (backed by the official ``mcp`` Python SDK)
for ``stdio``, ``sse``, and ``streamable-http`` transports.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from services import mcp_client

logger = logging.getLogger(__name__)


class MCPTools:
    """MCP Server connector delegating to ``services.mcp_client``."""

    def __init__(
        self,
        persona_id: str,
        credentials: Dict[str, Any],
        tool_policy: Optional[Dict[str, Any]] = None,
    ):
        """Initialize MCP tools with connection credentials and optional tool policy.

        Args:
            persona_id: Unique persona identifier.
            credentials: MCP server connection details (``command``/``args`` or
                ``server_url`` for stdio; ``endpoint_url``/``transport``/``headers``
                for sse / streamable-http).
            tool_policy: Optional allow/block policy dict.
        """
        self.persona_id = persona_id
        self.credentials = credentials or {}
        self.tool_policy = tool_policy or {}
        self.endpoint_url = str(
            self.credentials.get("endpoint_url")
            or self.credentials.get("server_url")
            or ""
        )
        self.transport = str(self.credentials.get("transport") or "").strip().lower() or "auto"
        self.custom_headers = self.credentials.get("headers", {})

        logger.info(
            "MCPTools initialized for persona %s (transport=%s)",
            persona_id,
            self.transport,
        )

    def get_tools(self) -> List[Any]:
        """Return provider-neutral MCP tool callables."""
        return [
            self.discover_tools,
            self.call_mcp_tool,
            self.list_resources,
        ]

    def get_mcp_server_config(self) -> Dict[str, Any]:
        """Return normalized MCP server configuration dict."""
        return dict(self.credentials)

    async def get_openai_tools(self, server_name: str = "") -> List[Dict[str, Any]]:
        """Discover tools from the MCP server and return allowed OpenAI tool schemas."""
        from services.connector_auth import is_tool_allowed

        res = await self.discover_tools()
        if not res.get("success"):
            return []
        return [
            mcp_client.mcp_tool_to_openai_schema(t, server_name=server_name)
            for t in res.get("tools", [])
            if is_tool_allowed(str(t.get("name") or ""), self.tool_policy)
        ]

    async def discover_tools(self) -> Dict[str, Any]:
        """Discover available tools from the connected MCP server."""
        from services.connector_auth import is_tool_allowed

        try:
            res = await mcp_client.discover_server(self.credentials)
            if res.get("success") and self.tool_policy:
                filtered = [
                    t for t in res.get("tools", [])
                    if is_tool_allowed(str(t.get("name") or ""), self.tool_policy)
                ]
                return {**res, "tools": filtered, "tool_count": len(filtered)}
            return res
        except Exception as e:
            logger.error("Error discovering MCP tools: %s", e, exc_info=True)
            return {
                "success": False,
                "error": f"Failed to discover tools: {str(e)}",
                "tools": [],
                "tool_count": 0,
            }

    async def call_mcp_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Call a specific tool on the MCP server."""
        from services.connector_auth import is_tool_allowed

        if not is_tool_allowed(tool_name, self.tool_policy):
            return {
                "success": False,
                "tool_name": tool_name,
                "error": f"Tool '{tool_name}' is blocked by connector policy.",
            }
        try:
            return await mcp_client.call_tool(self.credentials, tool_name, arguments or {})
        except Exception as e:
            logger.error("Error calling MCP tool '%s': %s", tool_name, e, exc_info=True)
            return {
                "success": False,
                "tool_name": tool_name,
                "error": f"Failed to call tool: {str(e)}",
            }

    async def list_resources(self) -> Dict[str, Any]:
        """List resources available from the MCP server."""
        try:
            formatted = await mcp_client.list_resources(self.credentials)
            return {
                "success": True,
                "resources": formatted,
                "count": len(formatted),
            }
        except Exception as e:
            logger.error("Error listing MCP resources: %s", e, exc_info=True)
            return {
                "success": False,
                "error": f"Failed to list resources: {str(e)}",
                "resources": [],
                "count": 0,
            }
