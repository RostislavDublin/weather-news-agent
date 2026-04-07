"""
MCP hub - unified synchronous interface for tool listing and calling.

Demonstrates two MCP transport types (no API keys required anywhere):

  [HTTP transport] Swiss Weather - MeteoSwiss MCP Server (3rd-party hosted)
    URL: https://meteoswiss-mcp.ars.is/mcp
    Tools: meteoswissLocalForecast, meteoswissCurrentWeather, meteoswissStations,
           meteoswissPollenData, search, fetch
    Coverage: Switzerland only

  [stdio transport] Global Weather - our own FastMCP server (mcp_servers/weather/server.py)
    Tools: get_current_weather, get_weather_byDateTimeRange, get_air_quality
    Coverage: global (Open-Meteo API, no key required)

  [stdio transport] News - our own FastMCP server (mcp_servers/news/server.py)
    Tools: search_stories, get_stories, get_story_info, get_user_info
    Coverage: HackerNews (Algolia API, no key required)

Usage:
    hub = MCPHub()
    schemas = hub.list_tools()
    result  = hub.call_tool("get_current_weather", {"city": "Dublin"})
    result  = hub.call_tool("search_stories", {"query": "Python AI"})
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp.client.streamable_http import streamablehttp_client


def _run(coro):
    """Run async coroutine synchronously, compatible with Streamlit threads."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, coro)
            return future.result()
    else:
        return asyncio.run(coro)


# Root of module-3.4-agents-mcp/ (parent of this agent/ directory)
_ROOT = Path(__file__).parent.parent

# Internet-hosted MCP servers (Streamable HTTP transport)
_SERVERS_HTTP: dict[str, str] = {
    "swiss": "https://meteoswiss-mcp.ars.is/mcp",  # MeteoSwiss - real hosted server, no key
}

# Our own MCP servers (stdio subprocess transport)
# Each server is a Python script that runs FastMCP in stdio mode.
_SERVERS_STDIO: dict[str, StdioServerParameters] = {
    "weather": StdioServerParameters(
        command=sys.executable,
        args=[str(_ROOT / "mcp_servers" / "weather" / "server.py")],
    ),
    "news": StdioServerParameters(
        command=sys.executable,
        args=[str(_ROOT / "mcp_servers" / "news" / "server.py")],
    ),
}


class MCPHub:
    """
    Synchronous MCP client hub connecting to external MCP servers.

    Supports two transport types:
    - Streamable HTTP: connects to internet-hosted MCP servers (no local process)
    - stdio: runs a local MCP server as a child process

    No MCP tool code is imported locally - everything goes through the real
    MCP client/server wire format.
    """

    def __init__(self) -> None:
        # tool_name -> (server_name, transport)  where transport is "http" or "stdio"
        self._tool_routing: dict[str, tuple[str, str]] = {}
        self._schemas: list[dict] = []
        self._build_index()

    # ------------------------------------------------------------------
    # Public MCP-style API
    # ------------------------------------------------------------------

    def list_tools(self) -> list[dict]:
        """Return MCP-style tool schema dicts for all registered tools."""
        return self._schemas

    def call_tool(self, tool_name: str, args: dict) -> Any:
        """
        Call a named tool on the appropriate external MCP server.

        Routes to the correct server and transport type (HTTP or stdio),
        opens a fresh MCP ClientSession, calls the tool, and returns the result.
        """
        routing = self._tool_routing.get(tool_name)
        if routing is None:
            raise ValueError(
                f"Unknown tool '{tool_name}'. Available: {list(self._tool_routing)}"
            )
        server_name, transport = routing
        return _run(self._async_call(server_name, transport, tool_name, args))

    def tool_names(self) -> list[str]:
        return list(self._tool_routing)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_index(self) -> None:
        """Discover tools from all external servers and cache schemas + routing."""
        # Internet-hosted servers (Streamable HTTP)
        for server_name, url in _SERVERS_HTTP.items():
            try:
                tools = _run(self._async_list_tools_http(url))
                for tool in tools:
                    self._tool_routing[tool.name] = (server_name, "http")
                    self._schemas.append({
                        "server": server_name,
                        "transport": "http",
                        "url": url,
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema or {},
                    })
            except Exception as exc:
                print(f"Warning: could not connect to '{server_name}' HTTP MCP server: {exc}")

        # Local subprocess servers (stdio)
        for server_name, params in _SERVERS_STDIO.items():
            try:
                tools = _run(self._async_list_tools_stdio(params))
                for tool in tools:
                    self._tool_routing[tool.name] = (server_name, "stdio")
                    self._schemas.append({
                        "server": server_name,
                        "transport": "stdio",
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema or {},
                    })
            except Exception as exc:
                print(f"Warning: could not connect to '{server_name}' stdio MCP server: {exc}")

    async def _async_list_tools_http(self, url: str) -> list:
        async with streamablehttp_client(url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return result.tools

    async def _async_list_tools_stdio(self, params: StdioServerParameters) -> list:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return result.tools

    async def _async_call(
        self, server_name: str, transport: str, tool_name: str, args: dict
    ) -> Any:
        if transport == "http":
            url = _SERVERS_HTTP[server_name]
            async with streamablehttp_client(url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, args)
                    return self._parse_result(result)
        else:
            params = _SERVERS_STDIO[server_name]
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, args)
                    return self._parse_result(result)

    @staticmethod
    def _parse_result(result) -> Any:
        if not result.content:
            return {}
        text = result.content[0].text
        try:
            return json.loads(text)
        except (json.JSONDecodeError, AttributeError):
            return text
