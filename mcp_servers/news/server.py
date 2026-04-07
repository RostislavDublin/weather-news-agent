"""
HackerNews MCP Server (stdio transport).

Uses the HN Algolia API - free, no API key required.
Run as a subprocess: python server.py

Tools:
  search_stories(query, limit)   - search by keyword
  get_stories(category, limit)   - top/new/ask/show/job
  get_story_info(story_id)       - details for a specific story
  get_user_info(username)        - public user profile
"""
from __future__ import annotations

import json

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("hackernews")

BASE_URL = "https://hn.algolia.com/api/v1"


# ---------------------------------------------------------------------------
# HN Algolia helpers
# ---------------------------------------------------------------------------

def _fmt_story(item: dict, basic: bool = True) -> dict:
    out: dict = {
        "id": item.get("objectID") or item.get("id"),
        "title": item.get("title"),
        "url": item.get("url"),
        "author": item.get("author"),
        "points": item.get("points"),
        "num_comments": item.get("num_comments"),
        "created_at": item.get("created_at"),
    }
    if not basic:
        out["story_text"] = item.get("story_text")
        out["hn_url"] = f"https://news.ycombinator.com/item?id={out['id']}"
    return out


async def _get(path: str, params: dict | None = None) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(f"{BASE_URL}{path}", params=params)
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def search_stories(query: str, limit: int = 10) -> str:
    """
    Search HackerNews stories by keyword.

    Args:
        query: Search query string
        limit: Maximum number of results (default 10, max 50)
    """
    try:
        limit = min(max(1, limit), 50)
        data = await _get("/search", {"query": query, "tags": "story", "hitsPerPage": limit})
        hits = data.get("hits", [])
        results = [_fmt_story(h) for h in hits]
        return json.dumps({"query": query, "count": len(results), "stories": results})
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def get_stories(category: str = "top", limit: int = 10) -> str:
    """
    Get latest HackerNews stories by category.

    Args:
        category: One of: top, new, ask, show, job (default: top)
        limit: Maximum number of results (default 10, max 50)
    """
    try:
        limit = min(max(1, limit), 50)
        tag_map = {
            "top": "front_page",
            "new": "story",
            "ask": "ask_hn",
            "show": "show_hn",
            "job": "job",
        }
        tag = tag_map.get(category.lower(), "front_page")
        data = await _get("/search_by_date", {"tags": tag, "hitsPerPage": limit})
        hits = data.get("hits", [])
        results = [_fmt_story(h) for h in hits]
        return json.dumps({"category": category, "count": len(results), "stories": results})
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def get_story_info(story_id: int) -> str:
    """
    Get detailed information about a specific HackerNews story.

    Args:
        story_id: The numeric HackerNews item ID
    """
    try:
        data = await _get(f"/items/{story_id}")
        return json.dumps(_fmt_story(data, basic=False))
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def get_user_info(username: str) -> str:
    """
    Get public profile information for a HackerNews user.

    Args:
        username: HackerNews username (case-sensitive)
    """
    try:
        data = await _get(f"/users/{username}")
        result = {
            "username": data.get("username"),
            "karma": data.get("karma"),
            "about": data.get("about"),
            "created_at": data.get("created_at"),
            "submission_count": data.get("submission_count"),
        }
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


if __name__ == "__main__":
    mcp.run(transport="stdio")
