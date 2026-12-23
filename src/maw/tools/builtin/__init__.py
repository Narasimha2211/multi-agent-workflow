"""Built-in tools."""

from __future__ import annotations

from maw.settings import Settings
from maw.tools.base import Tool
from maw.tools.builtin.calculator import Calculator
from maw.tools.builtin.files import ReadFile, WriteFile
from maw.tools.builtin.http import HttpFetch, HttpPost
from maw.tools.builtin.search import WebSearch
from maw.tools.net import SafeHttpClient
from maw.tools.registry import ToolRegistry


def create_registry(settings: Settings) -> ToolRegistry:
    """``web_search`` is left out when it has no key, so agents are not offered a tool that cannot work."""
    http = SafeHttpClient()
    tools: list[Tool] = [
        Calculator(),
        HttpFetch(http),
        HttpPost(http),
        ReadFile(settings.workspace_files_dir),
        WriteFile(settings.workspace_files_dir),
    ]
    if settings.tavily_api_key is not None:
        tools.append(WebSearch(settings.tavily_api_key))
    return ToolRegistry(tools)
