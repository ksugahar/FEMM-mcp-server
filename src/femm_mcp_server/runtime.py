"""Small MCP runtime core; the tools live in tools.py."""
from __future__ import annotations

import functools
import inspect
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

SERVER_NAME = "femm-mcp-server"
SERVER_INSTRUCTIONS = (
    "Drive an installed FEMM 5 (femm-qt) for 2-D magnetics, electrostatics, heat flow and current flow.\n"
    "Read the guide first, every session: femm_inspect(queries=[{\"kind\": \"guide\"}]) returns the rules, "
    "the silent failures to watch for and the error ids.\n"
    "Order: femm_detect, femm_inspect, describe the case neutrally (femm_inspect case_schema), femm_check_case, "
    "femm_build_case, femm_run_case(confirm=true), femm_read_results. femm_check_contract runs closed-form benchmarks.\n"
    "Every live run starts its own headless FEMM on a fresh port in an isolated child process and removes only "
    "the FEMM processes it created. FEMM itself is never bundled; install it from its upstream release."
)

_EXPECTED_FAILURES = (ValueError, FileNotFoundError, NotADirectoryError)


def _as_tool_errors(fn: Callable[..., Any]) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def wrapped_async(*args: Any, **kwargs: Any) -> Any:
            try:
                return await fn(*args, **kwargs)
            except _EXPECTED_FAILURES as exc:
                raise ToolError(str(exc)) from exc
        return wrapped_async

    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except _EXPECTED_FAILURES as exc:
            raise ToolError(str(exc)) from exc
    return wrapped


class FemmServer(MCPServer):
    """MCPServer whose tools report invalid input to the client instead of hiding it."""

    def tool(self, *args: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        register = super().tool(*args, **kwargs)

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            register(_as_tool_errors(fn))
            return fn
        return decorator


from . import __version__

mcp = FemmServer(SERVER_NAME, instructions=SERVER_INSTRUCTIONS, version=__version__)
