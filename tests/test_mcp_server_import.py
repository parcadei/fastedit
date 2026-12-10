"""Import-level smoke tests for the MCP server surface (issue #8 regression gate).

VAL-MCP-001: importing ``fastedit.mcp.server`` must succeed under the mcp SDK
v2 API with no live server, backend model files, or tldr on PATH. Lifespan
never fires at import time and ``MLXEngine`` is lazy, so no inference engine
is loaded here — this locks the "server code imports clean" invariant that
issue #8 broke when the SDK moved to v2.

VAL-MCP-002: importing the tool modules registers all 12 tools on the shared
server instance (tools_ast: 6, tools_edit: 3, tools_read: 3). A non-trivial
count assertion catches decorators silently no-oping under a future SDK
change.
"""

from __future__ import annotations

EXPECTED_TOOLS = {
    "fast_delete",
    "fast_move",
    "fast_rename",
    "fast_rename_all",
    "fast_undo",
    "fast_move_to_file",
    "fast_edit",
    "fast_batch_edit",
    "fast_multi_edit",
    "fast_read",
    "fast_search",
    "fast_diff",
}

# Tools whose implementation reads request-scoped state (backups, snapshots,
# locks) via ``ctx.request_context.lifespan_context``. mcp SDK v2 injects the
# Context into a parameter annotated with it; pure file readers need none.
TOOLS_REQUIRING_CONTEXT = {
    "fast_delete",
    "fast_move",
    "fast_rename",
    "fast_rename_all",
    "fast_undo",
    "fast_move_to_file",
    "fast_edit",
    "fast_batch_edit",
    "fast_multi_edit",
    "fast_diff",
}


def test_server_module_imports_cleanly():
    from fastedit.mcp import server

    assert server.mcp is not None


def test_tool_modules_register_all_tools():
    from fastedit.mcp import server, tools_ast, tools_edit, tools_read  # noqa: F401

    registered = {tool.name for tool in server.mcp._tool_manager.list_tools()}

    assert EXPECTED_TOOLS <= registered, f"missing tools: {EXPECTED_TOOLS - registered}"
    assert len(registered) >= len(EXPECTED_TOOLS)


def test_tools_expose_injectable_context():
    """Every context-consuming tool must declare a Context-annotated parameter.

    v2 dropped ``mcp.get_context()``; tools receive context by signature
    injection (a param annotated with ``Context``). A missing annotation
    makes the tool crash at call time with
    ``AttributeError: 'MCPServer' object has no attribute 'get_context'``
    — the regression gate for that failure mode.
    """
    from mcp.server.mcpserver.utilities.context_injection import find_context_parameter

    from fastedit.mcp import tools_ast, tools_edit, tools_read

    fns = {
        name: getattr(mod, name)
        for mod in (tools_ast, tools_edit, tools_read)
        for name in TOOLS_REQUIRING_CONTEXT
        if hasattr(mod, name)
    }
    assert set(fns) == TOOLS_REQUIRING_CONTEXT

    for tool_name, fn in fns.items():
        param = find_context_parameter(fn)
        assert param is not None, (
            f"{tool_name} has no injectable Context parameter"
        )