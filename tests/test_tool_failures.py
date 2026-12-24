"""Family 4 — the tool boundary.

An MCP tool is a network call to another process. It can be missing, it can reject its
arguments, it can raise, and it can hand back half a megabyte of JSON that then rides
along in conversation history for the rest of the session.
"""

import pytest

from agent import load_tools, safe_tool_result
from fakes import OVERSIZED_RESULT, FailingToolLoader, FakeTool


async def test_unreachable_mcp_server_fails_loudly():
    """The tempting bug is `except: return []`.

    An agent with zero tools still answers. It answers operational questions about seat
    counts and access policies with total confidence and no lookup — which is strictly
    worse than crashing, because nobody notices.
    """

    with pytest.raises(Exception):
        await load_tools(loader=FailingToolLoader())


async def test_a_raising_tool_becomes_a_result_not_a_crash():
    """The model can recover from a tool that failed. It cannot recover from a traceback."""

    tool = FakeTool("get_employee", raises=RuntimeError("sqlite is locked"))

    result = await safe_tool_result(tool, {"employee_id": 4})

    assert "error" in str(result).lower()


async def test_oversized_tool_result_is_truncated_before_it_enters_history():
    """400 kB of JSON is not a result, it is a context leak with a return value."""

    tool = FakeTool("search_knowledge_base", result=OVERSIZED_RESULT)

    result = await safe_tool_result(tool, {"query": "vpn"})

    assert len(str(result)) < 10_000
    assert "truncat" in str(result).lower(), "a silent truncation is a silent data loss"


async def test_empty_result_is_distinguishable_from_a_failed_lookup():
    """"No rows matched" and "the lookup broke" must not render identically."""

    empty = await safe_tool_result(FakeTool("list_employee_tickets", result=""), {})
    broken = await safe_tool_result(FakeTool("list_employee_tickets", raises=RuntimeError("boom")), {})

    assert str(empty) != str(broken)


async def test_invalid_arguments_are_rejected_before_the_tool_runs():
    """Validate at the boundary, so a bad argument costs nothing downstream."""

    tool = FakeTool("get_employee")

    await safe_tool_result(tool, {"employee_id": None})

    assert tool.calls == [], "the tool must not be invoked with invalid arguments"
