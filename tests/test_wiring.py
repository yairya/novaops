"""Family 6 — the helper exists, and nothing calls it.

This family was not designed. It was DISCOVERED, by running the loop: a twelve-turn run
produced `parse_with_repair`, `call_with_retry`, tests for both, and a fully green gate —
while `plan_turn` still read `result["parsed"] or TurnPlan(...)` exactly as it always
had. Every other test passed because every other test imports the helper and calls it
directly. None of them asked whether the agent does.

Defining a function is not adopting it. If your suite only ever exercises helpers in
isolation, "green" means the parts exist, not that the system uses them — and the bug you
set out to fix is still in production.

These tests read the source rather than running the graph. Booting the real graph needs a
model, an MCP server and a checkpointer, which would put this suite back on the network
and price it out of the loop. The trade-off is honest: this checks that the call is
written, not that it executes.
"""

import ast
import pytest

from conftest import AGENT_DIR


def calls_within(source: str, function_name: str) -> set[str]:
    """Every function name called inside `function_name`, at any nesting depth.

    The graph's nodes are closures defined inside `build_graph`, so a plain module-level
    walk would miss them entirely.
    """

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            return {
                inner.func.id if isinstance(inner.func, ast.Name) else getattr(inner.func, "attr", "")
                for inner in ast.walk(node)
                if isinstance(inner, ast.Call)
            }
    raise AssertionError(f"{function_name} not found — did it get renamed?")


@pytest.fixture(scope="module")
def graph_source() -> str:
    return (AGENT_DIR / "graph.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("node", ["plan_turn", "distil"])
def test_structured_output_nodes_go_through_the_repair_path(graph_source, node):
    """The two silent fallbacks are the reason this lesson exists. Wire them."""

    assert "parse_with_repair" in calls_within(graph_source, node), (
        f"{node} still calls the model directly — a parse failure is silently a default"
    )


def test_the_answer_call_goes_through_the_retry_path(graph_source):
    """A retry policy nothing routes through is a retry policy in name only."""

    assert "call_with_retry" in calls_within(graph_source, "call_model"), (
        "call_model still calls the model directly — one 429 ends the run"
    )


def test_routing_uses_the_safe_accessor(graph_source):
    assert "safe_last_message" in calls_within(graph_source, "route"), (
        "route still indexes messages[-1] directly"
    )


def test_the_langfuse_callback_survived_the_hardening(graph_source):
    """Nothing else asserts on observability, so a hardening pass can quietly drop it.

    Lesson 11 put it there and Lesson 14 ships it. `CLAUDE.md` says do not remove it;
    this is the test that means the instruction does not have to be believed.
    """

    assert "CallbackHandler" in graph_source, "the Langfuse callback was removed"
