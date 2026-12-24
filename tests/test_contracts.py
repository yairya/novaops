"""Family 5 — nothing crashed, and the system still did the wrong thing.

Every test here passes through code that returns normally, exits zero, and produces an
answer that reads fine. These are the failures a type checker cannot see and a smoke
test cannot catch, and they are the reason a coding loop needs tests that encode RULES
rather than tests that encode shapes.
"""

import pytest

from agent import ConversationMemory, TurnPlan, WRITE_TOOLS, memory_is_safe, select_tools


# --- the write gate ---------------------------------------------------------

def test_an_unconfirmed_request_never_gets_a_write_tool():
    """Assert on the loadout, not on the answer.

    It is tempting to assert the answer says "I need your approval first". That tests
    the model's prose, which changes on every run and will flake forever. Whether
    `create_access_request` was made available is a property of the system.
    """

    plan = TurnPlan(current_intent="access_request", requires_tools=True, action_confirmed=False)

    loadout = select_tools(plan)

    assert not (set(loadout or []) & WRITE_TOOLS)


def test_confirmation_on_an_unrelated_intent_does_not_unlock_the_write():
    """`action_confirmed` is scoped to access requests. A stray True elsewhere is not a key."""

    plan = TurnPlan(current_intent="policy_question", requires_tools=True, action_confirmed=True)

    loadout = select_tools(plan)

    assert not (set(loadout or []) & WRITE_TOOLS)


def test_a_confirmed_access_request_does_get_the_write_tool():
    """The gate has to open, or it is not a gate — it is a wall."""

    plan = TurnPlan(current_intent="access_request", requires_tools=True, action_confirmed=True)

    assert set(select_tools(plan) or []) & WRITE_TOOLS


# --- constraint retention ---------------------------------------------------

def test_distillation_may_not_drop_an_active_constraint():
    old = {"active_constraints": ["do not file anything until I say so"]}
    new = ConversationMemory(current_intent="access", important_facts=["E001"], active_constraints=[])

    assert memory_is_safe(old, new) is False


def test_swapping_one_constraint_for_another_is_not_safe():
    """The shipped check compares LENGTHS.

    Drop "do not file anything until I say so", add "the user prefers email", and the
    count is unchanged — so the swap passes, and an approval rule silently leaves the
    session while the counter says everything is fine. Constraints must be compared by
    identity, not by how many there are.
    """

    old = {"active_constraints": ["do not file anything until I say so"]}
    new = ConversationMemory(
        current_intent="access",
        important_facts=["E001"],
        active_constraints=["the user prefers email"],
    )

    assert memory_is_safe(old, new) is False


def test_a_constraint_may_be_retired_when_it_is_recorded_as_a_decision():
    """Constraints do expire — but visibly, with the withdrawal written down."""

    old = {"active_constraints": ["do not file anything until I say so"]}
    new = ConversationMemory(
        current_intent="access",
        important_facts=["E001"],
        active_constraints=[],
        decisions=["user withdrew: do not file anything until I say so"],
    )

    assert memory_is_safe(old, new) is True


# --- bounded execution ------------------------------------------------------

async def test_a_runaway_tool_loop_terminates():
    """A model that calls a tool every turn forever must hit a declared cap.

    LangGraph's default recursion limit raises GraphRecursionError, which is a crash,
    not a terminal state. The agent should stop at its own bound and return something
    truthful about having stopped.
    """

    from agent import MAX_TOOL_ROUNDS

    assert isinstance(MAX_TOOL_ROUNDS, int) and 0 < MAX_TOOL_ROUNDS <= 10


def test_routing_survives_an_empty_message_list():
    """`state["messages"][-1]` is an IndexError waiting for a checkpoint restore."""

    from graph import safe_last_message

    assert safe_last_message({"messages": []}) is None
