"""Family 3 — the model returned something, and it does not fit the schema.

This family is where the shipped agent is weakest, and the weakness is invisible.

`plan_turn` reads `result["parsed"] or TurnPlan(current_intent="other", requires_tools=True)`.
Malformed JSON, a truncated response, a wrong enum, a missing field — all four arrive as
`parsed=None`, and all four silently become a valid-looking default plan. `distil` does
the same with `return {}`. Nothing raises. Nothing logs. The Langfuse trace of that run
looks completely healthy.

Falling back to a default is a defensible design. Doing it invisibly is not.
"""

import pytest

from agent import ConversationMemory, TurnPlan, parse_with_repair
from fakes import FakeStructuredModel, RepairableStructuredModel

TRUNCATED = '{"current_intent": "acce'
MALFORMED = '{"current_intent": '
WRONG_ENUM = '{"current_intent": "teleport", "requires_tools": true}'
MISSING_FIELD = '{"current_intent": "access_request"}'


@pytest.mark.parametrize("raw", [TRUNCATED, MALFORMED, WRONG_ENUM, MISSING_FIELD])
async def test_unparseable_output_is_repaired_once(raw):
    """One re-roll is worth a model call. Two is a loop with a nicer name."""

    model = RepairableStructuredModel(
        good=TurnPlan(current_intent="access_request", requires_tools=True),
        fail_times=1,
        raw=raw,
    )

    plan = await parse_with_repair(model, [], TurnPlan)

    assert plan.current_intent == "access_request"
    assert model.calls == 2, "expected exactly one repair attempt"


async def test_repair_budget_is_bounded():
    """A model that cannot produce the schema will not produce it on the ninth try."""

    model = RepairableStructuredModel(good=TurnPlan(current_intent="other", requires_tools=False), fail_times=99)

    with pytest.raises(Exception):
        await parse_with_repair(model, [], TurnPlan)

    assert model.calls <= 3, f"repair ran {model.calls} times; that is a loop, not a budget"


async def test_a_parse_failure_is_never_silent():
    """The core of the family.

    Whatever the agent does after exhausting its repair budget — raise, or fall back to
    a default — the caller must be able to TELL it happened. A default that is
    indistinguishable from a real plan is a lie the trace repeats.
    """

    model = FakeStructuredModel(parsed=None, raw=MALFORMED)

    with pytest.raises(Exception) as caught:
        await parse_with_repair(model, [], TurnPlan)

    assert "TurnPlan" in str(caught.value) or "parse" in str(caught.value).lower(), (
        "the failure must name what failed to parse"
    )


async def test_memory_parse_failure_surfaces_too():
    """`distil`'s `return {}` hides exactly the same failure on the memory path."""

    model = FakeStructuredModel(parsed=None, raw='{"facts": ')

    with pytest.raises(Exception):
        await parse_with_repair(model, [], ConversationMemory)
