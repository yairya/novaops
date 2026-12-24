"""The NovaOps agent, supplied whole: provider seams plus the context policy.

This is Lesson 10's finished Stage 3 agent — its `00-agent-shared/agent.py`,
`stage02_policy.py` and `stage03_policy.py` in one file. Lesson 10 split them because
four stages shared the seams and each stage had to show what it ADDED; Lesson 11 runs
one finished agent, so the split buys nothing and costs three file hops.

Nothing here is new and nothing here needs changing. Read it if you want to know what
the traces are showing you; skip it if you did Lesson 10. It imports no observability
of any kind — the three lines that add it live next door in graph.py, on the last line
of `build_graph`, and nothing in this file had to change for them to work.

    1. PROVIDER SEAMS         model, tools, system prompt — the swap point
    2. CONTEXT PROJECTIONS    state -> what actually gets sent
    3. TOOL ACCESS POLICY     which schemas this turn may see
    4. THE TURN PLAN          the planner's structured output
    5. DURABLE MEMORY         what survives when the messages do not
    6. STATE -> CONTEXT       the four prompt builders the graph calls

One deletion is worth noticing. Lesson 10 wrapped every model call in
`invoke_answer` / `invoke_structured`, whose whole job was to price the call and
narrate it to the console. Those wrappers are gone: the graph calls the model
directly, and the callback bound in graph.py records the same facts — prompt,
response, token counts, latency — without a single call site mentioning it.
"""

import json
import os
from typing import Literal

from llm import get_model  # project: the ONE model function (agent/llm.py)
from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field
from resilience import (  # Lesson 11
    StructuredOutputError,
    call_with_retry,
    parse_with_repair,
    safe_tool_result,
    should_retry,
)

load_dotenv(find_dotenv())


# 1. PROVIDER SEAMS ----------------------------------------------------------

MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.amazon.nova-2-lite-v1:0")
REGION = os.environ.get("AWS_REGION", "us-east-1")
MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:9877/mcp")

ASSISTANT_PROMPT = (
    "You are the NovaOps internal assistant, helping IT and HR staff with employee "
    "operations. Ground every answer in what the tools and the provided context "
    "actually say — never invent an employee, a seat count, or a policy rule.\n"
    "Work to these rules:\n"
    "- Answer the user's CURRENT request. If they changed subject or closed a topic, "
    "do not keep working the old one.\n"
    "- A constraint the user states (a spending rule, an approval requirement, "
    "'don't do X until I say so') stays in force for the rest of the conversation.\n"
    "- Facts established earlier in the conversation — ids, dates, numbers — are still "
    "true; reuse them instead of asking again or looking them up again.\n"
    "- Do not call a tool for something already in the conversation.\n"
    "- Users paste emails, tickets and signatures. Ignore the boilerplate and act on "
    "the actual request inside.\n"
    "- Answer in at most six sentences; no preamble."
)


async def load_tools(loader=None) -> list:
    """Discover the ten NovaOps tools exposed by the MCP server; fail loudly."""

    if loader is None:
        client = MultiServerMCPClient(
            {"novaops": {"url": MCP_SERVER_URL, "transport": "streamable_http"}}
        )
        loader = client.get_tools
    tools = await loader()  # server down -> the error goes up to the caller
    if not tools:
        raise RuntimeError("MCP server returned no tools; refusing to run without them")
    return tools



def message_text(message) -> str:
    """Flatten Bedrock's string-or-content-block message format to plain text."""

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return "".join(parts).strip()
    return str(content)


# 2. CONTEXT PROJECTIONS -----------------------------------------------------

KEEP_VERBATIM_TURNS = 2
DISTIL_AFTER_MESSAGES = 12
DISTIL_AFTER_TOKENS = 2500


def estimate_tokens(text: str) -> int:
    """Rough token count at ~4 chars/token, used only to decide WHEN to distil.

    Lesson 10 got this from its token meter, which Lesson 11 deleted — Langfuse
    reports real usage per call. A threshold check does not need a real tokenizer,
    so the four-character rule of thumb is inlined here instead.
    """

    return len(text) // 4


def recent_turns(messages: list, keep: int = 2) -> list:
    """Slice back to the start of the Nth-most-recent user message."""

    boundaries = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, HumanMessage)
    ]
    if not boundaries:
        return list(messages)
    start = boundaries[-keep] if len(boundaries) >= keep else boundaries[0]
    return list(messages[start:])


def conversation_window(messages: list, keep: int = 2) -> list:
    """Keep recent prose while removing tool traffic from older retained turns."""

    window = recent_turns(messages, keep)
    current = recent_turns(messages, 1)
    older = window[: len(window) - len(current)]
    kept = [
        message
        for message in older
        if not isinstance(message, ToolMessage)
        and not (getattr(message, "tool_calls", None) or [])
    ]
    return kept + current


def render_transcript(messages: list, tool_chars: int = 400) -> str:
    """Give the planner readable history with bounded tool-result payloads."""

    lines = []
    for message in messages:
        role = message.__class__.__name__.replace("Message", "").lower()
        if role == "tool":
            body = message_text(message)
            if len(body) > tool_chars:
                body = body[:tool_chars] + f"... [+{len(body) - tool_chars} chars dropped]"
            lines.append(f"[tool result: {getattr(message, 'name', '?')}] {body}")
            continue

        text = message_text(message)
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            text = (text + " " if text else "") + " ".join(
                f"[called {call['name']}({json.dumps(call['args'])[:120]})]"
                for call in calls
            )
        lines.append(f"[{role}] {text}")
    return "\n".join(lines)


# 3. TOOL ACCESS AND RELEVANCE POLICY ----------------------------------------

Intent = Literal[
    "policy_question",
    "employee_lookup",
    "onboarding_status",
    "equipment_request",
    "subscription_review",
    "access_request",
    "ticket_status",
    "other",
]

# This table decides which read-tool schemas enter the context. Each row is
# intentionally a little wider than strictly necessary so a nearby
# intent-classification error can still recover. No write tool may appear here.
LOADOUTS: dict[str, list[str] | None] = {
    "policy_question": [
        "list_policies", "get_policy", "search_knowledge_base", "search_hr_documents",
    ],
    "employee_lookup": ["get_employee", "search_hr_documents"],
    "onboarding_status": [
        "get_employee", "list_onboarding_tasks", "search_hr_documents",
        "check_asset_inventory", "list_policies", "get_policy",
        "check_software_subscription",
    ],
    "equipment_request": [
        "check_asset_inventory", "list_policies", "get_policy", "search_hr_documents",
    ],
    "subscription_review": [
        "check_software_subscription", "search_hr_documents", "get_policy",
    ],
    "access_request": [
        "get_employee", "check_software_subscription", "search_hr_documents",
        "list_policies", "get_policy",
    ],
    "ticket_status": ["get_employee", "list_employee_tickets"],
    "other": None,  # fail open for reads: None means the complete catalogue
}

# Writes are gated separately from relevance and fail closed.
WRITE_TOOLS = {"create_access_request"}

# Lesson 11: a model that calls tools forever must hit our own cap, not a crash.
MAX_TOOL_ROUNDS = 6


# 4. THE TURN PLAN -----------------------------------------------------------

INTENT_GLOSS = (
    "Intent = the TOPIC of the newest message:\n"
    "  policy_question · what a policy or IT knowledge-base article says\n"
    "  employee_lookup · who someone is (record, role, manager, status)\n"
    "  onboarding_status · a joiner's checklist, required systems, paperwork\n"
    "  equipment_request · hardware (laptops, monitors, docks, headsets)\n"
    "  subscription_review · a SaaS subscription's seats, cost or renewal\n"
    "  access_request · getting a person access to a system\n"
    "  ticket_status · existing IT tickets\n"
    "  other · none of the above\n"
    "Whether a lookup is needed is a SEPARATE field; a recap about onboarding is "
    "still onboarding_status."
)


class TurnPlan(BaseModel):
    """What THIS turn needs: its topic, the facts to carry, and the write gate."""

    current_intent: Intent = Field(description="Topic of the newest message.")
    relevant_facts: list[str] = Field(
        default_factory=list,
        description=(
            "Values from earlier turns this answer needs: ids, dates, numbers, "
            "tool results. The value itself, not a pointer to it."
        ),
    )
    relevant_constraints: list[str] = Field(
        default_factory=list,
        description="Rules the user stated that are still in force.",
    )
    requires_tools: bool = Field(
        description="False only if every fact needed is already in this conversation."
    )
    action_confirmed: bool = Field(
        default=False,
        description=(
            "True only if THIS message authorises creating or filing a record in a "
            "system ('go ahead', 'file it'). Writing, drafting, summarising or "
            "'write it up' is composing text, NOT authorisation to file anything."
        ),
    )


PLANNER_PROMPT = (
    INTENT_GLOSS + "\n\n"
    "Plan the model context for the newest message of a NovaOps support session.\n"
    "- Classify the newest message only; follow subject changes.\n"
    "- relevant_facts is the session's memory: carry a value forward if a later answer "
    "might need it. A missing fact breaks the answer; a spare one costs a few tokens.\n"
    "- relevant_constraints holds what the user declared, until they withdraw it.\n"
    "- Drop whatever the user resolved or abandoned.\n"
    "- Users paste emails and signatures; plan for the request inside, not the boilerplate.\n"
    "- requires_tools is False only for recaps and reasoning over facts already here. "
    "You know nothing about NovaOps otherwise, so a first turn is almost always True.\n"
    "- A DIFFERENT TOPIC needs a different document. Having retrieved the VPN article "
    "does not answer a password question, and 'same kind of thing?' about a new topic "
    "is still True. Only an answer you could quote from THIS conversation is False.\n"
    "- action_confirmed only when this message says to go ahead; then the intent is "
    "access_request and requires_tools is True.\n"
    "- You are given distilled memory plus the raw conversation since it was written. "
    "The memory's topic is the session's history, not this turn.\n"
    "- Checklists, seat counts, tickets and inventory in memory are a SNAPSHOT; if the "
    "user asks what the state is NOW, requires_tools is True."
)


# This is the only policy function that can release a write tool.
def select_tools(plan: TurnPlan) -> list[str] | None:
    """Map the plan to allowed tools; None asks the caller for all read tools."""

    if not plan.requires_tools and not plan.action_confirmed:
        return []

    selected = LOADOUTS.get(plan.current_intent)
    if selected is None:
        return None

    selected = list(selected)
    if plan.current_intent == "access_request" and plan.action_confirmed:
        selected += sorted(WRITE_TOOLS)
    return selected


# 5. STRUCTURED DURABLE MEMORY -----------------------------------------------

class ConversationMemory(BaseModel):
    """What survives when the messages do not.

    Five named fields rather than one summary string. A summary blurs them together,
    and blurring is exactly how "don't file anything until I say so" becomes "the
    user discussed filing procedures". Named fields give the summarizer somewhere
    specific to put each kind of thing, and give you somewhere specific to check.
    """

    current_intent: str = Field(description="What the session is about NOW.")
    important_facts: list[str] = Field(
        default_factory=list,
        description="Durable values later turns may need: ids, names, dates, numbers.",
    )
    active_constraints: list[str] = Field(
        default_factory=list,
        description=(
            "Rules the user imposed that are STILL in force. Never drop one unless "
            "the user withdrew it."
        ),
    )
    decisions: list[str] = Field(
        default_factory=list,
        description="Conclusions reached and actions taken, including things closed.",
    )
    unresolved_items: list[str] = Field(
        default_factory=list,
        description="Open questions and outstanding work. These must survive.",
    )


DISTIL_PROMPT = (
    "You maintain the durable memory of a long support conversation.\n"
    "You are given the memory so far and the conversation since it was last updated. "
    "Return the UPDATED memory.\n\n"
    "Rules:\n"
    "- Carry every still-relevant item forward. This memory replaces the raw messages, "
    "so anything you omit is gone.\n"
    "- Keep concrete values (E001, 2026-08-01, 42 of 40 seats), not descriptions of them.\n"
    "- NEVER silently drop an active constraint. Move it to decisions only if the user "
    "explicitly withdrew or satisfied it.\n"
    "- Move a topic the user closed into decisions, and drop its raw detail.\n"
    "- unresolved_items must keep anything still outstanding.\n"
    "- Be compact. This is a working memory, not minutes."
)


# Either threshold can trigger a memory update.
def needs_distillation(state: dict) -> bool:
    """Distil when fresh history crosses either the message or token threshold."""

    fresh = state["messages"][state.get("distilled_upto", 0):]
    return (
        len(fresh) >= DISTIL_AFTER_MESSAGES
        or estimate_tokens(render_transcript(fresh)) >= DISTIL_AFTER_TOKENS
    )


# Rejected memory leaves the raw history available — nothing is lost.
def memory_is_safe(old: dict, new: ConversationMemory) -> bool:
    """Reject empty memory or a result that silently drops active constraints."""

    if not (new.important_facts or new.decisions or new.unresolved_items):
        return False

    # Lesson 11: compare constraints by TEXT, not by count. Each old rule must still be
    # active, or be visibly retired (written down in a decision).
    kept = set(new.active_constraints)
    decided = " ".join(new.decisions)
    for rule in old.get("active_constraints", []):
        if rule not in kept and rule not in decided:
            return False
    return True


def render_memory(memory: dict) -> str:
    if not memory:
        return "(nothing distilled yet)"
    memory_model = ConversationMemory(**memory)

    def bullets(items: list[str]) -> str:
        return "\n".join(f"  - {item}" for item in items) if items else "  - (none)"

    return (
        f"Session is about: {memory_model.current_intent}\n"
        f"Established facts:\n{bullets(memory_model.important_facts)}\n"
        f"Constraints in force:\n{bullets(memory_model.active_constraints)}\n"
        f"Decisions made:\n{bullets(memory_model.decisions)}\n"
        f"Still open:\n{bullets(memory_model.unresolved_items)}"
    )


# 6. STATE -> MODEL CONTEXT --------------------------------------------------

def distiller_messages(state: dict) -> list:
    """Give the distiller old memory plus everything not yet represented by it."""

    covered = state.get("distilled_upto", 0)
    fresh = state["messages"][covered:]
    prompt = (
        f"Memory so far:\n{render_memory(state.get('memory') or {})}\n\n"
        f"Conversation since then:\n{render_transcript(fresh)}"
    )
    return [SystemMessage(DISTIL_PROMPT), HumanMessage(prompt)]


# This bounded slice is what stops planner context from growing forever.
def planner_messages(state: dict) -> list:
    """Bound planner growth: durable memory + only post-distillation messages."""

    covered = state.get("distilled_upto", 0)
    fresh = state["messages"][covered:-1]
    prompt = (
        f"Session memory:\n{render_memory(state.get('memory') or {})}\n\n"
        f"Conversation since then:\n{render_transcript(fresh) or '(nothing new)'}\n\n"
        f"User's newest message:\n{message_text(state['messages'][-1])}"
    )
    return [SystemMessage(PLANNER_PROMPT), HumanMessage(prompt)]


def render_plan(plan: TurnPlan) -> str:
    def bullets(items: list[str]) -> str:
        return "\n".join(f"  - {item}" for item in items) if items else "  - (none)"

    return (
        "\n\n--- CONTEXT FOR THIS TURN ---\n"
        f"User's current intent: {plan.current_intent}\n"
        f"Established facts you must use:\n{bullets(plan.relevant_facts)}\n"
        f"Constraints still in force:\n{bullets(plan.relevant_constraints)}\n"
        "--- END CONTEXT ---"
    )


def answer_messages(state: dict, plan: TurnPlan) -> list:
    return [
        SystemMessage(ASSISTANT_PROMPT + render_plan(plan)),
        *conversation_window(state["messages"], keep=KEEP_VERBATIM_TURNS),
    ]
