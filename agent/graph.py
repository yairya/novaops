"""The NovaOps agent, supplied from Lesson 10 Stage 3 — and now completely silent.

    START -> needs distillation? -> distil -> plan -> select -> model -> tools
                | no                         ^
                +----------------------------+

Compare this with Lesson 10's `03-history-distillation/graph.py` and the diff is
almost entirely DELETION: every `tracing.trace(...)`, `tracing.update(...)` and
`METER.note(...)` call is gone, along with the `tracing.tool_node` wrapper and the
`--trace` flag. Lesson 10 hand-built its own observability, threaded through every
node, and it worked — on one machine, for one developer, printing to one terminal.

All of that hand-rolled observability is replaced by THREE LINES in this file: the
`CallbackHandler` import, and the `.with_config(...)` on the last line of
`build_graph`. That is the whole of it. You get back everything just deleted — plus
per-node timings, token counts, cost, and a shareable URL — and you get it for every
caller, because the compiled graph carries its own instrumentation.

**Trade-off:** binding the callback here means nobody can forget to instrument, and it
means this file now imports Langfuse. An agent that traces itself is no longer a pure
piece of application code: build it in a unit test and the observability dependency
comes with it. The alternative is passing `callbacks` at each call site, which keeps
the agent clean and relies on every caller remembering. This lab takes the first
trade; production systems mostly do too.

Read the `add_node` calls at the bottom before you open your first trace. Those six
names — `distil`, `plan`, `select`, `model`, `rearm`, `tools` — are exactly the span
names you will be clicking on, so this file is the map for the trace tree.
"""

import logging
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, RemoveMessage, ToolMessage
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent import (
    ConversationMemory,
    TurnPlan,
    WRITE_TOOLS,
    answer_messages,
    call_with_retry,
    distiller_messages,
    get_model,
    memory_is_safe,
    needs_distillation,
    planner_messages,
    recent_turns,
    select_tools,
    MAX_TOOL_ROUNDS, 
    StructuredOutputError, 
    parse_with_repair
)


log = logging.getLogger(__name__)

# 1. GRAPH STATE -------------------------------------------------------------

# The state still shows which Lesson 10 stage added each field.
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # Stage 0: complete conversation
    plan: dict                              # Stage 1: current context plan
    loadout: list[str]                      # Stage 2: tools visible this turn
    rearmed: bool                           # Stage 2: fallback already used?
    memory: dict                            # Stage 3: durable structured memory
    distilled_upto: int                     # Stage 3: memory/history boundary


def used_tool_this_turn(messages: list) -> bool:
    """The fallback check: did any tool run since the user's last message?"""

    return any(
        isinstance(message, ToolMessage)
        for message in recent_turns(messages, keep=1)
    )


def tool_rounds_this_turn(messages: list) -> int:
    """Lesson 11: how many times the model asked for tools since the user's last message."""

    return sum(
        1 for message in recent_turns(messages, keep=1) if getattr(message, "tool_calls", None)
    )


def safe_last_message(state: dict):
    """Lesson 11: the last message, or None when there are no messages (no IndexError)."""

    messages = state.get("messages") or []
    return messages[-1] if messages else None


def build_graph(tools: list):
    base_model = get_model()
    by_name = {tool.name: tool for tool in tools}
    all_tool_names = sorted(by_name)
    planner = get_model().with_structured_output(TurnPlan, include_raw=True)
    distiller = get_model().with_structured_output(ConversationMemory, include_raw=True)
    bound_cache: dict[tuple, object] = {}

    def model_for(names: list[str]):
        key = tuple(sorted(names))
        if key not in bound_cache:
            bound_cache[key] = (
                base_model.bind_tools([by_name[name] for name in key])
                if key
                else base_model
            )
        return bound_cache[key]

    # 2. DISTIL DURABLE MEMORY -----------------------------------------------
    async def distil(state: AgentState) -> dict:
        try:
            updated = await parse_with_repair(distiller, distiller_messages(state), ConversationMemory)
        except StructuredOutputError as exc:
            log.warning("distil failed, keeping old memory: %s", exc)  # visible, not silent
            return {}

        # Use new memory only after the safety check passes.
        if not memory_is_safe(state.get("memory") or {}, updated):
            # Preserve old memory and raw history. The safe failure mode is Stage 2 cost.
            return {}

        # Note what this does NOT do: it never deletes a message. Distillation changes
        # what gets SENT, and the raw history stays in state — so a summary that loses
        # something costs tokens on the next turn rather than costing the evidence.
        return {
            "memory": updated.model_dump(),
            "distilled_upto": len(state["messages"]),
        }

    # 3. PLAN, SELECT, ANSWER, FALL BACK -------------------------------------
    async def plan_turn(state: AgentState) -> dict:
        # No silent default plan: if repair fails, StructuredOutputError stops the turn.
        plan = await parse_with_repair(planner, planner_messages(state), TurnPlan)
        return {"plan": plan.model_dump()}

    def select(state: AgentState) -> dict:
        """The one node in the graph that spends no model call — deterministic code,
        not the model, decides which tools the turn may touch."""

        chosen = select_tools(TurnPlan(**state["plan"]))
        loadout = all_tool_names if chosen is None else chosen
        return {"loadout": loadout, "rearmed": False}

    async def call_model(state: AgentState) -> dict:
        plan = TurnPlan(**state["plan"])
        response = await call_with_retry(model_for(state["loadout"]), answer_messages(state, plan))
        # response = await model_for(state["loadout"]).ainvoke(answer_messages(state, plan))
        return {"messages": [response]}

    def rearm(state: AgentState) -> dict:
        """Three moves: reopen the read tools but never a write, guard against a second
        retry, and delete the answer that was produced without the lookup."""

        allowed = [
            name
            for name in all_tool_names
            if name not in WRITE_TOOLS or name in state["loadout"]
        ]
        return {
            "loadout": allowed,
            "rearmed": True,
            "messages": [RemoveMessage(id=state["messages"][-1].id)],
        }

    def route(state: AgentState) -> str:
        """Distillation does not disturb this: the fallback check reads only the
        CURRENT turn, which is never distilled away."""

        last = safe_last_message(state)
        if last is None:
            return END
        if last.tool_calls:
            if tool_rounds_this_turn(state["messages"]) > MAX_TOOL_ROUNDS:
                return "give_up"
            return "tools"

        plan = TurnPlan(**state["plan"])
        lookup_was_missed = (
            plan.requires_tools
            and not state["rearmed"]
            and not used_tool_this_turn(state["messages"])
        )
        return "rearm" if lookup_was_missed else END

    def give_up(state: AgentState) -> dict:
        """Lesson 11: too many tool rounds. Drop the last tool request, say we stopped."""

        return {
            "messages": [
                RemoveMessage(id=state["messages"][-1].id),
                AIMessage(
                    f"I stopped after {MAX_TOOL_ROUNDS} tool rounds without a final answer. "
                    "Please narrow the request."
                ),
            ]
        }



    # 4. GRAPH WIRING ---------------------------------------------------------
    graph = StateGraph(AgentState)
    graph.add_node("distil", distil)
    graph.add_node("plan", plan_turn)
    graph.add_node("select", select)
    graph.add_node("model", call_model)
    graph.add_node("rearm", rearm)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("give_up", give_up)
    # Distillation costs nothing until a threshold is crossed.
    graph.add_conditional_edges(
        START,
        lambda state: "distil" if needs_distillation(state) else "plan",
        {"distil": "distil", "plan": "plan"},
    )
    graph.add_edge("distil", "plan")
    graph.add_edge("plan", "select")
    graph.add_edge("select", "model")
    graph.add_conditional_edges(
        "model",
        route,
        {"tools": "tools", "rearm": "rearm", "give_up": "give_up", END: END},
    )
    graph.add_edge("rearm", "model")
    graph.add_edge("tools", "model")
    graph.add_edge("give_up", END)
    
    # The instrumentation, in full. `with_config` binds the Langfuse callback to the
    # compiled graph, so every node, model call and tool call is exported without any
    # caller passing anything. LangGraph returns a CompiledStateGraph from with_config
    # (not a plain RunnableBinding), so `get_state` and the rest still work.
    return graph.compile(checkpointer=InMemorySaver()).with_config(
        {"callbacks": [CallbackHandler()]}
    )


__all__ = ["AgentState", "build_graph"]
