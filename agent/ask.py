"""M1 check: a policy question returns a cited answer from the right document.

A minimal tool loop (Lesson 4 / Lesson 8 shape) over the MCP server's tools.
M2 replaces this loop with the Lesson 11 graph; get_model() stays.

Start the server first:  uv run python server/server.py
Then:                    uv run python agent/ask.py "your question"
"""

import asyncio
import sys

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from llm import get_model

MCP_SERVER_URL = "http://127.0.0.1:9877/mcp"
MAX_TOOL_ROUNDS = 6

SYSTEM_PROMPT = (
    "You are the NovaOps internal assistant. Answer only from what the tools return. "
    "After every claim, cite its source document in square brackets, e.g. "
    "[policies/equipment_policy.md]. For a policy, the source is policies/<name>.md. "
    "If the tools do not contain the answer, say so. Answer in at most five sentences."
)


async def ask(question: str) -> str:
    client = MultiServerMCPClient({"novaops": {"url": MCP_SERVER_URL, "transport": "streamable_http"}})
    tools = {tool.name: tool for tool in await client.get_tools()}
    model = get_model().bind_tools(list(tools.values()))

    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
    for _ in range(MAX_TOOL_ROUNDS):
        reply = await model.ainvoke(messages)
        messages.append(reply)               # 1. the assistant message, as-is (with its tool calls)
        if not reply.tool_calls:             # 2. no tool calls -> this is the final answer
            return reply.text
        for call in reply.tool_calls:        # 3. run each tool, answer with the SAME id
            print(f"  tool: {call['name']}({call['args']})")
            result = await tools[call["name"]].ainvoke(call["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    raise RuntimeError(f"No answer after {MAX_TOOL_ROUNDS} tool rounds")


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else (
        "Can I use my personal laptop while my work laptop is being repaired?"
    )
    print("Q:", question)
    print("A:", asyncio.run(ask(question)))