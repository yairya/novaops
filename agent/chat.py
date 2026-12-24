"""Ask the agent ONE question and show each step of the loop.

    classify (plan.current_intent) -> scope (loadout) -> gather (tools) -> answer

M2 replaces ask.py's hand-written loop with the Lesson 11 graph. This file is a
thin front end: the graph does the work.

Start the server first:  uv run python server/server.py
Then:                    uv run python agent/chat.py "your question"
"""

import asyncio
import sys

from langchain_core.messages import AIMessage, HumanMessage

from agent import load_tools, message_text
from graph import build_graph

RECURSION_LIMIT = 12  # same ceiling as the class run.py


async def chat(question: str) -> None:
    tools = await load_tools()
    app = build_graph(tools)
    config = {"configurable": {"thread_id": "chat-1"}, "recursion_limit": RECURSION_LIMIT}

    result = await app.ainvoke({"messages": [HumanMessage(question)]}, config=config)

    called = [
        call["name"]
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in (message.tool_calls or [])
    ]
    print("classify :", result["plan"]["current_intent"])
    print("scope    :", result["loadout"])
    print("gather   :", called or "no tools")
    print("answer   :", message_text(result["messages"][-1]))


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else (
        "Can I use my personal laptop while my work laptop is being repaired?"
    )
    print("Q:", question)
    asyncio.run(chat(question))