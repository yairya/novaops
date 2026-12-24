"""Smoke test for the MCP server: list the tools, call three of them.

Start the server first (in another terminal):  uv run python server/server.py
Then:                                           uv run python try_server.py
"""

import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient

MCP_SERVER_URL = "http://127.0.0.1:9877/mcp"


async def main() -> None:
    client = MultiServerMCPClient({"novaops": {"url": MCP_SERVER_URL, "transport": "streamable_http"}})
    tools = {tool.name: tool for tool in await client.get_tools()}
    print("Tools:", sorted(tools))

    hits = await tools["search_hr_documents"].ainvoke({"query": "Can I have a second job?"})
    print("\nsearch_hr_documents:\n", str(hits)[:600])

    policies = await tools["list_policies"].ainvoke({})
    print("\nlist_policies:\n", policies)

    webex = await tools["check_software_subscription"].ainvoke({"software": "Webex"})
    print("\ncheck_software_subscription:\n", webex)


if __name__ == "__main__":
    asyncio.run(main())