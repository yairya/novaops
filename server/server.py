"""
NovaOps MCP server: documents + database, behind one server boundary.

Class Lesson 11 server.py, repointed at the project dataset:

  files   list_policies · get_policy
  FAISS   search_knowledge_base · search_hr_documents · search_contracts  <- new
  SQLite  get_employee · check_software_subscription · list_onboarding_tasks
          check_asset_inventory · list_employee_tickets

Read tools only. Write tools come in M4, behind the write gate.

Run:
    uv run python server/server.py     # serves at http://127.0.0.1:9877/mcp
"""

from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import Settings as _FastMCPSettings

import db
import rag

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "documents" / "policies"

_FastMCPSettings.model_rebuild()  # silences a pydantic-settings warning (same as class)

mcp = FastMCP("novaops", host="127.0.0.1", port=9877)


@mcp.tool()
def list_policies() -> list[str]:
    """List the names of all NovaOps company policies.

    Call this first to discover which policies exist before fetching one.
    """
    return sorted(p.stem for p in POLICIES_DIR.glob("*.md"))


@mcp.tool()
def get_policy(name: str) -> str:
    """Return the full text of one NovaOps policy. Cite it as policies/<name>.md.

    Args:
        name: A policy name as returned by list_policies, e.g. 'equipment_policy'.
    """
    path = POLICIES_DIR / f"{name}.md"
    if not path.is_file():
        raise ValueError(f"No policy named {name!r}. Call list_policies for valid names.")
    return path.read_text(encoding="utf-8")


@mcp.tool()
def search_knowledge_base(query: str) -> list[dict]:
    """Search the IT knowledge base: how-to and troubleshooting articles
    (passwords, VPN, MFA, laptops, software licenses). Each result has a
    'source' to cite.

    Args:
        query: A natural-language description of the problem or question.
    """
    return rag.search(query, ["it_kb"])


@mcp.tool()
def search_hr_documents(query: str) -> list[dict]:
    """Search HR documents: offer letters and employment records, internal memos
    (which can change a policy's rule), and the employee handbook (benefits,
    careers, ways of working). Each result has a 'source' to cite.

    Args:
        query: A natural-language description of what you need to find.
    """
    return rag.search(query, ["employment", "internal_memos", "handbook", "manager_playbook"])


@mcp.tool()
def search_contracts(query: str) -> list[dict]:
    """Search vendor contracts: seat limits, prices, renewal and notice terms.
    Each result has a 'source' to cite.

    Args:
        query: e.g. 'Webex seat limit'.
    """
    return rag.search(query, ["contracts"])


@mcp.tool()
def get_employee(query: str) -> list[dict]:
    """Look up NovaOps employees by employee id, email, or (partial) name.

    Args:
        query: An employee id (e.g. 'E001'), an email, or a name to match.
    """
    return db.get_employee(query)


@mcp.tool()
def check_software_subscription(software: str) -> list[dict]:
    """Check a SaaS subscription's seat usage: is it at or over its seat limit?
    Also returns the contract id, annual cost and renewal date.

    Args:
        software: The software or vendor name, e.g. 'Webex'.
    """
    return db.check_software_subscription(software)


@mcp.tool()
def list_onboarding_tasks(employee_id: str) -> list[dict]:
    """List an employee's onboarding checklist tasks and their statuses.

    Args:
        employee_id: The employee id, e.g. 'E001'.
    """
    return db.list_onboarding_tasks(employee_id)


@mcp.tool()
def check_asset_inventory(asset_type: str = "", location: str = "") -> list[dict]:
    """Check hardware inventory: what equipment is on hand and where.

    Args:
        asset_type: e.g. 'Laptop' or 'Monitor'. Omit for all types.
        location: e.g. 'Israel'. Omit for all locations.
    """
    return db.check_asset_inventory(asset_type, location)


@mcp.tool()
def list_employee_tickets(employee_id: str, status: str = "") -> list[dict]:
    """List the IT tickets raised by or for one employee.
    Use this to see what was already reported before opening anything new.

    Args:
        employee_id: The employee id, e.g. 'E010'.
        status: Optional status filter, e.g. 'open'. Omit for all statuses.
    """
    return db.list_employee_tickets(employee_id, status)


if __name__ == "__main__":
    print(f"Loaded retrieval index: {rag.warm_index()} chunks")
    print("NovaOps MCP server -> http://127.0.0.1:9877/mcp (Ctrl-C to stop)")
    mcp.run(transport="streamable-http")