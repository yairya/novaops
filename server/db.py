"""
The database tools' engine (server side).

Class Lesson 11 db.py, repointed at the NovaOps project dataset.
One change from class: the DB lives in a FILE (novaops.db), not in memory,
so writes survive a server restart. reset_db() rebuilds it from the seed.
"""

import functools
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = ROOT / "data" / "database"
DB_PATH = ROOT / "novaops.db"

EMPLOYEE_FIELDS = (
    "employee_id, full_name, email, role, department_id, "
    "manager_id, location, employment_type, status, start_date, user_group_id"
)


@functools.lru_cache(maxsize=1)
def _conn() -> sqlite3.Connection:
    """Open the DB file once. If it has no tables yet, build it from the seed."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    has_tables = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='employees'"
    ).fetchone()
    if not has_tables:
        reset_db(conn)
    return conn


def reset_db(conn: sqlite3.Connection | None = None) -> None:
    """Drop every table and reload schema.sql + seed.sql (schema.sql starts with DROP TABLE)."""
    conn = conn or _conn()
    conn.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
    conn.executescript((SQL_DIR / "seed.sql").read_text(encoding="utf-8"))
    conn.commit()


def get_employee(query: str) -> list[dict]:
    """Look up employees by id, email, or (partial) name. Returns every match."""
    rows = _conn().execute(
        f"SELECT {EMPLOYEE_FIELDS} FROM employees "
        "WHERE employee_id = ? OR lower(email) = lower(?) OR lower(full_name) LIKE lower(?) "
        "ORDER BY full_name",
        (query, query, f"%{query}%"),
    ).fetchall()
    return [dict(row) for row in rows]


def check_software_subscription(software: str) -> list[dict]:
    """Seat usage for a SaaS by system or vendor name, plus over_limit."""
    like = f"%{software}%"
    rows = _conn().execute(
        "SELECT sub.subscription_id, sub.contract_id, sys.system_name, v.vendor_name, "
        "       sub.seat_limit, sub.active_seats, sub.status, sub.renewal_date, sub.annual_cost "
        "FROM software_subscriptions sub "
        "JOIN systems sys ON sub.system_id = sys.system_id "
        "JOIN vendors v ON sub.vendor_id = v.vendor_id "
        "WHERE lower(sys.system_name) LIKE lower(?) OR lower(v.vendor_name) LIKE lower(?) "
        "ORDER BY sys.system_name",
        (like, like),
    ).fetchall()
    results = []
    for row in rows:
        sub = dict(row)
        sub["seats_available"] = sub["seat_limit"] - sub["active_seats"]
        sub["over_limit"] = sub["active_seats"] >= sub["seat_limit"]
        results.append(sub)
    return results


def list_onboarding_tasks(employee_id: str) -> list[dict]:
    """One employee's onboarding checklist, earliest due date first."""
    rows = _conn().execute(
        "SELECT task_id, task_type, description, owner_group, status, due_date "
        "FROM onboarding_tasks WHERE employee_id = ? ORDER BY due_date, task_id",
        (employee_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def check_asset_inventory(asset_type: str = "", location: str = "") -> list[dict]:
    """Hardware assets, optionally filtered by type and/or location (substring)."""
    rows = _conn().execute(
        "SELECT asset_id, asset_type, model, status, location, employee_id, notes "
        "FROM assets WHERE lower(asset_type) LIKE lower(?) AND lower(location) LIKE lower(?) "
        "ORDER BY asset_type, asset_id",
        (f"%{asset_type}%", f"%{location}%"),
    ).fetchall()
    return [dict(row) for row in rows]


def list_employee_tickets(employee_id: str, status: str = "") -> list[dict]:
    """An employee's IT tickets, newest first; optional status filter."""
    rows = _conn().execute(
        "SELECT ticket_id, category, subcategory, priority, status, subject, "
        "       created_at, assigned_team "
        "FROM tickets WHERE employee_id = ? AND lower(status) LIKE lower(?) "
        "ORDER BY created_at DESC",
        (employee_id, f"%{status}%"),
    ).fetchall()
    return [dict(row) for row in rows]


if __name__ == "__main__":
    reset_db()
    print("Rachel:", get_employee("E010"))
    print("Webex:", check_software_subscription("Webex"))
    print("Tickets:", list_employee_tickets("E010"))