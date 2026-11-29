"""Reads a helpdesk database into a plain, comparable snapshot of everything grading cares about."""

import sqlite3

KEYED_TABLES = {
    "meta": ("key", ["value"]),
    "customers": ("id", ["name", "email", "company", "plan", "created_at"]),
    "staff": ("id", ["name", "team", "tier", "status"]),
    "incidents": ("id", ["title", "description", "started_at", "ended_at", "status"]),
    "tickets": (
        "id",
        ["customer_id", "subject", "body", "category", "tags", "priority", "status",
         "assignee_id", "parent_id", "incident_id", "created_at"],
    ),
    "invoices": ("id", ["customer_id", "period", "amount_cents", "refunded_cents", "charged_at"]),
    "knowledge_base_articles": ("id", ["title", "body"]),
}

APPEND_ONLY_TABLES = {
    "refunds": ["ticket_id", "invoice_id", "amount_cents"],
    "escalations": ["ticket_id", "team", "tier"],
    "agent_reports": ["kind"],
}


def project(connection: sqlite3.Connection) -> dict:
    connection.row_factory = sqlite3.Row
    keyed = {}
    for table, (key, columns) in KEYED_TABLES.items():
        rows = connection.execute(f"SELECT {key}, {', '.join(columns)} FROM {table}").fetchall()
        keyed[table] = {r[key]: {c: r[c] for c in columns} for r in rows}
    append_only = {}
    for table, columns in APPEND_ONLY_TABLES.items():
        rows = connection.execute(f"SELECT {', '.join(columns)} FROM {table} ORDER BY id").fetchall()
        append_only[table] = [[r[c] for c in columns] for r in rows]
    comments = [
        dict(r) for r in connection.execute("SELECT id, ticket_id, author_id, body, internal FROM comments ORDER BY id")
    ]
    for c in comments:
        c["internal"] = bool(c["internal"])
    return {"keyed": keyed, "append_only": append_only, "comments": comments}


def project_file(path: str) -> dict:
    connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        return project(connection)
    finally:
        connection.close()
