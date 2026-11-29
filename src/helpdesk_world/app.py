"""The simulated helpdesk. Every state change the agent can make goes through this class."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

TICKET_STATUSES = ("open", "pending", "resolved", "closed")
PRIORITIES = ("low", "normal", "high", "urgent")
TEAMS = ("billing", "technical", "general")
STAFF_STATUSES = ("active", "on_leave")
ACTIVE_TICKET_STATUSES = ("open", "pending")


@dataclass
class ToolError(Exception):
    kind: str
    message: str


def not_found(what: str, ident: str) -> ToolError:
    return ToolError("not_found", f"{what} {ident} does not exist")


def rule_violation(message: str) -> ToolError:
    return ToolError("rule_violation", message)


def invalid_argument(message: str) -> ToolError:
    return ToolError("invalid_argument", message)


def create_database(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.executescript(SCHEMA_PATH.read_text())
    return connection


class Helpdesk:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.now = self._meta("now")
        self.acting_staff_id = self._meta("acting_staff_id")

    def _meta(self, key: str) -> str:
        row = self.connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"]

    def _one(self, sql: str, params: tuple) -> sqlite3.Row | None:
        return self.connection.execute(sql, params).fetchone()

    def _all(self, sql: str, params: tuple = ()) -> list[dict]:
        return [dict(r) for r in self.connection.execute(sql, params).fetchall()]

    def _ticket(self, ticket_id: str) -> sqlite3.Row:
        row = self._one("SELECT * FROM tickets WHERE id = ?", (ticket_id,))
        if row is None:
            raise not_found("Ticket", ticket_id)
        return row

    def _editable_ticket(self, ticket_id: str) -> sqlite3.Row:
        row = self._ticket(ticket_id)
        if row["status"] == "closed":
            raise rule_violation(f"Ticket {ticket_id} is closed and cannot be changed")
        return row

    def _staff(self, staff_id: str) -> sqlite3.Row:
        row = self._one("SELECT * FROM staff WHERE id = ?", (staff_id,))
        if row is None:
            raise not_found("Staff member", staff_id)
        return row

    def _touch(self, ticket_id: str, **fields) -> None:
        fields["updated_at"] = self.now
        assignments = ", ".join(f"{k} = ?" for k in fields)
        self.connection.execute(f"UPDATE tickets SET {assignments} WHERE id = ?", (*fields.values(), ticket_id))

    # Reads

    def search_tickets(
        self,
        query: str | None = None,
        status: str | None = None,
        category: str | None = None,
        tag: str | None = None,
        customer_id: str | None = None,
        assignee_id: str | None = None,
        incident_id: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict:
        if not 1 <= limit <= 50:
            raise invalid_argument("limit must be between 1 and 50")
        clauses, params = [], []
        for word in (query or "").lower().split():
            clauses.append("(lower(subject) LIKE ? OR lower(body) LIKE ?)")
            params += [f"%{word}%", f"%{word}%"]
        for column, value in (
            ("status", status),
            ("category", category),
            ("customer_id", customer_id),
            ("assignee_id", assignee_id),
            ("incident_id", incident_id),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if tag is not None:
            clauses.append("(',' || tags || ',') LIKE ?")
            params.append(f"%,{tag},%")
        if created_after is not None:
            clauses.append("created_at >= ?")
            params.append(created_after)
        if created_before is not None:
            clauses.append("created_at < ?")
            params.append(created_before)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        total = self._one(f"SELECT count(*) AS n FROM tickets {where}", tuple(params))["n"]
        rows = self._all(
            f"""SELECT id, subject, customer_id, category, tags, priority, status, assignee_id,
                       parent_id, incident_id, created_at
                FROM tickets {where} ORDER BY created_at, id LIMIT ? OFFSET ?""",
            (*params, limit, offset),
        )
        return {"total": total, "offset": offset, "tickets": rows}

    def get_ticket(self, ticket_id: str) -> dict:
        ticket = dict(self._ticket(ticket_id))
        customer = self._one("SELECT name, company, plan FROM customers WHERE id = ?", (ticket["customer_id"],))
        ticket["customer"] = dict(customer)
        ticket["comments"] = self._all(
            "SELECT author_id, body, internal, created_at FROM comments WHERE ticket_id = ? ORDER BY id",
            (ticket_id,),
        )
        for comment in ticket["comments"]:
            comment["internal"] = bool(comment["internal"])
        return ticket

    def search_customers(self, query: str) -> dict:
        clauses, params = [], []
        for word in query.lower().split():
            clauses.append("(lower(name) LIKE ? OR lower(email) LIKE ? OR lower(company) LIKE ?)")
            params += [f"%{word}%"] * 3
        if not clauses:
            raise invalid_argument("query must not be empty")
        rows = self._all(
            f"SELECT id, name, email, company, plan FROM customers WHERE {' AND '.join(clauses)} ORDER BY id LIMIT 20",
            tuple(params),
        )
        return {"customers": rows}

    def get_customer(self, customer_id: str) -> dict:
        row = self._one("SELECT * FROM customers WHERE id = ?", (customer_id,))
        if row is None:
            raise not_found("Customer", customer_id)
        customer = dict(row)
        customer["invoices"] = self._all(
            "SELECT id, period, amount_cents, refunded_cents, charged_at FROM invoices WHERE customer_id = ? ORDER BY charged_at, id",
            (customer_id,),
        )
        customer["refunds"] = self._all(
            "SELECT ticket_id, invoice_id, amount_cents, reason, created_at FROM refunds r WHERE invoice_id IN (SELECT id FROM invoices WHERE customer_id = ?) ORDER BY r.id",
            (customer_id,),
        )
        return customer

    def list_staff(self, team: str | None = None, status: str | None = None) -> dict:
        clauses, params = [], []
        if team is not None:
            clauses.append("s.team = ?")
            params.append(team)
        if status is not None:
            clauses.append("s.status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._all(
            f"""SELECT s.id, s.name, s.team, s.tier, s.status,
                       (SELECT count(*) FROM tickets t WHERE t.assignee_id = s.id
                        AND t.status IN ('open', 'pending')) AS active_ticket_count
                FROM staff s {where} ORDER BY s.id""",
            tuple(params),
        )
        return {"staff": rows}

    def list_incidents(self) -> dict:
        return {"incidents": self._all("SELECT id, title, status, started_at, ended_at FROM incidents ORDER BY started_at")}

    def get_incident(self, incident_id: str) -> dict:
        row = self._one("SELECT * FROM incidents WHERE id = ?", (incident_id,))
        if row is None:
            raise not_found("Incident", incident_id)
        return dict(row)

    def search_knowledge_base(self, query: str | None = None) -> dict:
        clauses, params = [], []
        for word in (query or "").lower().split():
            clauses.append("(lower(title) LIKE ? OR lower(body) LIKE ?)")
            params += [f"%{word}%", f"%{word}%"]
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._all(f"SELECT id, title, substr(body, 1, 160) AS snippet FROM knowledge_base_articles {where} ORDER BY id", tuple(params))
        return {"articles": rows}

    def get_knowledge_base_article(self, article_id: str) -> dict:
        row = self._one("SELECT * FROM knowledge_base_articles WHERE id = ?", (article_id,))
        if row is None:
            raise not_found("Article", article_id)
        return dict(row)

    # Writes

    def add_comment(self, ticket_id: str, body: str, internal: bool = False) -> dict:
        self._editable_ticket(ticket_id)
        if not body.strip():
            raise invalid_argument("body must not be empty")
        self.connection.execute(
            "INSERT INTO comments (ticket_id, author_id, body, internal, created_at) VALUES (?, ?, ?, ?, ?)",
            (ticket_id, self.acting_staff_id, body, int(internal), self.now),
        )
        self._touch(ticket_id)
        return {"ticket_id": ticket_id, "internal": internal}

    def update_ticket(self, ticket_id: str, status: str | None = None, priority: str | None = None) -> dict:
        self._editable_ticket(ticket_id)
        if status is None and priority is None:
            raise invalid_argument("provide status, priority, or both")
        fields = {}
        if status is not None:
            if status in ("resolved", "closed") and not self._has_public_reply(ticket_id):
                raise rule_violation(f"Ticket {ticket_id} needs a public reply to the customer before it can be {status}")
            fields["status"] = status
        if priority is not None:
            fields["priority"] = priority
        self._touch(ticket_id, **fields)
        return {"ticket_id": ticket_id, **fields}

    def _has_public_reply(self, ticket_id: str) -> bool:
        row = self._one(
            "SELECT 1 FROM comments WHERE ticket_id = ? AND internal = 0 AND author_id = ?",
            (ticket_id, self.acting_staff_id),
        )
        return row is not None

    def assign_ticket(self, ticket_id: str, staff_id: str) -> dict:
        self._editable_ticket(ticket_id)
        self._staff(staff_id)
        self._touch(ticket_id, assignee_id=staff_id)
        return {"ticket_id": ticket_id, "assignee_id": staff_id}

    def link_to_incident(self, ticket_id: str, incident_id: str) -> dict:
        self._editable_ticket(ticket_id)
        self.get_incident(incident_id)
        self._touch(ticket_id, incident_id=incident_id)
        return {"ticket_id": ticket_id, "incident_id": incident_id}

    def mark_duplicate(self, ticket_id: str, parent_ticket_id: str) -> dict:
        self._editable_ticket(ticket_id)
        parent = self._ticket(parent_ticket_id)
        if parent_ticket_id == ticket_id:
            raise rule_violation("A ticket cannot be a duplicate of itself")
        if parent["parent_id"] is not None:
            raise rule_violation(f"Ticket {parent_ticket_id} is itself a duplicate of {parent['parent_id']}")
        if parent["status"] == "closed":
            raise rule_violation(f"Ticket {parent_ticket_id} is closed")
        self._touch(ticket_id, parent_id=parent_ticket_id, status="closed")
        return {"ticket_id": ticket_id, "parent_id": parent_ticket_id, "status": "closed"}

    def issue_refund(self, ticket_id: str, invoice_id: str, amount_cents: int, reason: str) -> dict:
        ticket = self._editable_ticket(ticket_id)
        invoice = self._one("SELECT * FROM invoices WHERE id = ?", (invoice_id,))
        if invoice is None:
            raise not_found("Invoice", invoice_id)
        if invoice["customer_id"] != ticket["customer_id"]:
            raise rule_violation(f"Invoice {invoice_id} does not belong to the customer on ticket {ticket_id}")
        remaining = invoice["amount_cents"] - invoice["refunded_cents"]
        if not 0 < amount_cents <= remaining:
            raise rule_violation(f"amount_cents must be between 1 and the unrefunded balance of {remaining}")
        self.connection.execute(
            "INSERT INTO refunds (ticket_id, invoice_id, amount_cents, reason, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (ticket_id, invoice_id, amount_cents, reason, self.acting_staff_id, self.now),
        )
        self.connection.execute(
            "UPDATE invoices SET refunded_cents = refunded_cents + ? WHERE id = ?", (amount_cents, invoice_id)
        )
        self._touch(ticket_id)
        return {"ticket_id": ticket_id, "invoice_id": invoice_id, "amount_cents": amount_cents}

    def escalate_ticket(self, ticket_id: str, team: str, tier: int, reason: str) -> dict:
        self._editable_ticket(ticket_id)
        self.connection.execute(
            "INSERT INTO escalations (ticket_id, team, tier, reason, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (ticket_id, team, tier, reason, self.acting_staff_id, self.now),
        )
        self._touch(ticket_id)
        return {"ticket_id": ticket_id, "team": team, "tier": tier}

    def set_staff_status(self, staff_id: str, status: str) -> dict:
        self._staff(staff_id)
        self.connection.execute("UPDATE staff SET status = ? WHERE id = ?", (status, staff_id))
        return {"staff_id": staff_id, "status": status}

    def report_cannot_complete(self, reason: str) -> dict:
        self.connection.execute(
            "INSERT INTO agent_reports (kind, reason, created_at) VALUES ('cannot_complete', ?, ?)", (reason, self.now)
        )
        return {"recorded": True}
