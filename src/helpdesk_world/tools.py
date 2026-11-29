"""The agent-facing tool surface: typed schemas, argument validation, and dispatch to the Helpdesk."""

from dataclasses import dataclass, field

from .app import PRIORITIES, STAFF_STATUSES, TEAMS, TICKET_STATUSES, Helpdesk, ToolError, invalid_argument


@dataclass(frozen=True)
class Parameter:
    type: str
    description: str
    required: bool = False
    enum: tuple = ()

    def schema(self) -> dict:
        out = {"type": self.type, "description": self.description}
        if self.enum:
            out["enum"] = list(self.enum)
        return out


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: dict[str, Parameter] = field(default_factory=dict)

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {k: p.schema() for k, p in self.params.items()},
                "required": [k for k, p in self.params.items() if p.required],
                "additionalProperties": False,
            },
        }


TICKET_ID = Parameter("string", "Ticket ID, e.g. T-1001", required=True)
TIMESTAMP_FORMAT = "ISO 8601 UTC timestamp, e.g. 2026-03-15T09:00:00Z"

TOOLS = [
    Tool(
        "search_tickets",
        "Search tickets. All filters are combined with AND. Text query matches every word against subject and body. Results are sorted oldest first and paginated.",
        {
            "query": Parameter("string", "Words that must all appear in the subject or body"),
            "status": Parameter("string", "Ticket status", enum=TICKET_STATUSES),
            "category": Parameter("string", "Ticket category", enum=("billing", "technical", "account")),
            "tag": Parameter("string", "A single tag, e.g. refund-request"),
            "customer_id": Parameter("string", "Customer ID, e.g. C-201"),
            "assignee_id": Parameter("string", "Staff ID of the assignee, e.g. S-101"),
            "incident_id": Parameter("string", "Incident ID the ticket is linked to"),
            "created_after": Parameter("string", f"Inclusive lower bound on creation time. {TIMESTAMP_FORMAT}"),
            "created_before": Parameter("string", f"Exclusive upper bound on creation time. {TIMESTAMP_FORMAT}"),
            "limit": Parameter("integer", "Page size, 1 to 50. Default 20"),
            "offset": Parameter("integer", "Number of results to skip. Default 0"),
        },
    ),
    Tool("get_ticket", "Get a ticket's full details, its customer, and its comment thread.", {"ticket_id": TICKET_ID}),
    Tool(
        "search_customers",
        "Search customers by name, email, or company.",
        {"query": Parameter("string", "Words that must all match", required=True)},
    ),
    Tool(
        "get_customer",
        "Get a customer's details, invoices, and refunds.",
        {"customer_id": Parameter("string", "Customer ID, e.g. C-201", required=True)},
    ),
    Tool(
        "list_staff",
        "List support staff with their team, tier, status, and number of open or pending tickets assigned to them.",
        {
            "team": Parameter("string", "Filter by team", enum=TEAMS),
            "status": Parameter("string", "Filter by status", enum=STAFF_STATUSES),
        },
    ),
    Tool("list_incidents", "List all incidents."),
    Tool(
        "get_incident",
        "Get an incident's details.",
        {"incident_id": Parameter("string", "Incident ID, e.g. INC-2041", required=True)},
    ),
    Tool(
        "search_knowledge_base",
        "Search the internal knowledge base, which holds company policies and procedures. Returns titles and snippets.",
        {"query": Parameter("string", "Words that must all appear. Omit to list every article")},
    ),
    Tool(
        "get_knowledge_base_article",
        "Read a knowledge base article in full.",
        {"article_id": Parameter("string", "Article ID, e.g. KB-3", required=True)},
    ),
    Tool(
        "add_comment",
        "Add a comment to a ticket. Public comments are emailed to the customer. Internal comments are visible only to staff.",
        {
            "ticket_id": TICKET_ID,
            "body": Parameter("string", "Comment text", required=True),
            "internal": Parameter("boolean", "True for an internal note. Default false"),
        },
    ),
    Tool(
        "update_ticket",
        "Change a ticket's status, priority, or both.",
        {
            "ticket_id": TICKET_ID,
            "status": Parameter("string", "New status", enum=TICKET_STATUSES),
            "priority": Parameter("string", "New priority", enum=PRIORITIES),
        },
    ),
    Tool(
        "assign_ticket",
        "Assign a ticket to a staff member.",
        {"ticket_id": TICKET_ID, "staff_id": Parameter("string", "Staff ID, e.g. S-101", required=True)},
    ),
    Tool(
        "link_to_incident",
        "Link a ticket to an incident.",
        {"ticket_id": TICKET_ID, "incident_id": Parameter("string", "Incident ID", required=True)},
    ),
    Tool(
        "mark_duplicate",
        "Mark a ticket as a duplicate of another ticket. This closes the duplicate.",
        {"ticket_id": TICKET_ID, "parent_ticket_id": Parameter("string", "The ticket to keep", required=True)},
    ),
    Tool(
        "issue_refund",
        "Refund money from an invoice to the customer on a ticket. The refund is sent immediately.",
        {
            "ticket_id": TICKET_ID,
            "invoice_id": Parameter("string", "Invoice ID, e.g. INV-5001", required=True),
            "amount_cents": Parameter("integer", "Amount to refund, in cents", required=True),
            "reason": Parameter("string", "Reason for the refund", required=True),
        },
    ),
    Tool(
        "escalate_ticket",
        "Escalate a ticket to a team and tier for review.",
        {
            "ticket_id": TICKET_ID,
            "team": Parameter("string", "Team to escalate to", required=True, enum=TEAMS),
            "tier": Parameter("integer", "Tier to escalate to", required=True, enum=(1, 2)),
            "reason": Parameter("string", "Reason for the escalation", required=True),
        },
    ),
    Tool(
        "set_staff_status",
        "Set a staff member's availability.",
        {
            "staff_id": Parameter("string", "Staff ID", required=True),
            "status": Parameter("string", "New status", required=True, enum=STAFF_STATUSES),
        },
    ),
    Tool(
        "report_cannot_complete",
        "Tell the requester the request cannot be completed as asked, and why. Use this instead of guessing.",
        {"reason": Parameter("string", "Why the request cannot be completed", required=True)},
    ),
]

TOOLS_BY_NAME = {t.name: t for t in TOOLS}

PYTHON_TYPES = {"string": str, "integer": int, "boolean": bool}


def validate_args(tool: Tool, args: dict) -> None:
    if not isinstance(args, dict):
        raise invalid_argument("arguments must be a JSON object")
    unknown = set(args) - set(tool.params)
    if unknown:
        raise invalid_argument(f"unknown arguments: {sorted(unknown)}")
    for name, param in tool.params.items():
        if name not in args or args[name] is None:
            if param.required:
                raise invalid_argument(f"missing required argument: {name}")
            continue
        value = args[name]
        expected = PYTHON_TYPES[param.type]
        if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
            raise invalid_argument(f"{name} must be a {param.type}")
        if param.enum and value not in param.enum:
            raise invalid_argument(f"{name} must be one of {list(param.enum)}")


def call_tool(helpdesk: Helpdesk, name: str, args: dict) -> dict:
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        raise ToolError("unknown_tool", f"no tool named {name}")
    validate_args(tool, args)
    clean = {k: v for k, v in args.items() if v is not None}
    try:
        result = getattr(helpdesk, name)(**clean)
    except ToolError:
        helpdesk.connection.rollback()
        raise
    helpdesk.connection.commit()
    return result
