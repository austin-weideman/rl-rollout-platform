"""Deterministic generation of the helpdesk world that every task starts from."""

import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from helpdesk_world.app import create_database

from .policy import KNOWLEDGE_BASE_ARTICLES, TEAM_FOR_CATEGORY, TIER_FOR_PRIORITY

NOW = datetime(2026, 3, 17, 16, 0, tzinfo=UTC)
ACTING_STAFF_ID = "S-OPS"

FIRST_NAMES = ["Ava", "Ben", "Chloe", "Diego", "Elena", "Farah", "Gavin", "Hana", "Ivan", "Jada", "Kenji", "Lena",
               "Marco", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Uma", "Victor", "Wen", "Yusuf", "Zoe",
               "Aaron", "Bianca", "Caleb", "Dana", "Eli", "Fiona", "Grace", "Hugo", "Isla", "Jonah", "Kira", "Liam", "Maya"]
LAST_NAMES = ["Abbott", "Brooks", "Chen", "Diaz", "Evans", "Fischer", "Garcia", "Hughes", "Ito", "Jensen", "Khan",
              "Lopez", "Morris", "Nguyen", "Okafor", "Patel", "Quinn", "Reyes", "Shah", "Tanaka", "Usman", "Vega",
              "Walsh", "Young", "Zimmer", "Adler", "Becker", "Costa", "Dunn", "Ellis"]
COMPANIES = ["Northwind", "Bluepeak", "Lumen Labs", "Harbor & Co", "Quarry Systems", "Fernway", "Atlas Freight",
             "Copperleaf", "Brightline", "Kestrel Health", "Orchid Retail", "Summit Legal", "Tidewater", "Granite AI",
             "Pinecrest", "Redwood Analytics", "Silverline", "Mosaic Media", "Ironclad Build", "Juniper Studio"]

PLAN_PRICE_CENTS = {"pro": (4_900, 29_900), "enterprise": (80_000, 300_000)}
INVOICE_PERIODS = ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03"]

BACKGROUND_TICKETS = {
    "billing": [
        ("Update the billing address on our account", "We moved offices. Where do I change the address that shows on invoices?"),
        ("Need a copy of last month's invoice", "Our finance team lost the PDF. Can you resend it?"),
        ("Switch to annual billing?", "We'd like to move from monthly to annual. Is there a discount?"),
        ("Add a PO number to invoices", "Procurement requires a purchase order number on every invoice going forward."),
        ("Question about VAT on invoice", "Our invoice doesn't show a VAT number. We need it for our books."),
        ("How are extra seats billed?", "If we add 5 seats mid-month, how does that show on the next invoice?"),
    ],
    "technical": [
        ("Dashboard loads slowly", "The analytics dashboard takes 20+ seconds to load for our team this week."),
        ("Webhook deliveries failing", "Our endpoint is returning 200 but your logs show webhook retries."),
        ("CSV export missing columns", "The export doesn't include the custom fields we added last month."),
        ("API returns 429 too often", "We're well under 600 requests per minute but still get rate limited."),
        ("Mobile app crashes on launch", "After the latest update the iOS app crashes immediately."),
        ("Search results out of date", "Records we edited yesterday still show old values in search."),
        ("Integration with Slack stopped posting", "Notifications to our Slack channel stopped on Friday."),
    ],
    "account": [
        ("Can't log in after email change", "I changed my email and now the reset link never arrives."),
        ("Transfer workspace ownership", "Our admin left the company. How do we make someone else the owner?"),
        ("Enable single sign-on", "We want to turn on SAML SSO for our team. What do you need from us?"),
        ("Remove a former employee", "Please confirm how to remove a user who left and reassign their records."),
        ("Two-factor codes not working", "My authenticator codes are rejected even though the time is synced."),
    ],
}


def format_timestamp(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Customer:
    id: str
    name: str
    email: str
    company: str
    plan: str
    created_at: datetime
    monthly_price_cents: int = 0


@dataclass
class Staff:
    id: str
    name: str
    team: str
    tier: int
    status: str = "active"


@dataclass
class Incident:
    id: str
    title: str
    description: str
    started_at: datetime
    ended_at: datetime | None
    status: str


@dataclass
class Comment:
    author_id: str
    body: str
    internal: bool
    created_at: datetime


@dataclass
class Ticket:
    customer: Customer
    subject: str
    body: str
    category: str
    priority: str
    status: str
    created_at: datetime
    assignee: Staff | None = None
    tags: tuple[str, ...] = ()
    incident_id: str | None = None
    comments: list[Comment] = field(default_factory=list)
    id: str | None = None


@dataclass
class Invoice:
    customer: Customer
    period: str
    amount_cents: int
    charged_at: datetime
    refunded_cents: int = 0
    id: str | None = None


class WorldBuilder:
    """Holds every entity in memory. IDs for tickets and invoices are assigned in time order by finalize()."""

    def __init__(self, random_generator: random.Random):
        self.random_generator = random_generator
        self.customers: list[Customer] = []
        self.staff: list[Staff] = []
        self.incidents: list[Incident] = []
        self.tickets: list[Ticket] = []
        self.invoices: list[Invoice] = []
        self._used_names: set[str] = set()
        self.finalized = False

    def unique_name(self) -> str:
        while True:
            name = f"{self.random_generator.choice(FIRST_NAMES)} {self.random_generator.choice(LAST_NAMES)}"
            if name not in self._used_names:
                self._used_names.add(name)
                return name

    def add_customer(self, plan: str) -> Customer:
        name = self.unique_name()
        company = self.random_generator.choice(COMPANIES)
        customer = Customer(
            id=f"C-{201 + len(self.customers)}",
            name=name,
            email=f"{name.lower().replace(' ', '.')}@{company.lower().replace(' & ', '').replace(' ', '')}.com",
            company=company,
            plan=plan,
            created_at=NOW - timedelta(days=self.random_generator.randint(120, 900)),
        )
        if plan in PLAN_PRICE_CENTS:
            low, high = PLAN_PRICE_CENTS[plan]
            customer.monthly_price_cents = self.random_generator.randrange(low, high, 100)
        self.customers.append(customer)
        return customer

    def add_staff(self, team: str, tier: int, status: str = "active") -> Staff:
        member = Staff(f"S-{101 + len(self.staff)}", self.unique_name(), team, tier, status)
        self.staff.append(member)
        return member

    def add_ticket(self, ticket: Ticket) -> Ticket:
        self.tickets.append(ticket)
        return ticket

    def add_invoice(self, invoice: Invoice) -> Invoice:
        self.invoices.append(invoice)
        return invoice

    def pick_customer(self, plans: tuple[str, ...], exclude: set[str] = frozenset()) -> Customer:
        options = [c for c in self.customers if c.plan in plans and c.id not in exclude]
        return self.random_generator.choice(options)

    def eligible_staff(self, category: str, priority: str) -> list[Staff]:
        team, tier = TEAM_FOR_CATEGORY[category], TIER_FOR_PRIORITY[priority]
        return [s for s in self.staff if s.team == team and s.tier == tier and s.status == "active"]

    def invoices_for(self, customer: Customer) -> list[Invoice]:
        return [i for i in self.invoices if i.customer is customer]

    def active_load(self, staff: Staff) -> int:
        return sum(1 for t in self.tickets if t.assignee is staff and t.status in ("open", "pending"))

    def finalize(self) -> None:
        for n, t in enumerate(sorted(self.tickets, key=lambda t: t.created_at)):
            t.id = f"T-{1001 + n}"
        for n, invoice in enumerate(sorted(self.invoices, key=lambda i: i.charged_at)):
            invoice.id = f"INV-{5001 + n}"
        self.finalized = True

    def write(self, path: Path) -> None:
        assert self.finalized
        connection = create_database(path)
        connection.executemany("INSERT INTO meta VALUES (?, ?)", [("now", format_timestamp(NOW)), ("acting_staff_id", ACTING_STAFF_ID)])
        connection.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)",
            [(c.id, c.name, c.email, c.company, c.plan, format_timestamp(c.created_at)) for c in self.customers],
        )
        connection.executemany("INSERT INTO staff VALUES (?, ?, ?, ?, ?)", [(s.id, s.name, s.team, s.tier, s.status) for s in self.staff])
        connection.executemany(
            "INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?)",
            [(i.id, i.title, i.description, format_timestamp(i.started_at), format_timestamp(i.ended_at) if i.ended_at else None, i.status)
             for i in self.incidents],
        )
        for t in sorted(self.tickets, key=lambda t: t.id):
            updated = max([t.created_at] + [c.created_at for c in t.comments])
            connection.execute(
                "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)",
                (t.id, t.customer.id, t.subject, t.body, t.category, ",".join(t.tags), t.priority, t.status,
                 t.assignee.id if t.assignee else None, t.incident_id, format_timestamp(t.created_at), format_timestamp(updated)),
            )
            connection.executemany(
                "INSERT INTO comments (ticket_id, author_id, body, internal, created_at) VALUES (?, ?, ?, ?, ?)",
                [(t.id, c.author_id, c.body, int(c.internal), format_timestamp(c.created_at)) for c in t.comments],
            )
        connection.executemany(
            "INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?)",
            [(i.id, i.customer.id, i.period, i.amount_cents, i.refunded_cents, format_timestamp(i.charged_at))
             for i in sorted(self.invoices, key=lambda i: i.id)],
        )
        connection.executemany(
            "INSERT INTO knowledge_base_articles VALUES (?, ?, ?)",
            [(f"KB-{n + 1}", title, body) for n, (title, body) in enumerate(self.random_generator.sample(KNOWLEDGE_BASE_ARTICLES, len(KNOWLEDGE_BASE_ARTICLES)))],
        )
        connection.commit()
        connection.close()


def build_base_world(random_generator: random.Random) -> WorldBuilder:
    world = WorldBuilder(random_generator)
    for plan, count in (("free", 18), ("pro", 22), ("enterprise", 10)):
        for _ in range(count):
            world.add_customer(plan)
    random_generator.shuffle(world.customers)
    for n, c in enumerate(world.customers):
        c.id = f"C-{201 + n}"
    for team, tier, count in (("billing", 1, 3), ("billing", 2, 2), ("technical", 1, 3), ("technical", 2, 4),
                              ("general", 1, 2), ("general", 2, 2)):
        for _ in range(count):
            world.add_staff(team, tier)
    world.incidents += [
        Incident("INC-1987", "Dashboard latency", "Analytics dashboards loaded slowly for some workspaces.",
                 NOW - timedelta(days=24, hours=5), NOW - timedelta(days=24, hours=2), "resolved"),
        Incident("INC-2013", "Webhook delivery delays", "Webhook deliveries were delayed by up to 40 minutes.",
                 NOW - timedelta(days=9, hours=8), NOW - timedelta(days=9, hours=6), "resolved"),
    ]
    for customer in world.customers:
        if customer.plan in PLAN_PRICE_CENTS:
            for period in INVOICE_PERIODS:
                charged = datetime.strptime(period + "-01", "%Y-%m-%d").replace(hour=6, tzinfo=UTC)
                world.add_invoice(Invoice(customer, period, customer.monthly_price_cents,
                                          charged + timedelta(minutes=random_generator.randint(0, 300))))
    for _ in range(140):
        category = random_generator.choice(list(BACKGROUND_TICKETS))
        subject, body = random_generator.choice(BACKGROUND_TICKETS[category])
        created = NOW - timedelta(minutes=random_generator.randint(60, 21 * 24 * 60))
        status = random_generator.choices(["open", "pending", "resolved", "closed"], [3, 2, 3, 3])[0]
        priority = random_generator.choices(["low", "normal", "high", "urgent"], [3, 5, 2, 1])[0]
        assignee = random_generator.choice(world.eligible_staff(category, priority))
        ticket = Ticket(world.pick_customer(("free", "pro", "enterprise")), subject, body, category, priority, status,
                        created, assignee)
        if status in ("resolved", "closed"):
            replied = min(created + timedelta(hours=random_generator.randint(1, 30)), NOW - timedelta(minutes=5))
            ticket.comments.append(Comment(assignee.id, "Thanks for reaching out. This should be sorted now.", False, replied))
        world.add_ticket(ticket)
    return world
