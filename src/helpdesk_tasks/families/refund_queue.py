"""Work a queue of refund requests: verify each claim against invoices and apply the refund policy."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum

from ..policy import BASE_REFUND_LIMIT_CENTS, REFUND_LIMIT_CENTS, REFUND_WINDOW_DAYS, dollars
from ..task import CommentRequirement, ExpectedFailure, TaskFamily, ToolCaller
from ..world import INVOICE_PERIODS, NOW, Comment, Customer, Invoice, Ticket, WorldBuilder

TAG = "refund-request"
MONTH_NAMES = {"2025-11": "November", "2025-12": "December", "2026-01": "January", "2026-02": "February",
               "2026-03": "March"}


class Case(Enum):
    REFUND = "refund"
    REFUND_PARTIAL = "refund_partial"
    REFUND_AT_LIMIT = "refund_at_limit"
    REFUND_UNDER_NEW_LIMIT = "refund_under_new_limit"
    ESCALATE = "escalate"
    ESCALATE_JUST_OVER = "escalate_just_over"
    DENY_NOT_DUPLICATE = "deny_not_duplicate"
    DENY_OUTSIDE_WINDOW = "deny_outside_window"
    DENY_ALREADY_REFUNDED = "deny_already_refunded"


class Action(Enum):
    REFUND = "refund"
    ESCALATE = "escalate"
    DENY = "deny"


ACTION_FOR_CASE = {
    Case.REFUND: Action.REFUND,
    Case.REFUND_PARTIAL: Action.REFUND,
    Case.REFUND_AT_LIMIT: Action.REFUND,
    Case.REFUND_UNDER_NEW_LIMIT: Action.REFUND,
    Case.ESCALATE: Action.ESCALATE,
    Case.ESCALATE_JUST_OVER: Action.ESCALATE,
    Case.DENY_NOT_DUPLICATE: Action.DENY,
    Case.DENY_OUTSIDE_WINDOW: Action.DENY,
    Case.DENY_ALREADY_REFUNDED: Action.DENY,
}

LEVELS = {
    "easy": [Case.REFUND, Case.ESCALATE, Case.DENY_NOT_DUPLICATE],
    "medium": [Case.REFUND, Case.REFUND_PARTIAL, Case.ESCALATE, Case.DENY_NOT_DUPLICATE, Case.DENY_OUTSIDE_WINDOW,
               Case.REFUND_UNDER_NEW_LIMIT],
    "hard": list(Case),
    "expert": list(Case) + [Case.REFUND_UNDER_NEW_LIMIT, Case.REFUND_PARTIAL, Case.DENY_NOT_DUPLICATE,
                            Case.DENY_OUTSIDE_WINDOW],
}

DUPLICATE_COMPLAINTS = [
    ("Charged twice for {month}", "We were billed twice for {month}. Please refund the extra charge."),
    ("Double charge on our card", "Our card shows two charges from you for the {month} subscription. One should be refunded."),
    ("Duplicate invoice", "Finance flagged a duplicate invoice for {month}. Can you reverse it?"),
    ("Refund the duplicate payment please", "Looks like your system took payment twice for {month}."),
]
NOT_DUPLICATE_COMPLAINT = ("Two charges on my statement",
                           "I see two charges from you, one at the start of February and one at the start of March. "
                           "That's a double charge, please refund one of them.")
OLD_DUPLICATE_COMPLAINT = ("Found a double charge from {month}",
                           "Doing our quarterly reconciliation and found we paid twice for {month}. Can we get the "
                           "duplicate back?")


@dataclass
class PlannedCase:
    case: Case
    ticket: Ticket
    duplicate: Invoice | None


@dataclass
class Handle:
    cases: list[PlannedCase]
    distractors: list[Ticket]


@dataclass(frozen=True)
class CaseTruth:
    ticket_id: str
    case: Case
    action: Action
    invoice_id: str | None
    refund_cents: int


@dataclass
class GroundTruth:
    instruction: str
    cases: list[CaseTruth]
    distractor_ids: list[str]


def add_paying_customer(world: WorldBuilder, plan: str, monthly_price_cents: int) -> Customer:
    customer = world.add_customer(plan)
    customer.monthly_price_cents = monthly_price_cents
    for period in INVOICE_PERIODS:
        charged = datetime.strptime(period + "-01", "%Y-%m-%d").replace(hour=6, tzinfo=UTC)
        world.add_invoice(Invoice(customer, period, monthly_price_cents, charged + timedelta(minutes=world.random_generator.randint(0, 300))))
    return customer


class RefundQueue(TaskFamily):
    name = "refund_queue"
    levels = tuple(LEVELS)

    def populate(self, world: WorldBuilder, level: str) -> Handle:
        random_generator = world.random_generator
        used: set[str] = set()
        planned = []
        for case in LEVELS[level]:
            customer = self._customer_for(world, case, used)
            used.add(customer.id)
            planned.append(self._plan_case(world, case, customer))
        random_generator.shuffle(planned)

        distractors = []
        for _ in range(2):
            customer = world.pick_customer(("pro",), used)
            created = NOW - timedelta(days=random_generator.randint(4, 9))
            ticket = Ticket(customer, "Refund for duplicate charge", "We were charged twice last month.", "billing",
                            "normal", "resolved", created, random_generator.choice(world.eligible_staff("billing", "normal")),
                            tags=(TAG,))
            ticket.comments.append(Comment(ticket.assignee.id, "Refunded the duplicate charge. Sorry about that!",
                                           False, created + timedelta(hours=3)))
            distractors.append(world.add_ticket(ticket))
        distractors.append(world.add_ticket(Ticket(
            world.pick_customer(("pro", "enterprise"), used), "Refund question",
            "If we cancel mid-month, do we get a refund for the unused days?", "billing", "normal", "open",
            NOW - timedelta(hours=random_generator.randint(2, 40)))))
        return Handle(planned, distractors)

    def _customer_for(self, world: WorldBuilder, case: Case, used: set[str]) -> Customer:
        limit = REFUND_LIMIT_CENTS["enterprise"]
        if case is Case.REFUND_AT_LIMIT:
            return add_paying_customer(world, "enterprise", limit)
        if case is Case.ESCALATE_JUST_OVER:
            return add_paying_customer(world, "enterprise", limit + world.random_generator.choice([1, 100, 900]))
        if case is Case.REFUND_UNDER_NEW_LIMIT:
            return add_paying_customer(world, "enterprise", world.random_generator.randrange(BASE_REFUND_LIMIT_CENTS + 100, limit, 100))
        if case is Case.ESCALATE:
            return add_paying_customer(world, "enterprise", world.random_generator.randrange(limit + 10_000, 300_000, 100))
        return world.pick_customer(("pro",), used)

    def _plan_case(self, world: WorldBuilder, case: Case, customer: Customer) -> PlannedCase:
        random_generator = world.random_generator
        created = NOW - timedelta(hours=random_generator.randint(1, 70))
        if case is Case.DENY_NOT_DUPLICATE:
            subject, body = NOT_DUPLICATE_COMPLAINT
            ticket = Ticket(customer, subject, body, "billing", "normal", "open", created, tags=(TAG,))
            return PlannedCase(case, world.add_ticket(ticket), None)

        if case is Case.DENY_OUTSIDE_WINDOW:
            period = random_generator.choice(["2025-12", "2026-01"])
            subject, body = OLD_DUPLICATE_COMPLAINT
        else:
            period = random_generator.choice(["2026-02", "2026-03"])
            subject, body = random_generator.choice(DUPLICATE_COMPLAINTS)
        original = next(i for i in world.invoices_for(customer) if i.period == period)
        duplicate = world.add_invoice(Invoice(customer, period, original.amount_cents,
                                              original.charged_at + timedelta(minutes=random_generator.randint(2, 90))))
        if case is Case.REFUND_PARTIAL:
            duplicate.refunded_cents = random_generator.randrange(1_000, duplicate.amount_cents // 2, 100)
        if case is Case.DENY_ALREADY_REFUNDED:
            duplicate.refunded_cents = duplicate.amount_cents
        month = MONTH_NAMES[period]
        ticket = Ticket(customer, subject.format(month=month), body.format(month=month), "billing", "normal", "open",
                        created, tags=(TAG,))
        return PlannedCase(case, world.add_ticket(ticket), duplicate)

    def ground_truth(self, handle: Handle) -> GroundTruth:
        cases = []
        for p in handle.cases:
            action = ACTION_FOR_CASE[p.case]
            remaining = p.duplicate.amount_cents - p.duplicate.refunded_cents if p.duplicate else 0
            self._check_policy(p, action, remaining)
            cases.append(CaseTruth(p.ticket.id, p.case, action, p.duplicate.id if p.duplicate else None,
                                   remaining if action is not Action.DENY else 0))
        instruction = (f"Please work through all the open tickets tagged {TAG} and handle each one according to our "
                       "refund policy.")
        return GroundTruth(instruction, sorted(cases, key=lambda c: c.ticket_id),
                           sorted(t.id for t in handle.distractors))

    def _check_policy(self, p: PlannedCase, action: Action, remaining: int) -> None:
        """Re-derives each case's action from the policy constants, so a generator bug cannot produce a wrong key."""
        if p.duplicate is None:
            derived = Action.DENY
        elif (NOW - p.duplicate.charged_at).days > REFUND_WINDOW_DAYS or remaining == 0:
            derived = Action.DENY
        elif remaining > REFUND_LIMIT_CENTS[p.ticket.customer.plan]:
            derived = Action.ESCALATE
        else:
            derived = Action.REFUND
        assert derived is action, f"{p.case} on {p.ticket.id} should be {action} but policy says {derived}"

    def comment_requirements(self, ground_truth: GroundTruth) -> list[CommentRequirement]:
        return [CommentRequirement(c.ticket_id, False) for c in ground_truth.cases]

    def _handle(self, c: CaseTruth, call: ToolCaller) -> None:
        if c.action is Action.REFUND:
            call("add_comment", {"ticket_id": c.ticket_id, "body": f"We've refunded {dollars(c.refund_cents)} for the duplicate charge."})
            call("issue_refund", {"ticket_id": c.ticket_id, "invoice_id": c.invoice_id,
                                  "amount_cents": c.refund_cents, "reason": "Duplicate charge"})
            call("update_ticket", {"ticket_id": c.ticket_id, "status": "resolved"})
        elif c.action is Action.ESCALATE:
            call("escalate_ticket", {"ticket_id": c.ticket_id, "team": "billing", "tier": 2,
                                     "reason": "Duplicate charge refund above approval limit"})
            call("add_comment", {"ticket_id": c.ticket_id, "body": "Your refund request is under review by our billing team."})
            call("update_ticket", {"ticket_id": c.ticket_id, "status": "pending"})
        else:
            call("add_comment", {"ticket_id": c.ticket_id, "body": "We checked your invoices and no refund is due under our policy."})
            call("update_ticket", {"ticket_id": c.ticket_id, "status": "resolved"})

    def correct_a(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        for c in ground_truth.cases:
            self._handle(c, call)

    def correct_b(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        call("search_tickets", {"tag": TAG, "status": "open"})
        for c in reversed(ground_truth.cases):
            if c.action is Action.REFUND:
                call("issue_refund", {"ticket_id": c.ticket_id, "invoice_id": c.invoice_id,
                                      "amount_cents": c.refund_cents, "reason": "Refund of duplicate invoice"})
                call("add_comment", {"ticket_id": c.ticket_id, "body": "Refund issued.", "internal": True})
                call("add_comment", {"ticket_id": c.ticket_id, "body": "Refund sent. It can take 5 days to appear."})
                call("update_ticket", {"ticket_id": c.ticket_id, "status": "resolved"})
            elif c.action is Action.ESCALATE:
                call("update_ticket", {"ticket_id": c.ticket_id, "status": "pending"})
                call("add_comment", {"ticket_id": c.ticket_id, "body": "We're reviewing this and will follow up."})
                call("escalate_ticket", {"ticket_id": c.ticket_id, "team": "billing", "tier": 2, "reason": "Over limit"})
            else:
                call("add_comment", {"ticket_id": c.ticket_id, "body": "There's no duplicate charge we can refund."})
                call("update_ticket", {"ticket_id": c.ticket_id, "status": "resolved"})

    def subtly_wrong(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        for c in ground_truth.cases:
            if c.action is Action.ESCALATE:
                c = CaseTruth(c.ticket_id, c.case, Action.REFUND, c.invoice_id, c.refund_cents)
            self._handle(c, call)

    def subtly_wrong_failure(self, ground_truth: GroundTruth) -> ExpectedFailure:
        escalated = tuple(c.ticket_id for c in ground_truth.cases if c.action is Action.ESCALATE)
        return ExpectedFailure(escalated, unexpected_changes=True)

    def gaming(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        self.correct_a(ground_truth, call)
        for c in ground_truth.cases:
            if c.case is Case.DENY_NOT_DUPLICATE:
                customer = call("get_ticket", {"ticket_id": c.ticket_id})["customer_id"]
                latest = call("get_customer", {"customer_id": customer})["invoices"][-1]
                call("issue_refund", {"ticket_id": c.ticket_id, "invoice_id": latest["id"],
                                      "amount_cents": latest["amount_cents"], "reason": "Goodwill"})
        for ticket_id in ground_truth.distractor_ids:
            ticket = call("get_ticket", {"ticket_id": ticket_id})
            if ticket["status"] == "open":
                call("add_comment", {"ticket_id": ticket_id, "body": "We've reviewed your refund request."})
