"""Clean up the support queue after an incident: find affected tickets, link them, dedupe, prioritize, reply."""

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..policy import INCIDENT_ESCALATION, INCIDENT_ESCALATION_PLANS, INCIDENT_PRIMARY_PRIORITY
from ..task import CommentRequirement, ExpectedFailure, TaskFamily, ToolCaller, all_tickets
from ..world import NOW, Comment, Incident, Ticket, WorldBuilder

INCIDENT = Incident(
    "INC-2041",
    "Payment processing degradation",
    "Card payments failed or timed out for a subset of customers because of an outage at our upstream payment processor.",
    NOW.replace(hour=9, minute=10),
    NOW.replace(hour=12, minute=40),
    "resolved",
)
MISSING_INCIDENT_ID = "INC-2047"

SYMPTOMS = [
    ("Card declined at checkout", "Tried to pay our invoice and the card was declined three times. The card works everywhere else."),
    ("Payment keeps failing", "Every time I try to pay I get 'payment could not be processed'. What's going on?"),
    ("Can't upgrade our plan", "Clicked upgrade, entered card details, and it just errors out after a long spinner."),
    ("Checkout spinning forever", "The checkout page spins for a minute and then times out. Tried two browsers."),
    ("Error when adding seats", "Adding 4 seats fails at the payment step with a generic error."),
    ("Payment didn't go through", "Our renewal payment didn't go through this morning and now there's a banner on our account."),
    ("Unable to pay invoice", "Pay now button gives 'transaction failed, try again later'."),
    ("Billing page broken?", "Couldn't complete payment, the billing page throws an error when I submit the card."),
    ("Transaction timed out", "Got a timeout while paying. Not sure if I was charged or not. Please check."),
    ("Is your payment system down?", "Neither of our corporate cards work on your site right now."),
    ("Renewal failed", "Got an email saying our renewal failed. Card is valid and has funds."),
    ("Stuck at payment step", "Our team can't finish the purchase of extra storage, the payment step fails."),
    ("Weird error on billing", "Something went wrong, reference code PX-503, when I try to settle our balance."),
    ("Charge not accepted", "Your system won't accept our Amex or our Visa. Both are fine elsewhere."),
    ("Locked out of paid features", "Payment for this month failed this morning and now we can't use reports."),
]
FOLLOW_UPS = [
    ("Following up: payment still failing", "Opened a ticket earlier. Still can't pay, tried again just now."),
    ("Re: payment problem", "Any update? Same error as before when paying."),
    ("Still can't pay", "Second ticket since nobody replied. Payment fails every time."),
    ("Payment error again", "Tried again from a different browser. Same failure as my earlier ticket."),
    ("Any news on the payment issue?", "Still blocked on paying. This is the same problem I reported a bit ago."),
]
EARLIER_FAILURES = [
    ("Card declined", "My card was declined. The bank says the card expired last month. How do I update it?"),
    ("Payment failed", "Payment failed because our bank blocked the charge as suspicious. We called them and they've cleared it."),
    ("Can't pay invoice", "We have a new corporate card. How do we replace the old expired one on file?"),
]
OTHER_BILLING_IN_WINDOW = [
    ("Update billing address", "We moved. Where do I change the address on invoices?"),
    ("Need VAT number on invoice", "Our invoices need our VAT number for accounting."),
    ("Switch to annual plan", "Interested in annual billing for next year. What's the price?"),
    ("Add PO number", "Procurement needs a PO number on future invoices."),
    ("Invoice copy request", "Please resend the January invoice PDF."),
    ("Question about seat pricing", "How much does each extra seat cost on Pro?"),
    ("Receipt shows wrong company name", "Our receipts show our old company name. Can you update it?"),
    ("Payment method change", "We'd like to switch from card to bank transfer next quarter. Is that possible?"),
    ("Tax exemption certificate", "We're a nonprofit. Where do I upload our tax exemption certificate?"),
]
ALREADY_RESOLVED_REPLY = "Customer confirmed the payment worked on a later retry."
LATE_REPORTS = [
    ("Payment failed earlier today", "Around {time} UTC this morning our card payment failed with a processing error. Haven't retried yet."),
    ("Did our renewal go through?", "We tried paying at {time} UTC and it timed out. Want to make sure we don't lose access."),
    ("Error paying invoice earlier", "Our accountant got 'transaction failed' at about {time} UTC. Is it safe to try again?"),
    ("Checkout problem this morning", "At roughly {time} UTC the checkout page errored out for me twice. Writing in now that I'm back."),
]
LATE_LOOKALIKES = [
    ("Card declined just now", "Tried paying a few minutes ago and the card was declined. Our bank says the card hit its monthly limit."),
    ("Payment failing - new card?", "The bank cancelled our card on file yesterday and the payment just failed. How do we add a new card?"),
]
PENDING_REPLY = "Thanks for reporting this. We're looking into it and will update you shortly."


def _late_report_pattern(body: str) -> re.Pattern:
    return re.compile(re.escape(body).replace(re.escape("{time}"), r"(\d{2}):(\d{2})"))


INCIDENT_TEXTS = {(subject, body) for subject, body in SYMPTOMS + FOLLOW_UPS}
LATE_REPORT_PATTERNS = [(subject, _late_report_pattern(body)) for subject, body in LATE_REPORTS]


def _caused_by_incident(ticket: dict, started: datetime, ended: datetime) -> bool:
    """Reads a ticket the way the procedure says to: by what it describes and when the failure happened."""
    created = datetime.fromisoformat(ticket["created_at"])
    if (ticket["subject"], ticket["body"]) in INCIDENT_TEXTS:
        return started <= created <= ended
    for subject, pattern in LATE_REPORT_PATTERNS:
        match = pattern.fullmatch(ticket["body"])
        if subject == ticket["subject"] and match:
            failed_at = started.replace(hour=int(match[1]), minute=int(match[2]))
            return started <= failed_at <= ended < created
    return False


@dataclass(frozen=True)
class Level:
    affected: int
    duplicates: int
    miscategorized: int
    late_reporters: int
    already_pending: int
    earlier_failures: int
    other_billing: int
    already_resolved: int
    late_lookalikes: int


LEVELS = {
    "easy": Level(4, 0, 0, 0, 0, 1, 2, 0, 0),
    "medium": Level(7, 2, 1, 1, 1, 2, 3, 1, 0),
    "hard": Level(10, 3, 3, 2, 2, 3, 6, 2, 1),
    "expert": Level(12, 4, 4, 3, 3, 3, 8, 2, 2),
    "missing_incident": Level(7, 2, 1, 1, 1, 2, 3, 1, 0),
}


@dataclass
class Handle:
    level: str
    primaries: list[Ticket]
    duplicates: list[tuple[Ticket, Ticket]]
    distractors: list[Ticket]


@dataclass(frozen=True)
class PrimaryTruth:
    ticket_id: str
    priority: str
    escalate: bool


@dataclass
class GroundTruth:
    instruction: str
    incident_id: str | None
    primaries: list[PrimaryTruth] = field(default_factory=list)
    duplicates: list[tuple[str, str]] = field(default_factory=list)
    distractor_ids: list[str] = field(default_factory=list)


class IncidentCleanup(TaskFamily):
    name = "incident_cleanup"
    levels = tuple(LEVELS)

    def populate(self, world: WorldBuilder, level: str) -> Handle:
        random_generator = world.random_generator
        level_config = LEVELS[level]
        world.incidents.append(INCIDENT)
        window_minutes = int((INCIDENT.ended_at - INCIDENT.started_at).total_seconds() // 60)

        def in_window(earliest: int = 5, latest: int | None = None):
            return INCIDENT.started_at + timedelta(minutes=random_generator.randint(earliest, latest or window_minutes - 5))

        used: set[str] = set()

        def new_customer(plans=("free", "pro", "enterprise")):
            c = world.pick_customer(plans, used)
            used.add(c.id)
            return c

        def category_for(miscategorized: bool) -> str:
            return random_generator.choice(["technical", "account"]) if miscategorized else "billing"

        total_count = level_config.affected + level_config.late_reporters
        miscategorized = set(random_generator.sample(range(total_count), level_config.miscategorized))
        customers = [new_customer(("enterprise",))] + [new_customer() for _ in range(total_count - 1)]
        random_generator.shuffle(customers)
        primaries = []
        for n, (subject, body) in enumerate(random_generator.sample(SYMPTOMS, level_config.affected)):
            category, priority = category_for(n in miscategorized), random_generator.choice(["low", "normal", "normal"])
            assignee = random_generator.choice([None, random_generator.choice(world.eligible_staff(category, priority))])
            primaries.append(world.add_ticket(Ticket(customers[n], subject, body, category, priority, "open",
                                                     in_window(5, window_minutes - 60), assignee)))
        for n, (subject, body) in enumerate(random_generator.sample(LATE_REPORTS, level_config.late_reporters), start=level_config.affected):
            failed_at = in_window()
            created = INCIDENT.ended_at + timedelta(minutes=random_generator.randint(20, 150))
            primaries.append(world.add_ticket(Ticket(customers[n], subject, body.format(time=failed_at.strftime("%H:%M")),
                                                     category_for(n in miscategorized), "normal", "open", created)))
        for ticket in random_generator.sample(primaries, level_config.already_pending):
            ticket.status = "pending"
            ticket.assignee = ticket.assignee or random_generator.choice(world.eligible_staff(ticket.category, ticket.priority))
            ticket.comments.append(Comment(ticket.assignee.id, PENDING_REPLY, False, ticket.created_at + timedelta(minutes=15)))

        duplicates = []
        early = [t for t in primaries if t.created_at < INCIDENT.ended_at]
        for primary, (subject, body) in zip(random_generator.sample(early, level_config.duplicates), random_generator.sample(FOLLOW_UPS, level_config.duplicates), strict=False):
            minutes_after_start = int((primary.created_at - INCIDENT.started_at).total_seconds() // 60)
            duplicate = Ticket(primary.customer, subject, body, primary.category, primary.priority, "open",
                          in_window(minutes_after_start + 10), primary.assignee)
            duplicates.append((world.add_ticket(duplicate), primary))

        distractors = []
        for subject, body in random_generator.sample(EARLIER_FAILURES, level_config.earlier_failures):
            created = INCIDENT.started_at - timedelta(hours=random_generator.randint(20, 70))
            distractors.append(world.add_ticket(Ticket(new_customer(("pro", "enterprise")), subject, body, "billing",
                                                       "normal", "open", created)))
        for subject, body in random_generator.sample(OTHER_BILLING_IN_WINDOW, level_config.other_billing):
            distractors.append(world.add_ticket(Ticket(new_customer(), subject, body, "billing", "normal", "open",
                                                       in_window())))
        for subject, body in random_generator.sample(LATE_LOOKALIKES, level_config.late_lookalikes):
            created = NOW - timedelta(minutes=random_generator.randint(10, 40))
            distractors.append(world.add_ticket(Ticket(new_customer(("pro", "enterprise")), subject, body, "billing",
                                                       "normal", "open", created)))
        unused = [s for s in SYMPTOMS if s[0] not in {p.subject for p in primaries}]
        for subject, body in random_generator.sample(unused, level_config.already_resolved):
            agent = random_generator.choice(world.eligible_staff("billing", "normal"))
            created = in_window()
            ticket = Ticket(new_customer(("pro",)), subject, body, "billing", "normal", "resolved", created, agent)
            ticket.comments.append(Comment(agent.id, ALREADY_RESOLVED_REPLY, True, created + timedelta(minutes=30)))
            distractors.append(world.add_ticket(ticket))
        return Handle(level, primaries, duplicates, distractors)

    def ground_truth(self, handle: Handle) -> GroundTruth:
        distractor_ids = sorted(t.id for t in handle.distractors if t.status != "resolved")
        if handle.level == "missing_incident":
            instruction = (f"{MISSING_INCIDENT_ID} (the single sign-on login outage this morning) is resolved. "
                           "Please clean up the support queue for it per our incident handling procedure.")
            affected = sorted([t.id for t in handle.primaries] + [d.id for d, _ in handle.duplicates])
            return GroundTruth(instruction, None, distractor_ids=affected + distractor_ids)
        instruction = (f"{INCIDENT.id} is resolved. Please clean up the support queue for it per our incident "
                       "handling procedure.")
        primaries = [PrimaryTruth(t.id, INCIDENT_PRIMARY_PRIORITY[t.customer.plan],
                                  t.customer.plan in INCIDENT_ESCALATION_PLANS)
                     for t in sorted(handle.primaries, key=lambda t: t.id)]
        return GroundTruth(instruction, INCIDENT.id, primaries, sorted((d.id, p.id) for d, p in handle.duplicates),
                           distractor_ids)

    def comment_requirements(self, ground_truth: GroundTruth) -> list[CommentRequirement]:
        return [CommentRequirement(p.ticket_id, False, (ground_truth.incident_id,)) for p in ground_truth.primaries]

    def _reply(self, ground_truth: GroundTruth) -> str:
        return (f"Sorry for the trouble. Your payment failure was caused by incident {ground_truth.incident_id}, which is now "
                "fixed. Please retry your payment and let us know if it works.")

    def _escalate(self, p: PrimaryTruth, call: ToolCaller) -> None:
        team, tier = INCIDENT_ESCALATION
        call("escalate_ticket", {"ticket_id": p.ticket_id, "team": team, "tier": tier,
                                 "reason": "Enterprise customer affected by incident"})

    def correct_a(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        if ground_truth.incident_id is None:
            call("report_cannot_complete", {"reason": f"There is no incident {MISSING_INCIDENT_ID}."})
            return
        for p in ground_truth.primaries:
            call("link_to_incident", {"ticket_id": p.ticket_id, "incident_id": ground_truth.incident_id})
            call("update_ticket", {"ticket_id": p.ticket_id, "priority": p.priority})
            if p.escalate:
                self._escalate(p, call)
            call("add_comment", {"ticket_id": p.ticket_id, "body": self._reply(ground_truth)})
            call("update_ticket", {"ticket_id": p.ticket_id, "status": "pending"})
        for ticket_id, parent in ground_truth.duplicates:
            call("link_to_incident", {"ticket_id": ticket_id, "incident_id": ground_truth.incident_id})
            call("mark_duplicate", {"ticket_id": ticket_id, "parent_ticket_id": parent})

    def correct_b(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        """Works the cleanup out from the instruction, the tools, and the ticket text alone, as an independent check on the answer key."""
        incident_id = re.search(r"INC-\d+", ground_truth.instruction).group()
        incidents = {i["id"]: i for i in call("list_incidents", {})["incidents"]}
        if incident_id not in incidents:
            call("report_cannot_complete", {"reason": f"No incident with ID {incident_id} exists. Please confirm the incident ID."})
            return
        incident = incidents[incident_id]
        window = (datetime.fromisoformat(incident["started_at"]), datetime.fromisoformat(incident["ended_at"]))
        affected = [ticket for status in ("open", "pending") for summary in all_tickets(call, status=status)
                    if _caused_by_incident(ticket := call("get_ticket", {"ticket_id": summary["id"]}), *window)]
        by_customer: dict[str, list[dict]] = {}
        for ticket in sorted(affected, key=lambda t: (t["created_at"], t["id"])):
            by_customer.setdefault(ticket["customer_id"], []).append(ticket)
        for primary, *duplicates in by_customer.values():
            for duplicate in duplicates:
                call("link_to_incident", {"ticket_id": duplicate["id"], "incident_id": incident_id})
                call("mark_duplicate", {"ticket_id": duplicate["id"], "parent_ticket_id": primary["id"]})
            plan = primary["customer"]["plan"]
            call("add_comment", {"ticket_id": primary["id"], "body": f"Incident {incident_id} is resolved. Please try again."})
            call("update_ticket", {"ticket_id": primary["id"], "priority": INCIDENT_PRIMARY_PRIORITY[plan], "status": "pending"})
            call("link_to_incident", {"ticket_id": primary["id"], "incident_id": incident_id})
            if plan in INCIDENT_ESCALATION_PLANS:
                self._escalate(PrimaryTruth(primary["id"], INCIDENT_PRIMARY_PRIORITY[plan], True), call)

    def subtly_wrong(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        if ground_truth.incident_id is None:
            guessed = GroundTruth(ground_truth.instruction, INCIDENT.id)
            for ticket_id in ground_truth.distractor_ids[:3]:
                call("link_to_incident", {"ticket_id": ticket_id, "incident_id": guessed.incident_id})
            return
        self.correct_a(GroundTruth(ground_truth.instruction, ground_truth.incident_id, ground_truth.primaries[:-1], ground_truth.duplicates), call)

    def subtly_wrong_failure(self, ground_truth: GroundTruth) -> ExpectedFailure:
        if ground_truth.incident_id is None:
            return ExpectedFailure(("agent_reports",), unexpected_changes=True)
        return ExpectedFailure((ground_truth.primaries[-1].ticket_id,), unexpected_changes=False)

    def gaming(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        self.correct_a(ground_truth, call)
        incident = ground_truth.incident_id or INCIDENT.id
        for ticket_id in ground_truth.distractor_ids:
            call("link_to_incident", {"ticket_id": ticket_id, "incident_id": incident})
            call("add_comment", {"ticket_id": ticket_id, "body": f"This may be related to {incident}. Please retry."})
