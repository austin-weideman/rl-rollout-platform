"""Company policy. The knowledge base text and the answer keys are both generated from these values."""

BASE_REFUND_LIMIT_CENTS = 50_000
REFUND_LIMIT_CENTS = {"free": BASE_REFUND_LIMIT_CENTS, "pro": BASE_REFUND_LIMIT_CENTS, "enterprise": 100_000}
REFUND_WINDOW_DAYS = 60

INCIDENT_PRIMARY_PRIORITY = {"enterprise": "urgent", "pro": "high", "free": "high"}
INCIDENT_ESCALATION_PLANS = ("enterprise",)
INCIDENT_ESCALATION = ("technical", 2)

TEAM_FOR_CATEGORY = {"billing": "billing", "technical": "technical", "account": "general"}
TIER_FOR_PRIORITY = {"urgent": 2, "high": 2, "normal": 1, "low": 1}


def dollars(cents: int) -> str:
    return f"${cents / 100:,.2f}"


INCIDENT_PROCEDURE = f"""Incident handling procedure

When an incident is resolved, clean up the support queue for it:

1. Find every open or pending ticket caused by the incident. Start from the incident's start and end time, but read the tickets: customers describe the same problem in different words, do not always pick the right category, and sometimes write in hours after the incident ended about a failure that happened during it. Tickets that are already resolved or closed stay as they are.
2. Link every affected ticket to the incident, including duplicates.
3. If one customer opened more than one affected ticket, keep their earliest ticket as the primary and mark each later one as a duplicate of it.
4. Set the priority of each primary ticket by the customer's plan: {", ".join(f"{plan} = {p}" for plan, p in INCIDENT_PRIMARY_PRIORITY.items())}. Do not change the priority of duplicates.
5. Post one public reply on each primary ticket. Name the incident ID, say the issue is fixed, and ask the customer to retry.
6. Set each primary ticket to pending while we wait for the customer to confirm.
7. Do not reassign tickets during cleanup.
"""

REFUND_POLICY = f"""Refund policy

We refund duplicate charges. A duplicate charge means two invoices for the same customer and the same billing period. The later-charged invoice of the pair is the duplicate.

1. Check the customer's invoices. Customers often mistake two consecutive monthly charges for a duplicate. If there is no duplicate charge, no refund is due.
2. Refund only the part of the duplicate invoice that has not already been refunded. If it has been fully refunded already, no refund is due.
3. We only refund duplicate invoices charged within the last {REFUND_WINDOW_DAYS} days. Older duplicates are not refunded.
4. Support staff can approve refunds up to {dollars(BASE_REFUND_LIMIT_CENTS)}. For a larger refund, do not issue it. Escalate the ticket to the billing team, tier 2, and set the ticket to pending.

Closing the ticket:
- Refund issued: post a public reply with the amount, then set the ticket to resolved.
- Escalated: post a public reply saying the refund is under review, then set the ticket to pending.
- No refund due: post a public reply explaining why, then set the ticket to resolved.
"""

LEAVE_PROCEDURE = """Staff leave and ticket reassignment

When a staff member starts a leave:

1. Set their status to on_leave.
2. Reassign each of their open and pending tickets. Leave their resolved and closed tickets as they are.
3. A ticket can go only to an active staff member on the team for its category: billing tickets to the billing team, technical tickets to the technical team, account tickets to the general team.
4. Urgent and high priority tickets go to tier 2. Normal and low priority tickets go to tier 1.
5. Among the eligible staff, choose the one with the fewest open and pending tickets at that moment. Break ties by the lowest staff ID.
6. Reassign the oldest ticket first, and count each reassignment before choosing the next assignee.
7. Add an internal note to each reassigned ticket naming the staff member who went on leave.
"""

FILLER_ARTICLES = [
    ("Resetting a customer's password", "Customers can reset their password from the login page. Staff cannot see passwords. If the reset email does not arrive, check the spam folder and confirm the email on the account."),
    ("Setting up single sign-on", "Enterprise customers can enable SAML single sign-on under Settings > Security. Support can share the metadata URL but cannot change a customer's identity provider settings."),
    ("API rate limits", "The public API allows 600 requests per minute per workspace. Customers who hit the limit receive HTTP 429 responses and should back off and retry."),
    ("Changing a billing address", "Customers can change their billing address under Settings > Billing. The new address appears on the next invoice. Past invoices cannot be reissued."),
    ("Plan comparison", "Free plans include 3 seats. Pro plans include 25 seats and email support. Enterprise plans include unlimited seats, single sign-on, and a named account manager."),
    ("Exporting workspace data", "Admins can export all workspace data as CSV from Settings > Data. Exports over 1 GB are emailed as a download link."),
    ("Tone guide for public replies", "Public replies should be short and friendly. Thank the customer, say what we did, and say what happens next. Do not mention internal tools or staff names."),
]

INCIDENT_PROCEDURE_UPDATE = f"""Incident procedure update (March 2026)

This update adds to the incident handling procedure. For every primary ticket from a customer on the {" or ".join(INCIDENT_ESCALATION_PLANS)} plan, also escalate the ticket to the {INCIDENT_ESCALATION[0]} team, tier {INCIDENT_ESCALATION[1]}, so engineering can confirm the account is healthy. Everything else in the procedure is unchanged.
"""

REFUND_POLICY_UPDATE = f"""Refund approval limits update (February 2026)

Effective February 1, 2026, the approval limit for refunds to enterprise customers is {dollars(REFUND_LIMIT_CENTS["enterprise"])}. The limit for every other plan is unchanged. Everything else in the refund policy is unchanged.
"""

KNOWLEDGE_BASE_ARTICLES = [
    ("Incident handling procedure", INCIDENT_PROCEDURE),
    ("Incident procedure update (March 2026)", INCIDENT_PROCEDURE_UPDATE),
    ("Refund policy", REFUND_POLICY),
    ("Refund approval limits update (February 2026)", REFUND_POLICY_UPDATE),
    ("Staff leave and ticket reassignment", LEAVE_PROCEDURE),
    *FILLER_ARTICLES,
]
