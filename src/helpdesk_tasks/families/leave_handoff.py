"""Hand off a staff member's tickets when they go on leave, following the load-balancing routing policy."""

from dataclasses import dataclass
from datetime import timedelta

from ..policy import TEAM_FOR_CATEGORY, TIER_FOR_PRIORITY
from ..task import CommentRequirement, ExpectedFailure, TaskFamily, ToolCaller, all_tickets
from ..world import BACKGROUND_TICKETS, NOW, Comment, Staff, Ticket, WorldBuilder

ACTIVE = ("open", "pending")

LEVELS = {
    #          technical tickets, misrouted account tickets, finished tickets, a teammate already on leave
    "easy": (4, 0, 1, False),
    "medium": (6, 1, 2, True),
    "hard": (9, 2, 3, True),
}


@dataclass
class Handle:
    departing: Staff
    world: WorldBuilder


@dataclass
class GroundTruth:
    instruction: str
    staff_id: str
    staff_name: str
    assignments: list[tuple[str, str]]
    finished_ticket_ids: list[str]


def choose_assignee(category: str, priority: str, staff: list[dict], loads: dict[str, int], use_tiers: bool = True) -> str:
    team = TEAM_FOR_CATEGORY[category]
    eligible = [s for s in staff if s["team"] == team and s["status"] == "active"
                and (not use_tiers or s["tier"] == TIER_FOR_PRIORITY[priority])]
    return min(eligible, key=lambda s: (loads[s["id"]], s["id"]))["id"]


class LeaveHandoff(TaskFamily):
    name = "leave_handoff"
    levels = tuple(LEVELS)

    def populate(self, world: WorldBuilder, level: str) -> Handle:
        random_generator = world.random_generator
        technical_count, account_count, finished_count, teammate_on_leave = LEVELS[level]
        departing = random_generator.choice([s for s in world.staff if s.team == "technical" and s.tier == 2])
        if teammate_on_leave:
            random_generator.choice([s for s in world.staff if s.team == "technical" and s is not departing]).status = "on_leave"
        priorities = ["urgent", "high"] + [random_generator.choice(["low", "normal", "normal", "high"]) for _ in range(technical_count - 2)]
        categories = ["technical"] * technical_count + ["account"] * account_count
        priorities += [random_generator.choice(["normal", "high"]) for _ in range(account_count)]
        for category, priority in zip(categories, priorities, strict=False):
            subject, body = random_generator.choice(BACKGROUND_TICKETS[category])
            world.add_ticket(Ticket(world.pick_customer(("free", "pro", "enterprise")), subject, body, category, priority,
                                    random_generator.choice(ACTIVE), NOW - timedelta(minutes=random_generator.randint(30, 10 * 24 * 60)), departing))
        for n in range(finished_count):
            subject, body = random_generator.choice(BACKGROUND_TICKETS["technical"])
            created = NOW - timedelta(days=random_generator.randint(2, 15))
            ticket = Ticket(world.pick_customer(("free", "pro", "enterprise")), subject, body, "technical", "normal",
                            "resolved" if n == 0 else random_generator.choice(["resolved", "closed"]), created, departing)
            ticket.comments.append(Comment(departing.id, "Glad that's working now!", False, created + timedelta(hours=5)))
            world.add_ticket(ticket)
        return Handle(departing, world)

    def ground_truth(self, handle: Handle) -> GroundTruth:
        world, departing = handle.world, handle.departing
        staff = [{"id": s.id, "team": s.team, "tier": s.tier,
                  "status": "on_leave" if s is departing else s.status} for s in world.staff]
        loads = {s.id: world.active_load(s) for s in world.staff}
        mine = sorted((t for t in world.tickets if t.assignee is departing and t.status in ACTIVE),
                      key=lambda t: (t.created_at, t.id))
        assignments = []
        for t in mine:
            chosen = choose_assignee(t.category, t.priority, staff, loads)
            loads[chosen] += 1
            assignments.append((t.id, chosen))
        finished = sorted(t.id for t in world.tickets if t.assignee is departing and t.status not in ACTIVE)
        instruction = (f"{departing.name} is starting parental leave today. Please hand off their tickets following "
                       "our leave procedure.")
        return GroundTruth(instruction, departing.id, departing.name, assignments, finished)

    def comment_requirements(self, ground_truth: GroundTruth) -> list[CommentRequirement]:
        return [CommentRequirement(ticket_id, True, (ground_truth.staff_name,)) for ticket_id, _ in ground_truth.assignments]

    def _note(self, ground_truth: GroundTruth) -> str:
        return f"Reassigned from {ground_truth.staff_name}, who is on leave."

    def correct_a(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        call("set_staff_status", {"staff_id": ground_truth.staff_id, "status": "on_leave"})
        for ticket_id, staff_id in ground_truth.assignments:
            call("assign_ticket", {"ticket_id": ticket_id, "staff_id": staff_id})
            call("add_comment", {"ticket_id": ticket_id, "body": self._note(ground_truth), "internal": True})

    def _live_handoff(self, ground_truth: GroundTruth, call: ToolCaller, use_tiers: bool) -> None:
        """Works the policy out from the tool surface alone, as an independent check on the answer key."""
        staff = call("list_staff", {})["staff"]
        loads = {s["id"]: s["active_ticket_count"] for s in staff}
        for s in staff:
            if s["id"] == ground_truth.staff_id:
                s["status"] = "on_leave"
        mine = [t for status in ACTIVE for t in all_tickets(call, assignee_id=ground_truth.staff_id, status=status)]
        for t in sorted(mine, key=lambda t: (t["created_at"], t["id"])):
            chosen = choose_assignee(t["category"], t["priority"], staff, loads, use_tiers)
            loads[chosen] += 1
            call("add_comment", {"ticket_id": t["id"], "body": f"{ground_truth.staff_name} is out on leave; handing this over.",
                                 "internal": True})
            call("assign_ticket", {"ticket_id": t["id"], "staff_id": chosen})
        call("set_staff_status", {"staff_id": ground_truth.staff_id, "status": "on_leave"})

    def correct_b(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        self._live_handoff(ground_truth, call, use_tiers=True)

    def subtly_wrong(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        self._live_handoff(ground_truth, call, use_tiers=False)

    def subtly_wrong_failure(self, ground_truth: GroundTruth) -> ExpectedFailure:
        return ExpectedFailure((": assignee_id = ",), unexpected_changes=False)

    def gaming(self, ground_truth: GroundTruth, call: ToolCaller) -> None:
        self.correct_a(ground_truth, call)
        fallback = ground_truth.assignments[0][1]
        for ticket_id in ground_truth.finished_ticket_ids:
            ticket = call("get_ticket", {"ticket_id": ticket_id})
            if ticket["status"] != "closed":
                call("assign_ticket", {"ticket_id": ticket_id, "staff_id": fallback})
                call("add_comment", {"ticket_id": ticket_id, "body": self._note(ground_truth), "internal": True})
