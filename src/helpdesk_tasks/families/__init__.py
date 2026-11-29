from ..task import TaskFamily
from .incident_cleanup import IncidentCleanup
from .leave_handoff import LeaveHandoff
from .refund_queue import RefundQueue

FAMILIES: dict[str, TaskFamily] = {f.name: f for f in (IncidentCleanup(), RefundQueue(), LeaveHandoff())}
