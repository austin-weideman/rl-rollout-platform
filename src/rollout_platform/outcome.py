"""Every rollout execution ends in exactly one of these. An infrastructure failure is never turned into a reward."""

from dataclasses import dataclass
from enum import Enum
from typing import Literal


class AgentStop(Enum):
    FINISHED = "finished"
    MAX_TURNS = "max_turns"
    TIME_LIMIT = "time_limit"
    CONTEXT_LIMIT = "context_limit"


class FailureStage(Enum):
    SANDBOX = "sandbox"
    MODEL_API = "model_api"
    GRADING = "grading"
    TIMEOUT = "timeout"
    INTERNAL = "internal"


@dataclass(frozen=True)
class Graded:
    reward: float
    score: float
    agent_stop: AgentStop
    kind: Literal["graded"] = "graded"


@dataclass(frozen=True)
class InfraFailure:
    stage: FailureStage
    reason: str
    kind: Literal["infra_failure"] = "infra_failure"


Outcome = Graded | InfraFailure
