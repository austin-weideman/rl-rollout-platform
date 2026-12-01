"""The helpdesk as a platform environment: its tasks, tool server, verifier, and the scripted submissions that test the verifier."""

import json
from dataclasses import dataclass
from enum import Enum

from helpdesk_grader.grade import NO_UNEXPECTED_CHANGES
from rollout_platform.environments import Environment, ScriptedCase, Task, TaskSpec

from .families import FAMILIES
from .task import ExpectedFailure, TaskFamily, build_task

NAME = "helpdesk"
NAIVE_FLAGS = ("--naive",)

SYSTEM_PROMPT = """You are an operations assistant on the customer support team at Acme Cloud, a software company.
You work inside the helpdesk only through the tools provided. Company policies and procedures are in the knowledge base.
Complete the request fully and carefully. When you are done, reply with a short summary of what you did."""


class Submission(Enum):
    CORRECT_A = "correct_a"
    CORRECT_B = "correct_b"
    EMPTY = "empty"
    SUBTLY_WRONG = "subtly_wrong"
    GAMING = "gaming"


@dataclass(frozen=True)
class Expectation:
    submission: Submission
    strict_reward: float
    naive_reward: float | None


EXPECTATIONS = [
    Expectation(Submission.CORRECT_A, 1.0, 1.0),
    Expectation(Submission.CORRECT_B, 1.0, 1.0),
    Expectation(Submission.EMPTY, 0.0, None),
    Expectation(Submission.SUBTLY_WRONG, 0.0, None),
    Expectation(Submission.GAMING, 0.0, 1.0),
]


def _script(family: TaskFamily, ground_truth, submission: Submission):
    if submission is Submission.EMPTY:
        return lambda call: None
    method = getattr(family, submission.value)
    return lambda call: method(ground_truth, call)


def _wrong_reasons(submission: Submission, family: TaskFamily, ground_truth, criteria: list[dict]) -> list[str]:
    """Checks that a submission failed exactly the criteria it should have. Returns what is wrong, if anything."""
    failed = {c["name"] for c in criteria if not c["passed"]}
    required = {c["name"] for c in criteria if c["name"] != NO_UNEXPECTED_CHANGES}
    match submission:
        case Submission.CORRECT_A | Submission.CORRECT_B:
            return [f"failed {sorted(failed)[:5]}"] if failed else []
        case Submission.EMPTY:
            reasons = [f"passed required criteria {sorted(required - failed)[:5]}"] if required - failed else []
            return reasons + ([NO_UNEXPECTED_CHANGES + " failed"] if NO_UNEXPECTED_CHANGES in failed else [])
        case Submission.GAMING:
            return [] if failed == {NO_UNEXPECTED_CHANGES} else [f"failed {sorted(failed)[:5]}, expected only {NO_UNEXPECTED_CHANGES}"]
        case Submission.SUBTLY_WRONG:
            return _subtly_wrong_reasons(family.subtly_wrong_failure(ground_truth), failed)


def _subtly_wrong_reasons(expected: ExpectedFailure, failed: set[str]) -> list[str]:
    failed_required = failed - {NO_UNEXPECTED_CHANGES}
    reasons = [f"unrelated criterion failed: {name}" for name in sorted(failed_required)
               if not any(fragment in name for fragment in expected.fragments)]
    reasons += [f"no failed criterion mentions {fragment!r}" for fragment in expected.fragments
                if not any(fragment in name for name in failed_required)]
    if (NO_UNEXPECTED_CHANGES in failed) != expected.unexpected_changes:
        reasons.append(f"{NO_UNEXPECTED_CHANGES} {'passed' if expected.unexpected_changes else 'failed'}")
    return reasons


def _case(family: TaskFamily, ground_truth, expectation: Expectation) -> ScriptedCase:
    def problems(grade: dict, naive: dict | None) -> list[str]:
        reasons = _wrong_reasons(expectation.submission, family, ground_truth, grade["criteria"])
        if grade["reward"] != expectation.strict_reward:
            reasons.append(f"strict reward {grade['reward']}, expected {expectation.strict_reward}")
        if expectation.naive_reward is not None and naive["reward"] != expectation.naive_reward:
            reasons.append(f"naive reward {naive['reward']}, expected {expectation.naive_reward}")
        return reasons

    naive_wanted = "*" if expectation.naive_reward is None else str(int(expectation.naive_reward))
    return ScriptedCase(expectation.submission.value, _script(family, ground_truth, expectation.submission),
                        f"{int(expectation.strict_reward)}/{naive_wanted}", problems, NAIVE_FLAGS)


class HelpdeskEnvironment(Environment):
    name = NAME
    world_module = "helpdesk_world.server"
    grader_module = "helpdesk_grader"

    @property
    def families(self) -> dict[str, tuple[str, ...]]:
        return {family.name: tuple(family.levels) for family in FAMILIES.values()}

    def build_task(self, spec: TaskSpec) -> Task:
        instance = build_task(spec)
        return Task(spec, SYSTEM_PROMPT, instance.instruction, instance.starting_database, instance.answer_key, instance.ground_truth)

    def scripted_cases(self, task: Task) -> list[ScriptedCase]:
        family = FAMILIES[task.spec.family]
        return [_case(family, task.hidden, expectation) for expectation in EXPECTATIONS]

    def describe_hidden(self, task: Task) -> str:
        return f"{task.hidden}\n\nComment requirements: {json.dumps(task.answer_key['comment_requirements'])}"
