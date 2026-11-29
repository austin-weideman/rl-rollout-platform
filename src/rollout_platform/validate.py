"""Tests the verifier like code: scripted submissions must get known rewards, for the reasons we expect."""

import asyncio
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from helpdesk_grader.grade import NO_UNEXPECTED_CHANGES
from helpdesk_tasks.families import FAMILIES
from helpdesk_tasks.task import ExpectedFailure, TaskFamily, TaskSpec, build_task

from .agents import ScriptedAgent
from .graders import GraderBackend
from .outcome import Graded
from .rollout import run_rollout_once
from .sandboxes import SandboxBackend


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


async def validate_task(task_spec: TaskSpec, sandbox: SandboxBackend, grader: GraderBackend, out_dir: Path) -> list[str]:
    family, task = FAMILIES[task_spec.family], build_task(task_spec)
    failures, cells = [], []
    for expectation in EXPECTATIONS:
        name = expectation.submission.value
        execution_dir = out_dir / task_spec.task_id / name
        agent = ScriptedAgent(name, _script(family, task.ground_truth, expectation.submission))
        result = await run_rollout_once(task, agent, sandbox, grader, execution_dir)
        if not isinstance(result.outcome, Graded):
            failures.append(f"{task_spec.task_id} {name}: infrastructure failure {result.outcome}")
            cells.append("ERR")
            continue
        naive = await grader.grade(task.answer_key, execution_dir / "final.db", naive=True)
        reasons = _wrong_reasons(expectation.submission, family, task.ground_truth, result.grade["criteria"])
        if result.outcome.reward != expectation.strict_reward:
            reasons.append(f"strict reward {result.outcome.reward}, expected {expectation.strict_reward}")
        if expectation.naive_reward is not None and naive["reward"] != expectation.naive_reward:
            reasons.append(f"naive reward {naive['reward']}, expected {expectation.naive_reward}")
        cells.append(f"{result.outcome.reward:.0f}/{naive['reward']:.0f}" + ("!" if reasons else ""))
        failures += [f"{task_spec.task_id} {name}: {reason}" for reason in reasons]
    print(f"{task_spec.task_id:<38} " + " ".join(f"{c:>12}" for c in cells), flush=True)
    return failures


async def validate_all(seeds: list[int], sandbox: SandboxBackend, grader: GraderBackend, out_dir: Path,
                       concurrency: int) -> list[str]:
    print(f"{'task':<38} " + " ".join(f"{e.submission.value:>12}" for e in EXPECTATIONS))
    print(f"{'':<38} " + " ".join(f"{'want ' + str(int(e.strict_reward)) + '/' + ('*' if e.naive_reward is None else str(int(e.naive_reward))):>12}"
                                  for e in EXPECTATIONS))
    limit = asyncio.Semaphore(concurrency)
    task_specs = [TaskSpec(f.name, level, seed) for f in FAMILIES.values() for level in f.levels for seed in seeds]

    async def one(task_spec: TaskSpec) -> list[str]:
        async with limit:
            return await validate_task(task_spec, sandbox, grader, out_dir)

    results = await asyncio.gather(*(one(s) for s in task_specs))
    return [f for r in results for f in r]
