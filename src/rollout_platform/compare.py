"""Compares jobs that ran the same tasks: mean reward per task and overall, with bootstrap confidence intervals."""

import random
from dataclasses import dataclass
from statistics import fmean, stdev

from . import registry
from .store import rows

BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95


@dataclass(frozen=True)
class JobColumn:
    job_id: str
    name: str
    model: str


@dataclass(frozen=True)
class Comparison:
    jobs: list[JobColumn]
    task_ids: list[str]
    """Tasks every job has at least one graded rollout for. Only these are compared."""
    rewards: dict[tuple[str, str], list[float]]
    """Graded rewards by (job id, task id)."""
    references: dict[str, dict[str, float]]
    """Per task, the environment's reference rewards, such as the exact expectation of random picking."""

    def task_mean(self, job_id: str, task_id: str) -> float:
        return fmean(self.rewards[job_id, task_id])

    def task_standard_error(self, job_id: str, task_id: str) -> float | None:
        values = self.rewards[job_id, task_id]
        return stdev(values) / len(values) ** 0.5 if len(values) > 1 else None

    def overall(self, job_id: str) -> float:
        """The mean over tasks of each task's mean reward, so every task counts equally."""
        return fmean(self.task_mean(job_id, task_id) for task_id in self.task_ids)

    def difference_interval(self, job_id: str, baseline_job_id: str) -> tuple[float, float, float]:
        """Overall reward of a job minus the baseline's, with a bootstrap interval that resamples rollouts within each task."""
        rng = random.Random(BOOTSTRAP_SEED)

        def resampled_overall(job: str) -> float:
            return fmean(fmean(rng.choices(self.rewards[job, task_id], k=len(self.rewards[job, task_id]))) for task_id in self.task_ids)

        differences = sorted(resampled_overall(job_id) - resampled_overall(baseline_job_id) for _ in range(BOOTSTRAP_RESAMPLES))
        tail = (1 - CONFIDENCE) / 2
        low, high = differences[int(tail * BOOTSTRAP_RESAMPLES)], differences[int((1 - tail) * BOOTSTRAP_RESAMPLES) - 1]
        return self.overall(job_id) - self.overall(baseline_job_id), low, high


def compare_jobs(job_ids: list[str]) -> Comparison:
    jobs = {row["id"]: JobColumn(row["id"], row["name"], row["model"]) for row in rows("SELECT id, name, model FROM jobs WHERE id = ANY(%s)", job_ids)}
    missing = [job_id for job_id in job_ids if job_id not in jobs]
    if missing:
        raise ValueError(f"no such jobs: {missing}")
    graded = rows("""SELECT r.job_id, r.task_id, r.reward, t.position FROM rollouts r
                     JOIN job_tasks t ON t.job_id = r.job_id AND t.task_id = r.task_id
                     WHERE r.job_id = ANY(%s) AND r.status = 'graded' ORDER BY t.position, r.attempt""", job_ids)
    rewards: dict[tuple[str, str], list[float]] = {}
    for row in graded:
        rewards.setdefault((row["job_id"], row["task_id"]), []).append(row["reward"])
    ordered = list(dict.fromkeys(row["task_id"] for row in graded))
    task_ids = [task_id for task_id in ordered if all((job_id, task_id) in rewards for job_id in job_ids)]
    references = {}
    for task_id in task_ids:
        spec = registry.parse_task_id(task_id)
        environment = registry.environment(spec.environment)
        references[task_id] = environment.reference_rewards(environment.build_task(spec))
    return Comparison([jobs[job_id] for job_id in job_ids], task_ids, rewards, references)
