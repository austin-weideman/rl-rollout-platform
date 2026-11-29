"""Turns a job request into tasks and rollouts. Shared by the command line and the web service."""

from dataclasses import dataclass

from helpdesk_tasks.families import FAMILIES
from helpdesk_tasks.task import TaskSpec, build_task

from . import store
from .backends import Backend
from .limits import MAX_ATTEMPTS_PER_TASK, MAX_ROLLOUTS_PER_JOB, MAX_TASKS_PER_JOB, MAX_TURNS_LIMIT


class InvalidJobRequest(Exception):
    pass


@dataclass(frozen=True)
class JobRequest:
    name: str
    backend: Backend
    model: str
    selectors: tuple[str, ...]
    seeds: tuple[int, ...]
    attempts_per_task: int
    max_turns: int


def parse_task_selector(selector: str, seeds: tuple[int, ...]) -> list[TaskSpec]:
    """Accepts "all", "family", or "family:level"."""
    family_name, _, level = selector.strip().partition(":")
    if family_name != "all" and family_name not in FAMILIES:
        raise InvalidJobRequest(f"unknown task family {family_name!r}; choose from {sorted(FAMILIES)}")
    families = FAMILIES.values() if family_name == "all" else [FAMILIES[family_name]]
    specs = []
    for family in families:
        if level and level not in family.levels:
            raise InvalidJobRequest(f"{family.name} has no level {level!r}; choose from {list(family.levels)}")
        specs += [TaskSpec(family.name, level_name, seed) for level_name in ([level] if level else family.levels) for seed in seeds]
    return specs


def parse_seeds(text: str) -> tuple[int, ...]:
    """Accepts a list like "1,2,5" or ranges like "1-10"."""
    seeds: list[int] = []
    try:
        for part in text.replace(" ", "").split(","):
            start, _, end = part.partition("-")
            span = range(int(start), int(end or start) + 1)
            if len(seeds) + len(span) > MAX_TASKS_PER_JOB:
                raise InvalidJobRequest(f"more than {MAX_TASKS_PER_JOB} seeds")
            seeds += span
    except ValueError as e:
        raise InvalidJobRequest(f"seeds must look like 1,2,5 or 1-10, not {text!r}") from e
    return tuple(dict.fromkeys(seeds))


def task_specs(request: JobRequest) -> list[TaskSpec]:
    specs = list(dict.fromkeys(spec for selector in request.selectors for spec in parse_task_selector(selector, request.seeds)))
    if not specs:
        raise InvalidJobRequest("the job selects no tasks")
    if len(specs) > MAX_TASKS_PER_JOB:
        raise InvalidJobRequest(f"the job selects {len(specs)} tasks; the limit is {MAX_TASKS_PER_JOB}")
    return specs


def submit_job(request: JobRequest) -> tuple[str, list[str]]:
    if not 1 <= request.attempts_per_task <= MAX_ATTEMPTS_PER_TASK:
        raise InvalidJobRequest(f"attempts per task must be between 1 and {MAX_ATTEMPTS_PER_TASK}")
    if not 1 <= request.max_turns <= MAX_TURNS_LIMIT:
        raise InvalidJobRequest(f"max turns must be between 1 and {MAX_TURNS_LIMIT}")
    if not request.model.strip():
        raise InvalidJobRequest("model must not be empty")
    specs = task_specs(request)
    if len(specs) * request.attempts_per_task > MAX_ROLLOUTS_PER_JOB:
        raise InvalidJobRequest(f"the job has {len(specs) * request.attempts_per_task} rollouts; the limit is {MAX_ROLLOUTS_PER_JOB}")
    tasks = [store.NewTask(spec, build_task(spec).instruction) for spec in specs]
    return store.create_job(request.name.strip() or "job", request.backend, request.model.strip(), request.attempts_per_task,
                            request.max_turns, tasks)
