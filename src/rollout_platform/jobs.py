"""Turns a job request into tasks and rollouts. Shared by the command line and the web service."""

from collections.abc import Callable
from dataclasses import dataclass

from psycopg import Connection

from . import registry, store
from .agents import SCRIPTED_POLICY_PREFIX
from .backends import Backend
from .environments import Environment, TaskSpec
from .limits import MAX_ATTEMPTS_PER_TASK, MAX_ROLLOUTS_PER_JOB, MAX_TASKS_PER_JOB, MAX_TURNS_LIMIT


class InvalidJobRequest(Exception):
    pass


@dataclass(frozen=True)
class JobRequest:
    name: str
    environment: str
    backend: Backend
    model: str
    selectors: tuple[str, ...]
    seeds: tuple[int, ...]
    attempts_per_task: int
    max_turns: int


def parse_task_selector(environment: Environment, selector: str, seeds: tuple[int, ...]) -> list[TaskSpec]:
    """Accepts "all", "family", or "family:level"."""
    family_name, _, level = selector.strip().partition(":")
    families = environment.families
    if family_name != "all" and family_name not in families:
        raise InvalidJobRequest(f"{environment.name} has no task family {family_name!r}; choose from {sorted(families)}")
    specs = []
    for family in (families if family_name == "all" else [family_name]):
        if level and level not in families[family]:
            raise InvalidJobRequest(f"{family} has no level {level!r}; choose from {list(families[family])}")
        specs += [TaskSpec(environment.name, family, level_name, seed)
                  for level_name in ([level] if level else families[family]) for seed in seeds]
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
    if request.environment not in registry.environments():
        raise InvalidJobRequest(f"unknown environment {request.environment!r}; choose from {sorted(registry.environments())}")
    environment = registry.environment(request.environment)
    specs = list(dict.fromkeys(spec for selector in request.selectors
                               for spec in parse_task_selector(environment, selector, request.seeds)))
    if not specs:
        raise InvalidJobRequest("the job selects no tasks")
    if len(specs) > MAX_TASKS_PER_JOB:
        raise InvalidJobRequest(f"the job selects {len(specs)} tasks; the limit is {MAX_TASKS_PER_JOB}")
    return specs


def submit_job(request: JobRequest) -> tuple[str, list[str]]:
    return submit_tasks(request.name, request.backend, request.model, request.attempts_per_task, request.max_turns, task_specs(request))


def submit_tasks(name: str, backend: Backend, model: str, attempts_per_task: int, max_turns: int, specs: list[TaskSpec],
                 in_same_transaction: Callable[[Connection, str], None] = lambda connection, job_id: None) -> tuple[str, list[str]]:
    """Validates and creates a job for exactly these tasks. Every task must belong to one environment."""
    if not 1 <= attempts_per_task <= MAX_ATTEMPTS_PER_TASK:
        raise InvalidJobRequest(f"attempts per task must be between 1 and {MAX_ATTEMPTS_PER_TASK}")
    if not 1 <= max_turns <= MAX_TURNS_LIMIT:
        raise InvalidJobRequest(f"max turns must be between 1 and {MAX_TURNS_LIMIT}")
    if not model.strip():
        raise InvalidJobRequest("model must not be empty")
    if not specs or len(specs) > MAX_TASKS_PER_JOB:
        raise InvalidJobRequest(f"a job needs between 1 and {MAX_TASKS_PER_JOB} tasks, not {len(specs)}")
    environments = {spec.environment for spec in specs}
    if len(environments) != 1:
        raise InvalidJobRequest(f"a job's tasks must share one environment, not {sorted(environments)}")
    policy = model.strip().removeprefix(SCRIPTED_POLICY_PREFIX)
    policies = registry.environment(specs[0].environment).scripted_policies
    if model.strip().startswith(SCRIPTED_POLICY_PREFIX) and policy not in policies:
        raise InvalidJobRequest(f"{specs[0].environment} has no scripted policy {policy!r}; choose from {sorted(policies)}")
    if len(specs) * attempts_per_task > MAX_ROLLOUTS_PER_JOB:
        raise InvalidJobRequest(f"the job has {len(specs) * attempts_per_task} rollouts; the limit is {MAX_ROLLOUTS_PER_JOB}")
    tasks = [store.NewTask(spec, registry.build_task(spec).instruction) for spec in specs]
    return store.create_job(name.strip() or "job", backend, model.strip(), attempts_per_task, max_turns, tasks, in_same_transaction)
