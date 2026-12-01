"""Every environment the platform can run. The one place that imports environment packages."""

from functools import cache

from .environments import Environment, Task, TaskSpec

DEFAULT_ENVIRONMENT = "helpdesk"


@cache
def environments() -> dict[str, Environment]:
    from helpdesk_tasks.environment import HelpdeskEnvironment
    from lab_tasks.environment import LabEnvironment

    found = {e.name: e for e in (HelpdeskEnvironment(), LabEnvironment())}
    owners: dict[str, str] = {}
    for environment in found.values():
        for family in environment.families:
            if family in owners:
                raise RuntimeError(f"task family {family!r} is defined by both {owners[family]} and {environment.name}")
            owners[family] = environment.name
    return found


def environment(name: str) -> Environment:
    return environments()[name]


def environment_of_family(family: str) -> Environment | None:
    return next((e for e in environments().values() if family in e.families), None)


def parse_task_id(task_id: str) -> TaskSpec:
    family, level, seed = task_id.rsplit("-", 2)
    owner = environment_of_family(family)
    if owner is None:
        raise ValueError(f"unknown task family {family!r}")
    return TaskSpec(owner.name, family, level, int(seed.lstrip("s")))


def build_task(spec: TaskSpec) -> Task:
    return environment(spec.environment).build_task(spec)
