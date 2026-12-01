"""Tests every environment's grader like code: scripted submissions must get known grades, for the reasons we expect."""

import asyncio
from pathlib import Path

from .agents import ScriptedAgent
from .environments import Environment, TaskSpec
from .graders import GraderBackend
from .outcome import Graded
from .rollout import FINAL_STATE_FILE, run_rollout_once
from .sandboxes import SandboxBackend


async def validate_task(environment: Environment, task_spec: TaskSpec, sandbox: SandboxBackend, grader: GraderBackend,
                        out_dir: Path) -> list[str]:
    task = await asyncio.to_thread(environment.build_task, task_spec)
    failures, cells = [], []
    for case in environment.scripted_cases(task):
        execution_dir = out_dir / task_spec.task_id / case.name
        result = await run_rollout_once(environment, task, ScriptedAgent(case.name, case.script), sandbox, grader, execution_dir)
        if not isinstance(result.outcome, Graded):
            failures.append(f"{task_spec.task_id} {case.name}: infrastructure failure {result.outcome}")
            cells.append("ERR")
            continue
        alternate = None
        if case.alternate_grader_flags is not None:
            alternate = await grader.grade(environment, task.answer_key, execution_dir / FINAL_STATE_FILE, case.alternate_grader_flags)
        reasons = case.problems(result.grade, alternate)
        cell = f"{result.outcome.reward:.2f}" + (f"/{alternate['reward']:.2f}" if alternate else "")
        cells.append(cell + ("!" if reasons else ""))
        failures += [f"{task_spec.task_id} {case.name}: {reason}" for reason in reasons]
    print(f"{task_spec.task_id:<44} " + " ".join(f"{c:>14}" for c in cells), flush=True)
    return failures


async def validate_environment(environment: Environment, seeds: list[int], sandbox: SandboxBackend, grader: GraderBackend,
                               out_dir: Path, concurrency: int) -> list[str]:
    task_specs = [TaskSpec(environment.name, family, level, seed)
                  for family, levels in environment.families.items() for level in levels for seed in seeds]
    cases = environment.scripted_cases(await asyncio.to_thread(environment.build_task, task_specs[0]))
    print(f"\n{environment.name + ' task':<44} " + " ".join(f"{c.name:>14}" for c in cases))
    print(f"{'':<44} " + " ".join(f"{'want ' + c.expected:>14}" for c in cases))
    limit = asyncio.Semaphore(concurrency)

    async def one(task_spec: TaskSpec) -> list[str]:
        async with limit:
            return await validate_task(environment, task_spec, sandbox, grader, out_dir / environment.name)

    results = await asyncio.gather(*(one(s) for s in task_specs))
    return [f for r in results for f in r]
