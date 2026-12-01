"""One rollout execution: fresh sandbox, agent loop, export, destroy, then grade in a separate verifier."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .agents import Agent, AgentResult, ModelUnavailable, Trajectory
from .environments import Environment, Task
from .graders import GraderBackend, GraderFault
from .outcome import FailureStage, Graded, InfraFailure, Outcome
from .sandboxes import SandboxBackend, SandboxFault

TRAJECTORY_FILE = "trajectory.jsonl"
FINAL_STATE_FILE = "final_state"
GRADE_FILE = "grade.json"


@dataclass(frozen=True)
class ExecutionResult:
    outcome: Outcome
    agent: AgentResult | None
    grade: dict | None


async def run_rollout_once(environment: Environment, task: Task, agent: Agent, sandbox: SandboxBackend, grader: GraderBackend,
                           execution_dir: Path, on_write: Callable[[], None] = lambda: None) -> ExecutionResult:
    execution_dir.mkdir(parents=True, exist_ok=True)
    trajectory = Trajectory(execution_dir / TRAJECTORY_FILE, on_write)
    final_state = execution_dir / FINAL_STATE_FILE
    try:
        session = await sandbox.start(environment, task.starting_state)
    except SandboxFault as e:
        return ExecutionResult(InfraFailure(FailureStage.SANDBOX, str(e)), None, None)
    try:
        agent_result = await agent.run(task, session, trajectory)
        final_state.write_bytes(await session.export())
    except SandboxFault as e:
        return ExecutionResult(InfraFailure(FailureStage.SANDBOX, str(e)), None, None)
    except ModelUnavailable as e:
        return ExecutionResult(InfraFailure(FailureStage.MODEL_API, str(e)), None, None)
    finally:
        await session.destroy()
    trajectory.log("agent_stop", stop=agent_result.stop.value, turns=agent_result.turns,
                   tool_calls=agent_result.tool_calls, final_message=agent_result.final_message)
    try:
        grade = await grader.grade(environment, task.answer_key, final_state)
    except GraderFault as e:
        return ExecutionResult(InfraFailure(FailureStage.GRADING, str(e)), agent_result, None)
    (execution_dir / GRADE_FILE).write_text(json.dumps(grade, indent=2))
    on_write()
    return ExecutionResult(Graded(grade["reward"], grade["score"], agent_result.stop), agent_result, grade)
