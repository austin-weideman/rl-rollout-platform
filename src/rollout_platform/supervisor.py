"""The trusted side of a rollout. Holds the lease, runs executions until one is graded, and records every outcome.

The supervisor is the only code that holds both the answer key and the agent's result, and the model API key
never enters a sandbox.
"""

import asyncio
import time
import traceback

from helpdesk_tasks.task import TaskInstance, build_task

from . import store
from .agents import LLMAgent
from .artifacts import ArtifactStore
from .backends import grader_for, sandbox_for
from .limits import HEARTBEAT_INTERVAL_S, LEASE_TTL_S, agent_time_limit_s, execution_timeout_s
from .logs import log
from .outcome import FailureStage, Graded, InfraFailure
from .rollout import ExecutionResult, run_rollout_once
from .store import Claim


async def supervise(claim: Claim, owner: str, artifacts: ArtifactStore) -> None:
    """Runs a claimed rollout until it is graded, errors out, or this supervisor loses the lease."""
    while claim is not None:
        fields = {"job_id": claim.job_id, "rollout_id": claim.rollout_id, "execution": claim.execution, "owner": owner}
        log("execution_started", **fields, task_id=claim.task_spec.task_id, backend=claim.backend.value)
        try:
            result = await _execute(claim, owner, artifacts)
        except asyncio.CancelledError:
            await asyncio.shield(asyncio.to_thread(store.release, claim, owner))
            log("execution_released", **fields)
            raise
        match result:
            case None:
                await asyncio.to_thread(store.record_lost, claim)
                log("execution_lost_lease", **fields)
                return
            case ExecutionResult(outcome=Graded() as graded):
                kept = await asyncio.to_thread(store.record_graded, claim, owner, graded, result.agent, result.grade)
                log("execution_graded", **fields, reward=graded.reward, score=graded.score, agent_stop=graded.agent_stop.value,
                    recorded=kept)
                return
            case ExecutionResult(outcome=InfraFailure() as failure):
                retry = await asyncio.to_thread(store.record_infra_failure, claim, owner, failure)
                log("execution_infra_failure", **fields, stage=failure.stage.value, reason=failure.reason[-2000:], retry=retry)
                if not retry:
                    return
        claim = await asyncio.to_thread(store.claim, owner, rollout_id=claim.rollout_id)


async def _run(claim: Claim, artifacts: ArtifactStore) -> ExecutionResult:
    task: TaskInstance = await asyncio.to_thread(build_task, claim.task_spec)
    agent = LLMAgent(claim.model, claim.max_turns, agent_time_limit_s(claim.max_turns))
    execution_dir = artifacts.execution_dir(claim.job_id, claim.rollout_id, claim.execution)
    return await run_rollout_once(task, agent, sandbox_for(claim.backend, claim.max_turns), grader_for(claim.backend),
                                  execution_dir, artifacts.mark_changed)


async def _execute(claim: Claim, owner: str, artifacts: ArtifactStore) -> ExecutionResult | None:
    """One execution under a time limit. None means the lease was lost, so the execution was stopped."""
    work = asyncio.create_task(_run(claim, artifacts))
    lease = asyncio.create_task(_hold_lease(claim, owner))
    try:
        done, _ = await asyncio.wait({work, lease}, timeout=execution_timeout_s(claim.max_turns),
                                     return_when=asyncio.FIRST_COMPLETED)
        if work in done:
            return work.result()
        if lease in done:
            return None
        return ExecutionResult(InfraFailure(FailureStage.TIMEOUT, f"execution exceeded {execution_timeout_s(claim.max_turns)}s"),
                               None, None)
    except Exception as e:
        log("execution_internal_error", rollout_id=claim.rollout_id, execution=claim.execution, traceback=traceback.format_exc())
        return ExecutionResult(InfraFailure(FailureStage.INTERNAL, f"{type(e).__name__}: {e}"), None, None)
    finally:
        for running in (work, lease):
            running.cancel()
        await wait_through_cancellation({work, lease})
        await artifacts.flush()


async def wait_through_cancellation(tasks: set[asyncio.Task]) -> None:
    """Waits until the tasks finish, even if this coroutine is cancelled meanwhile, so sandboxes are always destroyed."""
    cancelled = False
    while not all(task.done() for task in tasks):
        try:
            await asyncio.wait(tasks)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def _hold_lease(claim: Claim, owner: str) -> None:
    """Renews the lease until it is lost. Returns only when the lease is gone."""
    last_renewed = time.monotonic()
    while True:
        await asyncio.sleep(HEARTBEAT_INTERVAL_S)
        try:
            if not await asyncio.to_thread(store.renew_lease, claim, owner):
                return
            last_renewed = time.monotonic()
        except Exception as e:
            log("lease_renewal_failed", rollout_id=claim.rollout_id, error=f"{type(e).__name__}: {e}")
            if time.monotonic() - last_renewed > LEASE_TTL_S:
                return
