"""Starts cloud supervisors. Each rollout gets one background Modal call, so Modal is the durable queue.

The sweeper re-dispatches rollouts whose supervisor never started or died for good. The lease makes a duplicate
supervisor harmless: it fails to claim the rollout and exits.
"""

import asyncio

import modal

from .. import store
from ..backends import Backend
from ..logs import log
from .names import APP_NAME, SUPERVISOR_FUNCTION, TRAINER_FUNCTION

SPAWN_CONCURRENCY = 50


async def dispatch(rollout_ids: list[str]) -> None:
    supervisor = modal.Function.from_name(APP_NAME, SUPERVISOR_FUNCTION)
    limit = asyncio.Semaphore(SPAWN_CONCURRENCY)

    async def spawn(rollout_id: str) -> tuple[str, str]:
        async with limit:
            call = await supervisor.spawn.aio(rollout_id)
            return rollout_id, call.object_id

    dispatched = await asyncio.gather(*(spawn(r) for r in rollout_ids))
    await asyncio.to_thread(store.record_dispatch, dispatched)
    log("rollouts_dispatched", count=len(dispatched))


async def _call_is_live(call_id: str) -> bool:
    try:
        await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
    except TimeoutError:
        return True
    except Exception:
        return False
    return False


async def sweep() -> None:
    candidates = await asyncio.to_thread(store.rollouts_needing_dispatch, Backend.MODAL)
    stranded = [row["id"] for row in candidates
                if row["supervisor_call_id"] is None or not await _call_is_live(row["supervisor_call_id"])]
    if stranded:
        await dispatch(stranded)
    log("sweep_finished", candidates=len(candidates), redispatched=len(stranded))
    from ..trainer import runs_needing_trainer

    for run_id in await asyncio.to_thread(runs_needing_trainer, Backend.MODAL):
        await start_trainer(run_id)
        log("trainer_restarted", run_id=run_id)


async def start_trainer(run_id: str) -> str:
    """Starts a cloud trainer for the run. A duplicate is harmless: the run's lease admits one trainer."""
    call = await modal.Function.from_name(APP_NAME, TRAINER_FUNCTION).spawn.aio(run_id)
    return call.object_id
