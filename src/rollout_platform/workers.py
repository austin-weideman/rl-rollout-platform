"""Local supervisors. Each worker slot claims the next claimable rollout from PostgreSQL and supervises it."""

import asyncio
import os
import socket
import uuid

from . import store
from .artifacts import ArtifactStore
from .backends import Backend
from .logs import log
from .supervisor import supervise, wait_through_cancellation

IDLE_POLL_S = 2


class WorkerPool:
    def __init__(self, backends: tuple[Backend, ...], slots: int, artifacts: ArtifactStore, job_id: str | None = None):
        self.backends = backends
        self.slots = slots
        self.artifacts = artifacts
        self.job_id = job_id
        self.tasks: list[asyncio.Task] = []

    async def run(self, until_job_finished: bool = False) -> None:
        """Runs until stopped, or until the pool's job has no queued or running rollouts left."""
        self.tasks = [asyncio.create_task(self._slot(n, until_job_finished)) for n in range(self.slots)]
        try:
            await asyncio.gather(*self.tasks)
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Cancels every slot once and waits until each has handed back its rollout and destroyed its sandbox."""
        for task in self.tasks:
            if not task.done() and not task.cancelling():
                task.cancel()
        if self.tasks:
            await wait_through_cancellation(set(self.tasks))

    async def _slot(self, n: int, until_job_finished: bool) -> None:
        owner = f"{socket.gethostname()}:{os.getpid()}:{n}:{uuid.uuid4().hex[:6]}"
        while True:
            try:
                claim = await asyncio.to_thread(store.claim, owner, job_id=self.job_id, backends=self.backends)
            except Exception as e:
                log("claim_failed", owner=owner, error=f"{type(e).__name__}: {e}")
                claim = None
            if claim is not None:
                await supervise(claim, owner, self.artifacts)
                continue
            if until_job_finished and await asyncio.to_thread(store.job_is_finished, self.job_id):
                return
            await asyncio.sleep(IDLE_POLL_S)
