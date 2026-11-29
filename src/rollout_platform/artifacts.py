"""Where rollout executions write their trajectory, final database, and grade, and where readers find them."""

import asyncio
import time
from pathlib import Path
from typing import Protocol

import modal

from .backends import Backend
from .cloud.names import ARTIFACTS_MOUNT, ARTIFACTS_VOLUME

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_ROOT = REPO_ROOT / "runs" / "jobs"
COMMIT_INTERVAL_S = 5
RELOAD_INTERVAL_S = 2


def _relative_dir(job_id: str, rollout_id: str, execution: int) -> str:
    return f"{job_id}/{rollout_id}/execution-{execution}"


class ArtifactStore(Protocol):
    def execution_dir(self, job_id: str, rollout_id: str, execution: int) -> Path: ...
    def mark_changed(self) -> None: ...
    async def flush(self) -> None: ...


class LocalArtifactStore:
    def execution_dir(self, job_id: str, rollout_id: str, execution: int) -> Path:
        return LOCAL_ROOT / _relative_dir(job_id, rollout_id, execution)

    def mark_changed(self) -> None:
        pass

    async def flush(self) -> None:
        pass


class VolumeArtifactStore:
    """A Modal Volume mounted in this container. Commits at most every few seconds, and once more when an execution ends."""

    def __init__(self):
        self.volume = modal.Volume.from_name(ARTIFACTS_VOLUME)
        self.dirty = False
        self.committer: asyncio.Task | None = None

    def execution_dir(self, job_id: str, rollout_id: str, execution: int) -> Path:
        return Path(ARTIFACTS_MOUNT) / _relative_dir(job_id, rollout_id, execution)

    def mark_changed(self) -> None:
        self.dirty = True
        if self.committer is None or self.committer.done():
            self.committer = asyncio.get_running_loop().create_task(self._commit_periodically())

    async def _commit_periodically(self) -> None:
        while self.dirty:
            await asyncio.sleep(COMMIT_INTERVAL_S)
            await self.flush()

    async def flush(self) -> None:
        if self.dirty:
            self.dirty = False
            await self.volume.commit.aio()


_last_volume_reload = 0.0


def read_artifact(backend: Backend, job_id: str, rollout_id: str, execution: int, name: str) -> str | None:
    """Reads a file an execution wrote, from wherever its job's backend keeps artifacts. None if it is not there."""
    relative = f"{_relative_dir(job_id, rollout_id, execution)}/{name}"
    match backend:
        case Backend.LOCAL | Backend.DOCKER:
            path = LOCAL_ROOT / relative
            return path.read_text() if path.exists() else None
        case Backend.MODAL:
            volume = modal.Volume.from_name(ARTIFACTS_VOLUME)
            if Path(ARTIFACTS_MOUNT).is_dir():
                global _last_volume_reload
                if time.monotonic() - _last_volume_reload > RELOAD_INTERVAL_S:
                    volume.reload()
                    _last_volume_reload = time.monotonic()
                path = Path(ARTIFACTS_MOUNT) / relative
                return path.read_text() if path.exists() else None
            try:
                return b"".join(volume.read_file(relative)).decode()
            except FileNotFoundError:
                return None
