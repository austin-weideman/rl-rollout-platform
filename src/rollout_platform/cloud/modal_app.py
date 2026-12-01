"""The cloud deployment: the web service, the rollout supervisor, and the sweeper.

Deploy with `uv run rl-rollout-platform deploy`.
"""

import asyncio
from functools import cache
from pathlib import Path

import modal

from ..limits import (
    CLOUD_ROLLOUTS_PER_CONTAINER,
    MAX_CONCURRENT_CLOUD_ROLLOUTS,
    SUPERVISOR_TIMEOUT_S,
    TRAINER_RETRY_DELAY_S,
    TRAINER_TIMEOUT_S,
)
from .names import APP_NAME, ARTIFACTS_MOUNT, ARTIFACTS_VOLUME, SECRET_NAME, SUPERVISOR_FUNCTION, TRAINER_FUNCTION

REPO_ROOT = Path(__file__).resolve().parents[3]
EXTRAS = ["train", "baselines"]
PACKAGES = ["helpdesk_world", "helpdesk_grader", "helpdesk_tasks", "lab_world", "lab_grader", "lab_tasks", "rollout_platform"]

control_image = modal.Image.debian_slim(python_version="3.13").uv_sync(str(REPO_ROOT), extras=EXTRAS).env({"ROLLOUT_PLATFORM_DEPLOYMENT": "modal"})
for package in PACKAGES:
    control_image = control_image.add_local_dir(REPO_ROOT / "src" / package, f"/root/{package}", ignore=["**/__pycache__"])

secret = modal.Secret.from_name(SECRET_NAME)
artifacts_volume = modal.Volume.from_name(ARTIFACTS_VOLUME, create_if_missing=True)
app = modal.App(APP_NAME)


@cache
def _artifacts():
    from rollout_platform.artifacts import VolumeArtifactStore

    return VolumeArtifactStore()


@app.function(
    name=SUPERVISOR_FUNCTION,
    image=control_image,
    secrets=[secret],
    volumes={ARTIFACTS_MOUNT: artifacts_volume},
    timeout=SUPERVISOR_TIMEOUT_S,
    retries=modal.Retries(max_retries=2, initial_delay=5.0),
    max_containers=MAX_CONCURRENT_CLOUD_ROLLOUTS // CLOUD_ROLLOUTS_PER_CONTAINER,
)
@modal.concurrent(max_inputs=CLOUD_ROLLOUTS_PER_CONTAINER)
async def supervise_rollout(rollout_id: str) -> None:
    """Claims the rollout and supervises it. Retries of the same call share an owner, so a retry resumes the lease."""
    from rollout_platform import store
    from rollout_platform.supervisor import supervise

    owner = f"modal:{modal.current_function_call_id()}"
    claim = await asyncio.to_thread(store.claim, owner, rollout_id=rollout_id)
    if claim is not None:
        await supervise(claim, owner, _artifacts())


@app.function(
    name=TRAINER_FUNCTION,
    image=control_image,
    secrets=[secret],
    volumes={ARTIFACTS_MOUNT: artifacts_volume},
    timeout=TRAINER_TIMEOUT_S,
    retries=modal.Retries(max_retries=3, initial_delay=float(TRAINER_RETRY_DELAY_S), backoff_coefficient=1.0),
)
async def train_run(run_id: str) -> None:
    """Trains the run from its last finished iteration. Returns at once if another trainer already holds the run."""
    from rollout_platform import store, trainer
    from rollout_platform.limits import MAX_CONCURRENT_CLOUD_ROLLOUTS

    await asyncio.to_thread(store.migrate)
    try:
        await trainer.train(run_id, MAX_CONCURRENT_CLOUD_ROLLOUTS)
    except trainer.RunIsBusy:
        return


@app.function(image=control_image, secrets=[secret], schedule=modal.Period(minutes=2), timeout=600)
async def sweep_rollouts() -> None:
    from rollout_platform.cloud.dispatch import sweep

    await sweep()


@app.function(image=control_image, secrets=[secret], volumes={ARTIFACTS_MOUNT: artifacts_volume}, scaledown_window=600)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    from rollout_platform.web.app import app as web_app

    return web_app
