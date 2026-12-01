"""The web service: submits jobs, serves the job and rollout pages, and exposes the same data as JSON."""

import asyncio
import base64
import os
import secrets
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import registry, reports, store
from ..agents import DEFAULT_MODEL, PRICES
from ..artifacts import REPO_ROOT, LocalArtifactStore
from ..backends import Backend
from ..jobs import InvalidJobRequest, JobRequest, parse_seeds, submit_job
from ..limits import DEFAULT_MAX_TURNS, MAX_ATTEMPTS_PER_TASK, MAX_TURNS_LIMIT
from ..workers import WorkerPool

STATIC_DIR = Path(__file__).parent / "static"


class Deployment(Enum):
    LOCAL = "local"
    MODAL = "modal"


load_dotenv(REPO_ROOT / ".env")
DEPLOYMENT = Deployment(os.environ.get("ROLLOUT_PLATFORM_DEPLOYMENT", Deployment.LOCAL.value))
BACKENDS = {Deployment.LOCAL: (Backend.DOCKER, Backend.LOCAL), Deployment.MODAL: (Backend.MODAL,)}[DEPLOYMENT]
LOCAL_WORKER_SLOTS = int(os.environ.get("LOCAL_WORKER_SLOTS", "4"))

@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(store.migrate)
    pool = None
    match DEPLOYMENT:
        case Deployment.LOCAL:
            pool = WorkerPool(BACKENDS, LOCAL_WORKER_SLOTS, LocalArtifactStore())
            running = asyncio.create_task(pool.run())
        case Deployment.MODAL:
            pass
    yield
    if pool is not None:
        await pool.stop()
        await asyncio.gather(running, return_exceptions=True)


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def require_password(request: Request, call_next):
    if DEPLOYMENT is Deployment.MODAL:
        password = os.environ.get("WEB_PASSWORD", "")
        scheme, _, credentials = request.headers.get("Authorization", "").partition(" ")
        try:
            given = base64.b64decode(credentials).decode().partition(":")[2]
        except ValueError:
            given = ""
        if scheme != "Basic" or not password or not secrets.compare_digest(given, password):
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="rl-rollout-platform"'})
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _found(value):
    if value is None:
        raise HTTPException(404)
    return value


@app.get("/api/catalog")
def catalog():
    return {
        "families": [{"name": family, "levels": list(levels)} for family, levels in registry.environment(registry.DEFAULT_ENVIRONMENT).families.items()],
        "environments": {e.name: [{"name": family, "levels": list(levels)} for family, levels in e.families.items()]
                         for e in registry.environments().values()},
        "backends": [b.value for b in BACKENDS],
        "models": list(PRICES),
        "defaults": {"model": DEFAULT_MODEL, "max_turns": DEFAULT_MAX_TURNS, "attempts_per_task": 4, "seeds": "1"},
        "limits": {"max_turns": MAX_TURNS_LIMIT, "attempts_per_task": MAX_ATTEMPTS_PER_TASK},
    }


class JobForm(BaseModel):
    name: str = ""
    environment: str = registry.DEFAULT_ENVIRONMENT
    backend: str
    model: str
    tasks: list[str]
    seeds: str
    attempts_per_task: int
    max_turns: int


@app.post("/api/jobs")
async def create_job(form: JobForm):
    if form.backend not in {b.value for b in BACKENDS}:
        raise HTTPException(422, f"backend must be one of {[b.value for b in BACKENDS]}")
    try:
        request = JobRequest(form.name, form.environment, Backend(form.backend), form.model, tuple(form.tasks), parse_seeds(form.seeds),
                             form.attempts_per_task, form.max_turns)
        job_id, rollout_ids = await run_in_threadpool(submit_job, request)
    except InvalidJobRequest as e:
        raise HTTPException(422, str(e)) from e
    if request.backend is Backend.MODAL:
        from ..cloud.dispatch import dispatch

        await dispatch(rollout_ids)
    return {"id": job_id, "rollouts": len(rollout_ids)}


@app.get("/api/jobs")
def list_jobs(limit: int = 50, before: str | None = None):
    return reports.list_jobs(limit, before)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _found(reports.job_detail(job_id))


@app.get("/api/jobs/{job_id}/rollouts")
def get_job_rollouts(job_id: str, task_id: str | None = None, result: reports.RolloutFilter = reports.RolloutFilter.ALL,
                     limit: int = 100, offset: int = 0):
    return reports.list_rollouts(job_id, task_id, result, limit, offset)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    _found(reports.job_detail(job_id))
    return {"cancelled": store.cancel_job(job_id)}


@app.get("/api/jobs/{job_id}/export")
def export_job(job_id: str):
    _found(store.rows("SELECT 1 FROM jobs WHERE id = %s", job_id) or None)
    return StreamingResponse(reports.export_job(job_id), media_type="application/x-ndjson",
                             headers={"Content-Disposition": f'attachment; filename="job-{job_id}.jsonl"'})


@app.get("/api/rollouts/{rollout_id}")
def get_rollout(rollout_id: str):
    return _found(reports.rollout_detail(rollout_id))


@app.get("/api/rollouts/{rollout_id}/executions/{execution}/trajectory")
def get_trajectory(rollout_id: str, execution: int):
    rollout = _found(reports.rollout_detail(rollout_id))["rollout"]
    return {"events": reports.trajectory(Backend(rollout["backend"]), rollout["job_id"], rollout_id, execution)}


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
