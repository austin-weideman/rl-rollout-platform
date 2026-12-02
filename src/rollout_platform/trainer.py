"""Trains an open-weight model on an environment with policy gradients, through Tinker.

Each iteration submits one job: a batch of tasks, each attempted by a group of rollouts sampled from the current weights.
The rollouts run through the platform like any others. When the job finishes, the trainer takes one optimizer step on
Low-Rank Adaptation (LoRA) weights and saves a checkpoint, and the next iteration samples from that checkpoint.

Runs, iterations, and evaluations are rows in PostgreSQL. A trainer that stops for any reason continues from the last
finished iteration when started again with the same run id. Needs `uv sync --extra train` and a Tinker login.
"""

import asyncio
import json
import os
import random
import socket
import time
import uuid
from dataclasses import asdict, dataclass
from statistics import fmean

from psycopg.types.json import Jsonb

from . import registry, store
from .artifacts import LocalArtifactStore, read_artifact
from .backends import Backend
from .jobs import submit_tasks
from .limits import (
    CHECKPOINT_TTL_S,
    HEARTBEAT_INTERVAL_S,
    JOB_POLL_INTERVAL_S,
    LEASE_TTL_S,
    TRAINING_REQUEST_TIMEOUT_S,
    TRAINING_TOKENS_PER_REQUEST,
)
from .logs import log
from .tinker_agent import TINKER_PREFIX, TOKENS_FILE
from .training_data import TrainingExample, example, group_advantages, sequences
from .workers import WorkerPool

LOSS = "importance_sampling"
REFERENCE_POLICY = "random"
BASE_MODEL_EVALUATION = 0


@dataclass(frozen=True)
class TrainingConfig:
    iterations: int
    tasks_per_iteration: int
    group_size: int
    learning_rate: float
    lora_rank: int
    max_turns: int
    evaluate_every: int
    evaluation_attempts: int
    backend: str


def model_name(sampler: str, checkpoint: str | None) -> str:
    return f"{TINKER_PREFIX}{sampler}" + (f"@{checkpoint}" if checkpoint else "")


def create_run(name: str, environment: str, sampler: str, config: TrainingConfig) -> str:
    registry.environment(environment).held_out_task_specs()
    run_id = uuid.uuid4().hex[:10]
    with store.connect() as c:
        c.execute("INSERT INTO training_runs (id, name, environment, sampler, config, status) VALUES (%s, %s, %s, %s, %s, 'running')",
                  (run_id, name, environment, sampler, Jsonb(asdict(config))))
    return run_id


def extend_run(run_id: str, iterations: int) -> None:
    """Raises a run's number of iterations, so training continues from its last checkpoint. A finished run becomes unfinished."""
    current = _run(run_id)["config"]["iterations"]
    if iterations <= current:
        raise ValueError(f"training run {run_id} already has {current} iterations; extend it to more than that")
    with store.connect() as c:
        c.execute("""UPDATE training_runs SET config = jsonb_set(config, '{iterations}', to_jsonb(%s::int)), status = 'running', finished_at = NULL
                     WHERE id = %s""", (iterations, run_id))


def _run(run_id: str) -> dict:
    found = store.rows("SELECT * FROM training_runs WHERE id = %s", run_id)
    if not found:
        raise ValueError(f"no training run {run_id}")
    return found[0]


def _iterations(run_id: str) -> list[dict]:
    return store.rows("SELECT * FROM training_iterations WHERE run_id = %s ORDER BY number", run_id)


async def _run_job(job_id: str, backend: Backend, slots: int) -> None:
    """Runs a job's rollouts to the end: in this process for local backends, on cloud supervisors for Modal."""
    match backend:
        case Backend.LOCAL | Backend.DOCKER:
            await WorkerPool((backend,), slots, LocalArtifactStore(), job_id).run(until_job_finished=True)
        case Backend.MODAL:
            from .cloud.dispatch import dispatch

            undispatched = await asyncio.to_thread(store.undispatched_rollouts, job_id)
            if undispatched:
                await dispatch(undispatched)
            while not await asyncio.to_thread(store.job_is_finished, job_id):
                await asyncio.sleep(JOB_POLL_INTERVAL_S)


def _graded_rollouts(job_id: str) -> list[dict]:
    return store.rows("""SELECT r.id, r.task_id, r.reward, e.number AS execution FROM rollouts r
                         JOIN rollout_executions e ON e.rollout_id = r.id AND e.outcome = 'graded'
                         WHERE r.job_id = %s AND r.status = 'graded' ORDER BY r.task_id, r.attempt""", job_id)


def _examples(job_id: str, backend: Backend) -> tuple[list[TrainingExample], dict]:
    """Training examples from a finished job, and what went into them. A rollout whose group has no signal is left out."""
    by_task: dict[str, list[dict]] = {}
    for rollout in _graded_rollouts(job_id):
        by_task.setdefault(rollout["task_id"], []).append(rollout)
    examples, with_signal, trained_rollouts = [], 0, 0
    for group in by_task.values():
        advantages = group_advantages([r["reward"] for r in group])
        if advantages is None:
            continue
        with_signal += 1
        for rollout, advantage in zip(group, advantages, strict=True):
            text = read_artifact(backend, job_id, rollout["id"], rollout["execution"], TOKENS_FILE)
            if text is None:
                raise RuntimeError(f"rollout {rollout['id']} is graded but has no {TOKENS_FILE}")
            turns = [json.loads(line) for line in text.splitlines()]
            examples += [example(sequence, advantage) for sequence in sequences(turns)]
            trained_rollouts += 1
    task_means = {task_id: fmean(r["reward"] for r in group) for task_id, group in by_task.items()}
    references = []
    for task_id in task_means:
        spec = registry.parse_task_id(task_id)
        environment = registry.environment(spec.environment)
        reference = environment.reference_rewards(environment.build_task(spec)).get(REFERENCE_POLICY)
        if reference is not None:
            references.append(task_means[task_id] - reference)
    summary = {
        "mean_reward": fmean(task_means.values()) if task_means else None,
        "mean_reward_above_random": fmean(references) if references else None,
        "graded_rollouts": sum(len(group) for group in by_task.values()),
        "groups": len(by_task),
        "groups_with_signal": with_signal,
        "trained_rollouts": trained_rollouts,
        "sequences": len(examples),
        "tokens": sum(len(e.input_tokens) for e in examples),
    }
    return examples, summary


def _batches(examples: list[TrainingExample]) -> list[list[TrainingExample]]:
    batches: list[list[TrainingExample]] = [[]]
    size = 0
    for item in examples:
        if batches[-1] and size + len(item.input_tokens) > TRAINING_TOKENS_PER_REQUEST:
            batches.append([])
            size = 0
        batches[-1].append(item)
        size += len(item.input_tokens)
    return [batch for batch in batches if batch]


async def _optimizer_step(client, examples: list[TrainingExample], learning_rate: float) -> float | None:
    """Accumulates gradients over every example, then takes one step. Returns the summed loss, or None with nothing to train on."""
    import tinker
    import torch

    if not examples:
        return None

    def datum(item: TrainingExample):
        return tinker.Datum(model_input=tinker.ModelInput.from_ints(item.input_tokens), loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(torch.tensor(item.target_tokens)),
            "logprobs": tinker.TensorData.from_torch(torch.tensor(item.logprobs)),
            "advantages": tinker.TensorData.from_torch(torch.tensor(item.advantages)),
        })

    async with asyncio.timeout(TRAINING_REQUEST_TIMEOUT_S):
        pending = [client.forward_backward([datum(item) for item in batch], LOSS) for batch in _batches(examples)]
        step = client.optim_step(tinker.AdamParams(learning_rate=learning_rate))
        outputs = [await request for request in pending]
        await step
    return sum(output.metrics.get("loss:sum", 0.0) for output in outputs)


async def _training_client(run: dict, config: TrainingConfig, last_state: str | None):
    import tinker

    service = tinker.ServiceClient()
    if last_state is not None:
        return await service.create_training_client_from_state_with_optimizer(last_state)
    return await service.create_lora_training_client(base_model=run["sampler"], rank=config.lora_rank)


async def _evaluate(run: dict, config: TrainingConfig, after_iteration: int, checkpoint: str | None, slots: int) -> None:
    """Runs the held-out tasks once per checkpoint. An evaluation that already has a job is only run to completion."""
    existing = store.rows("SELECT job_id FROM training_evaluations WHERE run_id = %s AND after_iteration = %s", run["id"], after_iteration)
    if existing:
        job_id = existing[0]["job_id"]
    else:
        def record(connection, new_job_id: str) -> None:
            connection.execute("INSERT INTO training_evaluations (run_id, after_iteration, job_id) VALUES (%s, %s, %s)",
                               (run["id"], after_iteration, new_job_id))

        specs = registry.environment(run["environment"]).held_out_task_specs()
        job_id, _ = submit_tasks(f"{run['name']}: held-out after iteration {after_iteration}", Backend(config.backend),
                                 model_name(run["sampler"], checkpoint), config.evaluation_attempts, config.max_turns, specs, record)
    await _run_job(job_id, Backend(config.backend), slots)
    summary = store.rows("SELECT avg(reward) AS reward, count(*) AS graded FROM rollouts WHERE job_id = %s AND status = 'graded'", job_id)[0]
    log("training_evaluation", run_id=run["id"], after_iteration=after_iteration, job_id=job_id, mean_reward=summary["reward"],
        graded=summary["graded"])


class RunIsBusy(Exception):
    pass


class LeaseLost(Exception):
    pass


def _take_lease(run_id: str, owner: str) -> bool:
    """One trainer per run, by the same lease rule rollouts use: free, expired, or already ours."""
    with store.connect() as c:
        return c.execute(
            """UPDATE training_runs SET lease_owner = %(owner)s, lease_expires_at = now() + make_interval(secs => %(ttl)s)
               WHERE id = %(id)s AND (lease_owner IS NULL OR lease_expires_at < now() OR lease_owner = %(owner)s) RETURNING id""",
            {"owner": owner, "ttl": LEASE_TTL_S, "id": run_id}).fetchone() is not None


def _release_lease(run_id: str, owner: str) -> None:
    with store.connect() as c:
        c.execute("UPDATE training_runs SET lease_owner = NULL, lease_expires_at = NULL WHERE id = %s AND lease_owner = %s", (run_id, owner))


async def _hold_lease(run_id: str, owner: str) -> None:
    """Renews the lease until it is lost. Returns only when the lease is gone."""
    while True:
        await asyncio.sleep(HEARTBEAT_INTERVAL_S)
        try:
            if not await asyncio.to_thread(_take_lease, run_id, owner):
                return
        except Exception as e:
            log("training_lease_renewal_failed", run_id=run_id, error=f"{type(e).__name__}: {e}")


async def train(run_id: str, slots: int) -> None:
    _run(run_id)
    owner = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
    if not await asyncio.to_thread(_take_lease, run_id, owner):
        raise RunIsBusy(f"another trainer is already running training run {run_id}")
    work = asyncio.create_task(_train(run_id, owner, slots))
    lease = asyncio.create_task(_hold_lease(run_id, owner))
    try:
        done, _ = await asyncio.wait({work, lease}, return_when=asyncio.FIRST_COMPLETED)
        if work not in done:
            raise LeaseLost(f"this trainer lost its lease on training run {run_id}")
        work.result()
    finally:
        for running in (work, lease):
            running.cancel()
        await asyncio.gather(work, lease, return_exceptions=True)
        await asyncio.shield(asyncio.to_thread(_release_lease, run_id, owner))


async def _train(run_id: str, owner: str, slots: int) -> None:
    run = _run(run_id)
    config = TrainingConfig(**run["config"])
    backend = Backend(config.backend)
    environment = registry.environment(run["environment"])
    finished = [row for row in _iterations(run_id) if row["finished_at"] is not None]
    checkpoint = finished[-1]["checkpoint"] if finished else None
    client = await _training_client(run, config, finished[-1]["state"] if finished else None)
    await _evaluate(run, config, BASE_MODEL_EVALUATION, None, slots)
    for number in range(len(finished) + 1, config.iterations + 1):
        started = time.monotonic()
        unfinished = store.rows("SELECT job_id FROM training_iterations WHERE run_id = %s AND number = %s", run_id, number)
        if unfinished:
            job_id = unfinished[0]["job_id"]
        else:
            def record(connection, new_job_id: str, number: int = number) -> None:
                connection.execute("INSERT INTO training_iterations (run_id, number, job_id) VALUES (%s, %s, %s)",
                                   (run_id, number, new_job_id))

            specs = environment.training_task_specs(random.Random(f"{run_id}:{number}"), config.tasks_per_iteration)
            job_id, _ = submit_tasks(f"{run['name']}: iteration {number}", backend, model_name(run["sampler"], checkpoint),
                                     config.group_size, config.max_turns, specs, record)
        await _run_job(job_id, backend, slots)
        sampled = time.monotonic()
        examples, metrics = await asyncio.to_thread(_examples, job_id, backend)
        metrics["loss"] = await _optimizer_step(client, examples, config.learning_rate)
        name = f"{run_id}-{number:04d}"
        checkpoint = (await client.save_weights_for_sampler(name, ttl_seconds=CHECKPOINT_TTL_S)).path
        state = (await client.save_state(name, ttl_seconds=CHECKPOINT_TTL_S)).path
        metrics |= {"sampling_seconds": round(sampled - started), "training_seconds": round(time.monotonic() - sampled)}
        with store.connect() as c:
            recorded = c.execute(
                """UPDATE training_iterations SET checkpoint = %s, state = %s, metrics = %s, finished_at = now()
                   WHERE run_id = %s AND number = %s AND finished_at IS NULL
                     AND EXISTS (SELECT 1 FROM training_runs WHERE id = %s AND lease_owner = %s) RETURNING number""",
                (checkpoint, state, Jsonb(metrics), run_id, number, run_id, owner)).fetchone()
        if recorded is None:
            raise LeaseLost(f"iteration {number} was not recorded: this trainer no longer holds training run {run_id}")
        log("training_iteration", run_id=run_id, iteration=number, job_id=job_id, checkpoint=checkpoint, **metrics)
        if number % config.evaluate_every == 0 or number == config.iterations:
            await _evaluate(run, config, number, checkpoint, slots)
        await _delete_superseded_checkpoints(run_id)
    with store.connect() as c:
        c.execute("UPDATE training_runs SET status = 'finished', finished_at = now() WHERE id = %s AND status = 'running'", (run_id,))


async def _delete_superseded_checkpoints(run_id: str) -> None:
    """Frees checkpoint storage. Keeps the newest iteration's saved state and weights, and the weights of every evaluated iteration.

    A deletion that fails is logged and tried again after the next iteration.
    """
    import tinker

    rest = tinker.RestClient()
    superseded = store.rows(
        """SELECT i.number, i.state, i.checkpoint, i.state_deleted_at, i.checkpoint_deleted_at,
                  EXISTS (SELECT 1 FROM training_evaluations e WHERE e.run_id = i.run_id AND e.after_iteration = i.number) AS evaluated
           FROM training_iterations i
           WHERE i.run_id = %s AND i.finished_at IS NOT NULL
             AND i.number < (SELECT max(number) FROM training_iterations WHERE run_id = %s AND finished_at IS NOT NULL)
             AND (i.state_deleted_at IS NULL OR i.checkpoint_deleted_at IS NULL) ORDER BY i.number""", run_id, run_id)
    for row in superseded:
        for column, path, keep in (("state_deleted_at", row["state"], False), ("checkpoint_deleted_at", row["checkpoint"], row["evaluated"])):
            if keep or row[column] is not None:
                continue
            try:
                await rest.delete_checkpoint_from_tinker_path(path)
            except Exception as e:
                log("checkpoint_delete_failed", run_id=run_id, iteration=row["number"], path=path, error=f"{type(e).__name__}: {e}")
                continue
            with store.connect() as c:
                c.execute(f"UPDATE training_iterations SET {column} = now() WHERE run_id = %s AND number = %s", (run_id, row["number"]))


def runs_needing_trainer(backend: Backend) -> list[str]:
    """Unfinished runs on this backend that no trainer holds: never started, or held on a lease that expired a while ago."""
    return [row["id"] for row in store.rows(
        """SELECT id FROM training_runs WHERE status = 'running' AND config->>'backend' = %s
             AND ((lease_owner IS NULL AND created_at < now() - interval '1 minute')
                  OR lease_expires_at < now() - interval '2 minutes')""", backend.value)]


def run_detail(run_id: str) -> dict:
    evaluations = store.rows(
        """SELECT e.after_iteration, e.job_id, avg(r.reward) FILTER (WHERE r.status = 'graded') AS mean_reward,
                  count(*) FILTER (WHERE r.status = 'graded') AS graded, count(*) AS rollouts
           FROM training_evaluations e LEFT JOIN rollouts r ON r.job_id = e.job_id
           WHERE e.run_id = %s GROUP BY e.after_iteration, e.job_id ORDER BY e.after_iteration""", run_id)
    return {"run": _run(run_id), "iterations": _iterations(run_id), "evaluations": evaluations}
