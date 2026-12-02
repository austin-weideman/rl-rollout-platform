"""Jobs, rollouts, and rollout executions in PostgreSQL, and the lease protocol that keeps each rollout on one supervisor.

A rollout is one attempt at a task, graded once. An execution is one try at running it. Infrastructure failures and
crashed supervisors end an execution and start another, up to MAX_EXECUTIONS_PER_ROLLOUT. An execution handed back
by a supervisor that shut down cleanly is "released" and does not count toward that limit.
"""

import os
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from .agents import AgentResult
from .backends import Backend
from .environments import TaskSpec
from .limits import LEASE_TTL_S, MAX_EXECUTIONS_PER_ROLLOUT
from .outcome import Graded, InfraFailure


class RolloutStatus(Enum):
    QUEUED = "queued"
    RUNNING = "running"
    GRADED = "graded"
    ERROR = "error"
    CANCELLED = "cancelled"


class ExecutionOutcome(Enum):
    GRADED = "graded"
    INFRA_FAILURE = "infra_failure"
    ABANDONED = "abandoned"
    RELEASED = "released"
    CANCELLED = "cancelled"


ACTIVE = (RolloutStatus.QUEUED.value, RolloutStatus.RUNNING.value)

MIGRATIONS = [
    """
    CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        backend TEXT NOT NULL CHECK (backend IN ('local', 'docker', 'modal')),
        model TEXT NOT NULL,
        attempts_per_task INTEGER NOT NULL CHECK (attempts_per_task > 0),
        max_turns INTEGER NOT NULL CHECK (max_turns > 0),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    CREATE INDEX jobs_by_created_at ON jobs (created_at DESC, id DESC);

    CREATE TABLE job_tasks (
        job_id TEXT NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
        task_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        family TEXT NOT NULL,
        level TEXT NOT NULL,
        seed INTEGER NOT NULL,
        instruction TEXT NOT NULL,
        PRIMARY KEY (job_id, task_id),
        UNIQUE (job_id, position)
    );

    CREATE TABLE rollouts (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        attempt INTEGER NOT NULL CHECK (attempt > 0),
        status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'graded', 'error', 'cancelled')),
        lease_owner TEXT,
        lease_expires_at TIMESTAMPTZ,
        supervisor_call_id TEXT,
        dispatched_at TIMESTAMPTZ,
        reward DOUBLE PRECISION,
        score DOUBLE PRECISION,
        agent_stop TEXT CHECK (agent_stop IN ('finished', 'max_turns', 'time_limit')),
        turns INTEGER,
        tool_calls INTEGER,
        input_tokens BIGINT,
        cached_input_tokens BIGINT,
        output_tokens BIGINT,
        cost_usd DOUBLE PRECISION,
        final_message TEXT,
        criteria JSONB,
        error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        started_at TIMESTAMPTZ,
        finished_at TIMESTAMPTZ,
        FOREIGN KEY (job_id, task_id) REFERENCES job_tasks (job_id, task_id) ON DELETE CASCADE,
        UNIQUE (job_id, task_id, attempt),
        CHECK ((status = 'running') = (lease_owner IS NOT NULL AND lease_expires_at IS NOT NULL)),
        CHECK ((status = 'graded') = (reward IS NOT NULL AND score IS NOT NULL AND agent_stop IS NOT NULL AND criteria IS NOT NULL)),
        CHECK ((status = 'error') = (error IS NOT NULL)),
        CHECK ((status IN ('graded', 'error', 'cancelled')) = (finished_at IS NOT NULL))
    );
    CREATE INDEX rollouts_by_job ON rollouts (job_id, status);
    CREATE INDEX rollouts_active ON rollouts (created_at, id) WHERE status IN ('queued', 'running');

    CREATE TABLE rollout_executions (
        rollout_id TEXT NOT NULL REFERENCES rollouts (id) ON DELETE CASCADE,
        number INTEGER NOT NULL CHECK (number > 0),
        owner TEXT NOT NULL,
        started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        finished_at TIMESTAMPTZ,
        outcome TEXT CHECK (outcome IN ('graded', 'infra_failure', 'abandoned', 'released', 'cancelled')),
        failure_stage TEXT CHECK (failure_stage IN ('sandbox', 'model_api', 'grading', 'timeout', 'internal')),
        failure_reason TEXT,
        PRIMARY KEY (rollout_id, number),
        CHECK ((finished_at IS NULL) = (outcome IS NULL)),
        CHECK ((outcome = 'infra_failure') = (failure_stage IS NOT NULL AND failure_reason IS NOT NULL))
    );
    CREATE UNIQUE INDEX one_open_execution_per_rollout ON rollout_executions (rollout_id) WHERE finished_at IS NULL;
    """,
    """
    ALTER TABLE job_tasks ADD COLUMN environment TEXT NOT NULL DEFAULT 'helpdesk';
    ALTER TABLE job_tasks ALTER COLUMN environment DROP DEFAULT;
    ALTER TABLE rollouts ADD CONSTRAINT reward_in_unit_range CHECK (reward BETWEEN 0 AND 1);
    """,
    """
    ALTER TABLE rollouts DROP CONSTRAINT rollouts_agent_stop_check;
    ALTER TABLE rollouts ADD CONSTRAINT rollouts_agent_stop_check
        CHECK (agent_stop IN ('finished', 'max_turns', 'time_limit', 'context_limit'));
    """,
    """
    CREATE TABLE training_runs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        environment TEXT NOT NULL,
        sampler TEXT NOT NULL,
        config JSONB NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('running', 'finished')),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        finished_at TIMESTAMPTZ,
        CHECK ((status = 'finished') = (finished_at IS NOT NULL))
    );
    CREATE TABLE training_iterations (
        run_id TEXT NOT NULL REFERENCES training_runs (id) ON DELETE CASCADE,
        number INTEGER NOT NULL CHECK (number > 0),
        job_id TEXT NOT NULL UNIQUE REFERENCES jobs (id),
        checkpoint TEXT,
        state TEXT,
        metrics JSONB,
        started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        finished_at TIMESTAMPTZ,
        PRIMARY KEY (run_id, number),
        CHECK ((finished_at IS NULL) = (checkpoint IS NULL)),
        CHECK ((finished_at IS NULL) = (state IS NULL)),
        CHECK ((finished_at IS NULL) = (metrics IS NULL))
    );
    CREATE TABLE training_evaluations (
        run_id TEXT NOT NULL REFERENCES training_runs (id) ON DELETE CASCADE,
        after_iteration INTEGER NOT NULL CHECK (after_iteration >= 0),
        job_id TEXT NOT NULL UNIQUE REFERENCES jobs (id),
        PRIMARY KEY (run_id, after_iteration)
    );
    """,
    """
    ALTER TABLE training_runs ADD COLUMN lease_owner TEXT, ADD COLUMN lease_expires_at TIMESTAMPTZ,
        ADD CONSTRAINT lease_fields_together CHECK ((lease_owner IS NULL) = (lease_expires_at IS NULL));
    """,
    """
    ALTER TABLE training_iterations ADD COLUMN state_deleted_at TIMESTAMPTZ, ADD COLUMN checkpoint_deleted_at TIMESTAMPTZ;
    """,
]

_pool: ConnectionPool | None = None


def _get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=10, open=True,
                               kwargs={"row_factory": dict_row, "prepare_threshold": None})
    return _pool


@contextmanager
def connect() -> Iterator[Connection]:
    with _get_pool().connection() as connection:
        yield connection


def migrate() -> int:
    """Applies pending migrations. Safe to run from several processes at once. Returns the schema version."""
    with connect() as c:
        c.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
        c.execute("LOCK TABLE schema_version IN EXCLUSIVE MODE")
        row = c.execute("SELECT version FROM schema_version").fetchone()
        if row is None:
            c.execute("INSERT INTO schema_version VALUES (0)")
        version = row["version"] if row else 0
        for number, migration in enumerate(MIGRATIONS[version:], start=version + 1):
            c.execute(migration)
            c.execute("UPDATE schema_version SET version = %s", (number,))
            version = number
        return version


def rows(sql: str, *params) -> list[dict]:
    with connect() as c:
        return c.execute(sql, params).fetchall()


@dataclass(frozen=True)
class NewTask:
    spec: TaskSpec
    instruction: str


def create_job(name: str, backend: Backend, model: str, attempts_per_task: int, max_turns: int, tasks: list[NewTask],
               in_same_transaction: Callable[[Connection, str], None] = lambda connection, job_id: None) -> tuple[str, list[str]]:
    """`in_same_transaction` runs with the new job's id before the commit, so a row that refers to the job is never orphaned."""
    job_id = uuid.uuid4().hex[:10]
    rollout_rows = [(uuid.uuid4().hex[:12], job_id, t.spec.task_id, attempt)
                    for t in tasks for attempt in range(1, attempts_per_task + 1)]
    with connect() as c, c.transaction():
        c.execute("INSERT INTO jobs (id, name, backend, model, attempts_per_task, max_turns) VALUES (%s, %s, %s, %s, %s, %s)",
                  (job_id, name, backend.value, model, attempts_per_task, max_turns))
        with c.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO job_tasks (job_id, task_id, position, environment, family, level, seed, instruction) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [(job_id, t.spec.task_id, n, t.spec.environment, t.spec.family, t.spec.level, t.spec.seed, t.instruction) for n, t in enumerate(tasks)])
            cursor.executemany("INSERT INTO rollouts (id, job_id, task_id, attempt, status) VALUES (%s, %s, %s, %s, 'queued')",
                               rollout_rows)
        in_same_transaction(c, job_id)
    return job_id, [r[0] for r in rollout_rows]


@dataclass(frozen=True)
class Claim:
    """A rollout this supervisor now holds the lease on, and the execution it just started."""

    rollout_id: str
    job_id: str
    task_spec: TaskSpec
    backend: Backend
    model: str
    max_turns: int
    execution: int


CLAIMABLE = """(r.status = 'queued' OR (r.status = 'running' AND (r.lease_expires_at < now() OR r.lease_owner = %(owner)s)))"""


def claim(owner: str, *, rollout_id: str | None = None, job_id: str | None = None,
          backends: tuple[Backend, ...] | None = None) -> Claim | None:
    """Takes the lease on one claimable rollout and starts its next execution.

    A rollout is claimable when it is queued, when its lease expired, or when this owner already holds it. A
    rollout that has used up its executions is marked as an error instead.

    A claim for any rollout skips rows another transaction has locked. A claim for one named rollout waits for the
    lock instead, because skipping would strand it: nobody else is coming for that rollout.
    """
    filters = [CLAIMABLE]
    params: dict = {"owner": owner, "ttl": LEASE_TTL_S}
    if rollout_id is not None:
        filters.append("r.id = %(rollout_id)s")
        params["rollout_id"] = rollout_id
    if job_id is not None:
        filters.append("r.job_id = %(job_id)s")
        params["job_id"] = job_id
    if backends is not None:
        filters.append("j.backend = ANY(%(backends)s)")
        params["backends"] = [b.value for b in backends]
    while True:
        with connect() as c, c.transaction():
            row = c.execute(
                f"""SELECT r.id, r.job_id, t.environment, t.family, t.level, t.seed, j.backend, j.model, j.max_turns
                    FROM rollouts r JOIN jobs j ON j.id = r.job_id
                    JOIN job_tasks t ON t.job_id = r.job_id AND t.task_id = r.task_id
                    WHERE {' AND '.join(filters)}
                    ORDER BY r.created_at, r.id LIMIT 1 FOR UPDATE OF r {'' if rollout_id is not None else 'SKIP LOCKED'}""",
                params).fetchone()
            if row is None:
                return None
            c.execute("""UPDATE rollout_executions SET finished_at = now(), outcome = 'abandoned'
                         WHERE rollout_id = %s AND finished_at IS NULL""", (row["id"],))
            counts = c.execute(
                """SELECT count(*) AS started, count(*) FILTER (WHERE outcome IS DISTINCT FROM 'released') AS used
                   FROM rollout_executions WHERE rollout_id = %s""", (row["id"],)).fetchone()
            if counts["used"] >= MAX_EXECUTIONS_PER_ROLLOUT:
                _mark_error(c, row["id"], f"Used all {MAX_EXECUTIONS_PER_ROLLOUT} executions. {_last_failure(c, row['id'])}")
                if rollout_id is not None:
                    return None
                continue
            c.execute("""UPDATE rollouts SET status = 'running', lease_owner = %(owner)s,
                                lease_expires_at = now() + make_interval(secs => %(ttl)s), started_at = coalesce(started_at, now())
                         WHERE id = %(id)s""", {**params, "id": row["id"]})
            number = counts["started"] + 1
            c.execute("INSERT INTO rollout_executions (rollout_id, number, owner) VALUES (%s, %s, %s)", (row["id"], number, owner))
            return Claim(row["id"], row["job_id"], TaskSpec(row["environment"], row["family"], row["level"], row["seed"]), Backend(row["backend"]),
                         row["model"], row["max_turns"], number)


def _last_failure(c: Connection, rollout_id: str) -> str:
    row = c.execute("""SELECT outcome, failure_stage, failure_reason FROM rollout_executions
                       WHERE rollout_id = %s ORDER BY number DESC LIMIT 1""", (rollout_id,)).fetchone()
    if row is None:
        return ""
    if row["outcome"] == ExecutionOutcome.INFRA_FAILURE.value:
        return f"Last failure: {row['failure_stage']}: {row['failure_reason'][-1000:]}"
    return f"Last execution: {row['outcome']}."


def _mark_error(c: Connection, rollout_id: str, error: str) -> None:
    c.execute("""UPDATE rollouts SET status = 'error', error = %s, lease_owner = NULL, lease_expires_at = NULL, finished_at = now()
                 WHERE id = %s""", (error, rollout_id))


def renew_lease(claim: Claim, owner: str) -> bool:
    """Extends the lease. False means the lease is gone: the rollout was cancelled or another supervisor took it."""
    with connect() as c:
        return c.execute("""UPDATE rollouts SET lease_expires_at = now() + make_interval(secs => %s)
                            WHERE id = %s AND lease_owner = %s AND status = 'running' RETURNING id""",
                         (LEASE_TTL_S, claim.rollout_id, owner)).fetchone() is not None


def _close_execution(c: Connection, claim: Claim, outcome: ExecutionOutcome, failure: InfraFailure | None = None) -> None:
    c.execute("""UPDATE rollout_executions SET finished_at = now(), outcome = %s, failure_stage = %s, failure_reason = %s
                 WHERE rollout_id = %s AND number = %s AND finished_at IS NULL""",
              (outcome.value, failure.stage.value if failure else None, failure.reason if failure else None,
               claim.rollout_id, claim.execution))


def _still_held(c: Connection, claim: Claim, owner: str) -> bool:
    return c.execute("SELECT 1 FROM rollouts WHERE id = %s AND lease_owner = %s AND status = 'running' FOR UPDATE",
                     (claim.rollout_id, owner)).fetchone() is not None


def _lost_outcome(c: Connection, claim: Claim) -> ExecutionOutcome:
    status = c.execute("SELECT status FROM rollouts WHERE id = %s", (claim.rollout_id,)).fetchone()["status"]
    return ExecutionOutcome.CANCELLED if status == RolloutStatus.CANCELLED.value else ExecutionOutcome.ABANDONED


def record_graded(claim: Claim, owner: str, outcome: Graded, agent: AgentResult, grade: dict) -> bool:
    """Stores the grade. False means the lease was lost first, so the result was discarded."""
    with connect() as c, c.transaction():
        if not _still_held(c, claim, owner):
            _close_execution(c, claim, _lost_outcome(c, claim))
            return False
        _close_execution(c, claim, ExecutionOutcome.GRADED)
        usage = agent.usage
        c.execute(
            """UPDATE rollouts SET status = 'graded', reward = %s, score = %s, agent_stop = %s, turns = %s, tool_calls = %s,
                      input_tokens = %s, cached_input_tokens = %s, output_tokens = %s, cost_usd = %s, final_message = %s,
                      criteria = %s, lease_owner = NULL, lease_expires_at = NULL, finished_at = now()
               WHERE id = %s""",
            (outcome.reward, outcome.score, outcome.agent_stop.value, agent.turns, agent.tool_calls, usage.input_tokens,
             usage.cached_input_tokens, usage.output_tokens, usage.cost_usd, agent.final_message, Jsonb(grade["criteria"]),
             claim.rollout_id))
        return True


def record_infra_failure(claim: Claim, owner: str, failure: InfraFailure) -> bool:
    """Records a failed execution. True means the rollout may run again; False means it is finished or no longer ours."""
    with connect() as c, c.transaction():
        if not _still_held(c, claim, owner):
            _close_execution(c, claim, _lost_outcome(c, claim))
            return False
        _close_execution(c, claim, ExecutionOutcome.INFRA_FAILURE, failure)
        used = c.execute("""SELECT count(*) AS n FROM rollout_executions WHERE rollout_id = %s AND outcome <> 'released'""",
                         (claim.rollout_id,)).fetchone()["n"]
        if used >= MAX_EXECUTIONS_PER_ROLLOUT:
            _mark_error(c, claim.rollout_id, f"Used all {MAX_EXECUTIONS_PER_ROLLOUT} executions. {_last_failure(c, claim.rollout_id)}")
            return False
        return True


def release(claim: Claim, owner: str) -> None:
    """Hands a rollout back to the queue when its supervisor shuts down cleanly, so another can claim it at once."""
    with connect() as c, c.transaction():
        _close_execution(c, claim, ExecutionOutcome.RELEASED)
        c.execute("""UPDATE rollouts SET status = 'queued', lease_owner = NULL, lease_expires_at = NULL
                     WHERE id = %s AND lease_owner = %s AND status = 'running'""", (claim.rollout_id, owner))


def record_lost(claim: Claim) -> None:
    with connect() as c, c.transaction():
        _close_execution(c, claim, _lost_outcome(c, claim))


def cancel_job(job_id: str) -> int:
    with connect() as c, c.transaction():
        cancelled = c.execute(
            """UPDATE rollouts SET status = 'cancelled', lease_owner = NULL, lease_expires_at = NULL, finished_at = now()
               WHERE job_id = %s AND status = ANY(%s) RETURNING id""", (job_id, list(ACTIVE))).fetchall()
        c.execute("""UPDATE rollout_executions SET finished_at = now(), outcome = 'cancelled'
                     WHERE finished_at IS NULL AND rollout_id = ANY(%s)""", ([r["id"] for r in cancelled],))
        return len(cancelled)


def record_dispatch(dispatched: list[tuple[str, str]]) -> None:
    """Stores the cloud supervisor call that was started for each rollout."""
    with connect() as c, c.cursor() as cursor:
        cursor.executemany("UPDATE rollouts SET supervisor_call_id = %s, dispatched_at = now() WHERE id = %s",
                           [(call_id, rollout_id) for rollout_id, call_id in dispatched])


def rollouts_needing_dispatch(backend: Backend, limit: int = 1000) -> list[dict]:
    """Rollouts with no live supervisor: never dispatched, or running on a lease that expired long ago."""
    return rows(
        """SELECT r.id, r.status, r.supervisor_call_id FROM rollouts r JOIN jobs j ON j.id = r.job_id
           WHERE j.backend = %s AND (
               (r.status = 'queued' AND r.dispatched_at IS NULL AND r.created_at < now() - interval '1 minute')
               OR (r.status = 'queued' AND r.dispatched_at < now() - interval '3 minutes')
               OR (r.status = 'running' AND r.lease_expires_at < now() - interval '5 minutes'))
           ORDER BY r.created_at LIMIT %s""", backend.value, limit)


def undispatched_rollouts(job_id: str) -> list[str]:
    return [row["id"] for row in rows("SELECT id FROM rollouts WHERE job_id = %s AND status = 'queued' AND dispatched_at IS NULL ORDER BY id",
                                      job_id)]


def job_is_finished(job_id: str) -> bool:
    return not rows("SELECT 1 FROM rollouts WHERE job_id = %s AND status = ANY(%s) LIMIT 1", job_id, list(ACTIVE))

