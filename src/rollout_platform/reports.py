"""Read models for jobs and rollouts. Shared by the command line and the web service, so both report the same numbers."""

import json
from collections.abc import Iterator
from enum import Enum

from .artifacts import read_artifact
from .backends import Backend
from .rollout import TRAJECTORY_FILE
from .store import connect, rows

MAX_PAGE_SIZE = 200
EXPORT_BATCH = 500


class RolloutFilter(Enum):
    ALL = "all"
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    ACTIVE = "active"


ROLLOUT_FILTER_SQL = {
    RolloutFilter.ALL: "TRUE",
    RolloutFilter.PASSED: "r.status = 'graded' AND r.reward = 1",
    RolloutFilter.FAILED: "r.status = 'graded' AND r.reward < 1",
    RolloutFilter.ERROR: "r.status = 'error'",
    RolloutFilter.ACTIVE: "r.status IN ('queued', 'running')",
}

STATUS_COUNTS = """
    count(r.id) AS rollouts,
    count(*) FILTER (WHERE r.status = 'queued') AS queued,
    count(*) FILTER (WHERE r.status = 'running') AS running,
    count(*) FILTER (WHERE r.status = 'graded') AS graded,
    count(*) FILTER (WHERE r.status = 'graded' AND r.reward = 1) AS passed,
    count(*) FILTER (WHERE r.status = 'error') AS errors,
    count(*) FILTER (WHERE r.status = 'cancelled') AS cancelled,
    avg(r.reward) FILTER (WHERE r.status = 'graded') AS pass_rate
"""


def _page_size(limit: int) -> int:
    return max(1, min(limit, MAX_PAGE_SIZE))


def list_jobs(limit: int = 50, before: str | None = None) -> dict:
    """Newest first. `before` is the `next` cursor from the previous page."""
    cursor_filter, params = "TRUE", []
    if before:
        created_at, _, job_id = before.partition("|")
        cursor_filter, params = "(j.created_at, j.id) < (%s::timestamptz, %s)", [created_at, job_id]
    page = rows(
        f"""SELECT j.*, s.* FROM jobs j
            CROSS JOIN LATERAL (SELECT {STATUS_COUNTS}, sum(r.cost_usd) AS cost_usd FROM rollouts r WHERE r.job_id = j.id) s
            WHERE {cursor_filter} ORDER BY j.created_at DESC, j.id DESC LIMIT %s""",
        *params, _page_size(limit) + 1)
    more = len(page) > _page_size(limit)
    page = page[:_page_size(limit)]
    return {"jobs": page, "next": f"{page[-1]['created_at'].isoformat()}|{page[-1]['id']}" if more else None}


def job_detail(job_id: str) -> dict | None:
    with connect() as c:
        job = c.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()
        if job is None:
            return None
        summary = c.execute(
            f"""SELECT {STATUS_COUNTS}, avg(r.score) FILTER (WHERE r.status = 'graded') AS mean_score,
                       sum(r.cost_usd) AS cost_usd, sum(r.input_tokens) AS input_tokens, sum(r.output_tokens) AS output_tokens,
                       min(r.started_at) AS started_at, max(r.finished_at) AS last_finished_at
                FROM rollouts r WHERE r.job_id = %s""", (job_id,)).fetchone()
        groups = c.execute(
            """SELECT t.task_id, t.family, t.level, t.seed, count(r.id) AS rollouts,
                      count(*) FILTER (WHERE r.status = 'graded') AS graded,
                      avg(r.reward) FILTER (WHERE r.status = 'graded') AS pass_rate,
                      avg(r.score) FILTER (WHERE r.status = 'graded') AS mean_score,
                      avg(r.tool_calls) FILTER (WHERE r.status = 'graded') AS mean_tool_calls,
                      count(*) FILTER (WHERE r.status = 'error') AS errors,
                      count(*) FILTER (WHERE r.status IN ('queued', 'running')) AS active,
                      count(*) FILTER (WHERE r.status = 'graded') >= 2
                        AND min(r.reward) FILTER (WHERE r.status = 'graded') = max(r.reward) FILTER (WHERE r.status = 'graded')
                        AS no_signal
               FROM job_tasks t LEFT JOIN rollouts r ON r.job_id = t.job_id AND r.task_id = t.task_id
               WHERE t.job_id = %s GROUP BY t.task_id, t.family, t.level, t.seed, t.position ORDER BY t.position""",
            (job_id,)).fetchall()
        failed_criteria = c.execute(
            """SELECT criterion->>'kind' AS kind, count(DISTINCT r.id) AS rollouts
               FROM rollouts r CROSS JOIN LATERAL jsonb_array_elements(r.criteria) AS criterion
               WHERE r.job_id = %s AND r.status = 'graded' AND r.reward < 1 AND NOT (criterion->>'passed')::boolean
               GROUP BY 1 ORDER BY 2 DESC, 1""", (job_id,)).fetchall()
        failed_by_stop = c.execute(
            """SELECT agent_stop, count(*) AS rollouts FROM rollouts
               WHERE job_id = %s AND status = 'graded' AND reward < 1 GROUP BY 1 ORDER BY 2 DESC""", (job_id,)).fetchall()
        infra_failures = c.execute(
            """SELECT e.failure_stage AS stage, count(*) AS executions FROM rollout_executions e
               JOIN rollouts r ON r.id = e.rollout_id
               WHERE r.job_id = %s AND e.outcome = 'infra_failure' GROUP BY 1 ORDER BY 2 DESC""", (job_id,)).fetchall()
    return {"job": job, "summary": summary, "groups": groups, "failed_criteria": failed_criteria,
            "failed_by_agent_stop": failed_by_stop, "infra_failures": infra_failures}


def list_rollouts(job_id: str, task_id: str | None = None, result: RolloutFilter = RolloutFilter.ALL,
                  limit: int = 100, offset: int = 0) -> dict:
    filters, params = ["r.job_id = %s", ROLLOUT_FILTER_SQL[result]], [job_id]
    if task_id:
        filters.append("r.task_id = %s")
        params.append(task_id)
    where = " AND ".join(filters)
    with connect() as c:
        total = c.execute(f"SELECT count(*) AS n FROM rollouts r WHERE {where}", params).fetchone()["n"]
        page = c.execute(
            f"""SELECT r.id, r.task_id, r.attempt, r.status, r.reward, r.score, r.agent_stop, r.turns, r.tool_calls, r.cost_usd,
                       r.error, r.started_at, r.finished_at,
                       (SELECT count(*) FROM rollout_executions e WHERE e.rollout_id = r.id) AS executions
                FROM rollouts r JOIN job_tasks t ON t.job_id = r.job_id AND t.task_id = r.task_id
                WHERE {where} ORDER BY t.position, r.attempt LIMIT %s OFFSET %s""",
            [*params, _page_size(limit), max(offset, 0)]).fetchall()
    return {"total": total, "offset": offset, "rollouts": page}


def rollout_detail(rollout_id: str) -> dict | None:
    with connect() as c:
        rollout = c.execute(
            """SELECT r.*, t.family, t.level, t.seed, t.instruction, j.name AS job_name, j.model, j.backend, j.max_turns
               FROM rollouts r JOIN job_tasks t ON t.job_id = r.job_id AND t.task_id = r.task_id JOIN jobs j ON j.id = r.job_id
               WHERE r.id = %s""", (rollout_id,)).fetchone()
        if rollout is None:
            return None
        executions = c.execute("SELECT * FROM rollout_executions WHERE rollout_id = %s ORDER BY number", (rollout_id,)).fetchall()
    return {"rollout": rollout, "executions": executions}


def trajectory(backend: Backend, job_id: str, rollout_id: str, execution: int) -> list[dict]:
    """The execution's trajectory events. A half-written last line from a running execution is skipped."""
    text = read_artifact(backend, job_id, rollout_id, execution, TRAJECTORY_FILE) or ""
    events = []
    for line in text.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return events


def export_job(job_id: str) -> Iterator[str]:
    """JSON lines: the job, then every rollout with its grade criteria and executions. Streams in batches."""
    detail = job_detail(job_id)
    yield json.dumps({"kind": "job", **detail}, default=str) + "\n"
    after = ""
    while True:
        batch = rows(
            """SELECT r.*, coalesce((SELECT json_agg(e ORDER BY e.number) FROM rollout_executions e WHERE e.rollout_id = r.id), '[]')
                      AS executions
               FROM rollouts r WHERE r.job_id = %s AND r.id > %s ORDER BY r.id LIMIT %s""", job_id, after, EXPORT_BATCH)
        if not batch:
            return
        for rollout in batch:
            yield json.dumps({"kind": "rollout", **rollout}, default=str) + "\n"
        after = batch[-1]["id"]
