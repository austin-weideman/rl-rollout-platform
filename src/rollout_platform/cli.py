import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime

from dotenv import load_dotenv

from helpdesk_tasks.families import FAMILIES
from helpdesk_tasks.task import TaskSpec, build_task

from .agents import DEFAULT_MODEL
from .artifacts import REPO_ROOT, LocalArtifactStore
from .backends import Backend, grader_for, sandbox_for
from .limits import DEFAULT_MAX_TURNS

RUNS = REPO_ROOT / "runs"
QUERY_ROW_LIMIT = 200
QUERY_TIMEOUT_MS = 15_000
PROGRESS_INTERVAL_S = 10


def command_tasks(args) -> None:
    for f in FAMILIES.values():
        print(f"{f.name}: {', '.join(f.levels)}")


def command_show(args) -> None:
    family, level, seed = args.task_id.rsplit("-", 2)
    task = build_task(TaskSpec(family, level, int(seed.lstrip("s"))))
    print(f"Instruction:\n  {task.instruction}\n\nGround truth (hidden from the agent):\n  {task.ground_truth}")
    print(f"\nComment requirements: {json.dumps(task.answer_key['comment_requirements'])}")


def command_build_images(args) -> None:
    for name in ("world", "grader"):
        subprocess.run(["docker", "build", "-f", f"docker/{name}.Dockerfile", "-t", f"rl-rollout-platform-{name}:latest", "."],
                       cwd=REPO_ROOT, check=True)


def command_validate(args) -> None:
    from .validate import validate_all

    backend = Backend(args.backend)
    out_dir = RUNS / "validate" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{backend.value}"
    failures = asyncio.run(validate_all(args.seeds, sandbox_for(backend, DEFAULT_MAX_TURNS), grader_for(backend), out_dir,
                                        args.concurrency))
    print(f"\nScripted rollouts saved in {out_dir}")
    if failures:
        print("\nVALIDATION FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("Validation passed.")


def command_migrate(args) -> None:
    from .store import migrate

    print(f"Schema version {migrate()}")


def command_run(args) -> None:
    from . import store
    from .jobs import InvalidJobRequest, JobRequest, parse_seeds, submit_job
    from .workers import WorkerPool

    store.migrate()
    backend = Backend(args.backend)
    request = JobRequest(args.name or f"{args.model.split('/')[-1]} on {' '.join(args.tasks)}", backend, args.model,
                         tuple(args.tasks), parse_seeds(args.seeds), args.attempts, args.max_turns)
    try:
        job_id, rollout_ids = submit_job(request)
    except InvalidJobRequest as e:
        sys.exit(str(e))
    print(f"Job {job_id}: {len(rollout_ids)} rollouts on {backend.value}.")
    if backend is Backend.MODAL:
        from .cloud.dispatch import dispatch

        asyncio.run(dispatch(rollout_ids))
        while not store.job_is_finished(job_id):
            _print_progress(job_id)
            time.sleep(PROGRESS_INTERVAL_S)
    else:
        asyncio.run(_run_locally(WorkerPool((backend,), args.slots, LocalArtifactStore(), job_id), job_id))
    _print_job(job_id)


async def _run_locally(pool, job_id: str) -> None:
    async def progress():
        while True:
            await asyncio.sleep(PROGRESS_INTERVAL_S)
            await asyncio.to_thread(_print_progress, job_id)

    reporter = asyncio.create_task(progress())
    try:
        await pool.run(until_job_finished=True)
    finally:
        reporter.cancel()


def _print_progress(job_id: str) -> None:
    from .reports import job_detail

    s = job_detail(job_id)["summary"]
    print(f"  {s['graded']} graded ({s['passed']} passed), {s['errors']} errors, {s['running']} running, {s['queued']} queued",
          file=sys.stderr, flush=True)


def _fmt(value, spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


def _print_job(job_id: str) -> None:
    from .reports import job_detail

    detail = job_detail(job_id)
    if detail is None:
        sys.exit(f"No job {job_id}")
    job, s = detail["job"], detail["summary"]
    print(f"\nJob {job['id']} ({job['name']}): {job['model']} on {job['backend']}, {job['attempts_per_task']} attempts per task")
    print(f"\n{'task':<38} {'pass':>6} {'score':>6} {'calls':>6} {'graded':>7} {'errors':>7}")
    for g in detail["groups"]:
        flag = "  (no signal)" if g["no_signal"] else ""
        print(f"{g['task_id']:<38} {_fmt(g['pass_rate']):>6} {_fmt(g['mean_score']):>6} {_fmt(g['mean_tool_calls'], '.0f'):>6} "
              f"{g['graded']:>7} {g['errors']:>7}{flag}")
    print(f"\npass rate {_fmt(s['pass_rate'])}, {s['graded']} graded, {s['errors']} errors, {s['cancelled']} cancelled, "
          f"{s['queued'] + s['running']} still active, cost ${_fmt(s['cost_usd'], '.4f')}")
    for title, rows, key, count in (("Failed criteria", detail["failed_criteria"], "kind", "rollouts"),
                                    ("Failed rollouts by agent stop", detail["failed_by_agent_stop"], "agent_stop", "rollouts"),
                                    ("Infrastructure failures", detail["infra_failures"], "stage", "executions")):
        if rows:
            print(f"\n{title}: " + ", ".join(f"{r[key]} {r[count]}" for r in rows))


def command_jobs(args) -> None:
    from .reports import list_jobs

    for j in list_jobs(args.limit)["jobs"]:
        print(f"{j['id']}  {j['created_at']:%Y-%m-%d %H:%M}  {j['backend']:<6} {j['model']:<32} "
              f"{j['graded']}/{j['rollouts']} graded  pass {_fmt(j['pass_rate'])}  errors {j['errors']}  {j['name']}")


def command_job(args) -> None:
    _print_job(args.job_id)


def command_cancel(args) -> None:
    from .store import cancel_job

    print(f"Cancelled {cancel_job(args.job_id)} rollouts.")


def command_rollout(args) -> None:
    from .reports import rollout_detail, trajectory

    detail = rollout_detail(args.rollout_id)
    if detail is None:
        sys.exit(f"No rollout {args.rollout_id}")
    r, executions = detail["rollout"], detail["executions"]
    print(f"Rollout {r['id']}: {r['task_id']} attempt {r['attempt']}, job {r['job_id']}, {r['status']}")
    for e in executions:
        failure = f" {e['failure_stage']}: {e['failure_reason'][:300]}" if e["failure_stage"] else ""
        print(f"  execution {e['number']}: {e['outcome'] or 'running'}{failure}")
    if r["error"]:
        print(f"Error: {r['error']}")
    if not executions:
        return
    execution = args.execution or executions[-1]["number"]
    print(f"\nINSTRUCTION: {r['instruction']}\n")
    events = trajectory(Backend(r["backend"]), r["job_id"], r["id"], execution)
    _print_trajectory(events, args.width)
    if r["criteria"]:
        print(f"\nREWARD {r['reward']}  SCORE {r['score']:.2f}")
        for c in r["criteria"]:
            if not c["passed"]:
                print(f"  FAILED: {c['name']}  {c['detail'][:300]}")


def _print_trajectory(events: list[dict], width: int) -> None:
    for event in events:
        if event["kind"] == "model_output":
            if event["content"]:
                print(f"[turn {event['turn']}] MODEL: {event['content'].strip()[:600]}")
            for tool_call in event["tool_calls"]:
                print(f"[turn {event['turn']}] CALL {tool_call['name']} {tool_call['arguments']}")
        elif event["kind"] == "tool_result":
            prefix = "" if "call_id" in event else f"CALL {event['name']} {json.dumps(event.get('args'))}\n"
            print(f"{prefix}    -> {'ok' if event['ok'] else 'ERROR'} {str(event['content'])[:width]}")
        elif event["kind"] == "agent_stop":
            print(f"\nSTOP: {event['stop']} after {event['turns']} turns, {event['tool_calls']} tool calls")


def command_query(args) -> None:
    from .store import connect

    with connect() as c, c.transaction():
        c.execute("SET TRANSACTION READ ONLY")
        c.execute(f"SET LOCAL statement_timeout = {QUERY_TIMEOUT_MS}")
        cursor = c.execute(args.sql)
        rows = cursor.fetchmany(QUERY_ROW_LIMIT + 1)
    for row in rows[:QUERY_ROW_LIMIT]:
        print(json.dumps(row, default=str))
    if len(rows) > QUERY_ROW_LIMIT:
        print(f"(output stopped at {QUERY_ROW_LIMIT} rows)", file=sys.stderr)


def command_serve(args) -> None:
    import uvicorn

    uvicorn.run("rollout_platform.web.app:app", host=args.host, port=args.port)


def command_deploy(args) -> None:
    from .cloud.deploy import deploy

    deploy()


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(prog="rl-rollout-platform")
    subcommands = parser.add_subparsers(required=True)

    subcommands.add_parser("tasks", help="List task families and levels").set_defaults(handler=command_tasks)

    p = subcommands.add_parser("show", help="Show a task's instruction and hidden ground truth")
    p.add_argument("task_id", help="e.g. refund_queue-hard-s1")
    p.set_defaults(handler=command_show)

    subcommands.add_parser("build-images", help="Build the world and grader Docker images").set_defaults(handler=command_build_images)

    p = subcommands.add_parser("validate", help="Check every verifier against scripted submissions")
    p.add_argument("--backend", choices=[b.value for b in Backend], default=Backend.DOCKER.value)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--concurrency", type=int, default=8)
    p.set_defaults(handler=command_validate)

    subcommands.add_parser("migrate", help="Apply database migrations").set_defaults(handler=command_migrate)

    p = subcommands.add_parser("run", help="Submit a job, run it to completion, and print results by task")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--tasks", nargs="+", default=["all"], help="e.g. all, refund_queue, leave_handoff:hard")
    p.add_argument("--seeds", default="1", help="e.g. 1, 1-5, or 1,3,7")
    p.add_argument("--attempts", type=int, default=4, help="Rollouts per task (the group size)")
    p.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    p.add_argument("--backend", choices=[b.value for b in Backend], default=Backend.DOCKER.value)
    p.add_argument("--slots", type=int, default=8, help="Rollouts at once, for local and docker backends")
    p.add_argument("--name", default="")
    p.set_defaults(handler=command_run)

    p = subcommands.add_parser("jobs", help="List recent jobs")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(handler=command_jobs)

    p = subcommands.add_parser("job", help="Print a job's results by task and its failures")
    p.add_argument("job_id")
    p.set_defaults(handler=command_job)

    p = subcommands.add_parser("cancel", help="Cancel a job's queued and running rollouts")
    p.add_argument("job_id")
    p.set_defaults(handler=command_cancel)

    p = subcommands.add_parser("rollout", help="Print a rollout's executions, trajectory, and failed criteria")
    p.add_argument("rollout_id")
    p.add_argument("--execution", type=int)
    p.add_argument("--width", type=int, default=300)
    p.set_defaults(handler=command_rollout)

    p = subcommands.add_parser("query", help="Run one read-only SQL query against the platform database")
    p.add_argument("sql")
    p.set_defaults(handler=command_query)

    p = subcommands.add_parser("serve", help="Run the web service with local workers")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    p.set_defaults(handler=command_serve)

    subcommands.add_parser("deploy", help="Deploy the platform to Modal").set_defaults(handler=command_deploy)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
