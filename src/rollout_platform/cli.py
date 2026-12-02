import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from statistics import fmean

from dotenv import load_dotenv

from . import registry
from .agents import DEFAULT_MODEL
from .artifacts import REPO_ROOT, LocalArtifactStore
from .backends import Backend, grader_for, sandbox_for
from .environments import ImageRole
from .limits import DEFAULT_MAX_TURNS

RUNS = REPO_ROOT / "runs"
QUERY_ROW_LIMIT = 200
QUERY_TIMEOUT_MS = 15_000
PROGRESS_INTERVAL_S = 10


def command_tasks(args) -> None:
    for environment in registry.environments().values():
        print(f"{environment.name}")
        for family, levels in environment.families.items():
            print(f"  {family}: {', '.join(levels)}")
        if environment.scripted_policies:
            print(f"  scripted policies: {', '.join('policy:' + name for name in environment.scripted_policies)}")


def command_show(args) -> None:
    spec = registry.parse_task_id(args.task_id)
    environment = registry.environment(spec.environment)
    task = environment.build_task(spec)
    print(f"System prompt:\n{task.system_prompt}\n\nInstruction:\n  {task.instruction}")
    print(f"\nHidden from the agent:\n  {environment.describe_hidden(task)}")


def command_build_images(args) -> None:
    for environment in registry.environments().values():
        for role in ImageRole:
            subprocess.run(["docker", "build", "-f", f"docker/{role.value}.Dockerfile", "--build-arg", f"PACKAGE={environment.package(role)}",
                            "-t", environment.docker_image(role), "."], cwd=REPO_ROOT, check=True)


def command_validate(args) -> None:
    from .validate import validate_environment

    backend = Backend(args.backend)
    out_dir = RUNS / "validate" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{backend.value}"
    chosen = [registry.environment(name) for name in (args.environment or registry.environments())]

    async def validate_chosen() -> list[str]:
        failures = []
        for environment in chosen:
            failures += await validate_environment(environment, args.seeds, sandbox_for(backend, DEFAULT_MAX_TURNS),
                                                   grader_for(backend), out_dir, args.concurrency)
        return failures

    failures = asyncio.run(validate_chosen())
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
    request = JobRequest(args.name or f"{args.model.split('/')[-1]} on {' '.join(args.tasks)}", args.environment, backend, args.model,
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
    print(f"\n{'task':<44} {'reward':>6} {'score':>6} {'calls':>6} {'graded':>7} {'errors':>7}")
    for g in detail["groups"]:
        flag = "  (no signal)" if g["no_signal"] else ""
        print(f"{g['task_id']:<44} {_fmt(g['pass_rate']):>6} {_fmt(g['mean_score']):>6} {_fmt(g['mean_tool_calls'], '.0f'):>6} "
              f"{g['graded']:>7} {g['errors']:>7}{flag}")
    print(f"\nmean reward {_fmt(s['pass_rate'], '.3f')}, {s['graded']} graded, {s['errors']} errors, {s['cancelled']} cancelled, "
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


def command_compare(args) -> None:
    from .compare import compare_jobs

    try:
        comparison = compare_jobs(args.job_ids)
    except ValueError as e:
        sys.exit(str(e))
    if not comparison.task_ids:
        sys.exit("These jobs have no graded task in common.")
    reference_names = list(dict.fromkeys(name for refs in comparison.references.values() for name in refs))
    for number, job in enumerate(comparison.jobs, start=1):
        print(f"[{number}] {job.job_id}  {job.model}  {job.name}")
    header = [f"{name:>8}" for name in reference_names] + [f"{'[' + str(n) + ']':>16}" for n in range(1, len(comparison.jobs) + 1)]
    print(f"\n{'task':<44} " + " ".join(header))
    for task_id in comparison.task_ids:
        cells = [f"{_fmt(comparison.references[task_id].get(name), '.3f'):>8}" for name in reference_names]
        for job in comparison.jobs:
            error = comparison.task_standard_error(job.job_id, task_id)
            runs = len(comparison.rewards[job.job_id, task_id])
            cells.append(f"{comparison.task_mean(job.job_id, task_id):.3f} ±{_fmt(error, '.3f')} ({runs})".rjust(16))
        print(f"{task_id:<44} " + " ".join(cells))
    means = [f"{fmean(comparison.references[t][name] for t in comparison.task_ids):>8.3f}"
             if all(name in comparison.references[t] for t in comparison.task_ids) else f"{'-':>8}" for name in reference_names]
    print(f"{'mean over tasks':<44} " + " ".join(means + [f"{comparison.overall(job.job_id):>16.3f}" for job in comparison.jobs]))
    baseline = comparison.jobs[0]
    for number, job in enumerate(comparison.jobs[1:], start=2):
        difference, low, high = comparison.difference_interval(job.job_id, baseline.job_id)
        print(f"\n[{number}] minus [1]: {difference:+.3f}, 95% bootstrap interval {low:+.3f} to {high:+.3f}")


DEFAULT_SAMPLER = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
REINFORCEMENT_LEARNING_RATE_REFERENCE = (4e-5, "Qwen/Qwen3.5-4B")


def command_train(args) -> None:
    from tinker_cookbook import hyperparam_utils

    from . import store, trainer

    store.migrate()
    if args.resume:
        run_id = args.resume
        if args.extend_to:
            try:
                trainer.extend_run(run_id, args.extend_to)
            except ValueError as e:
                sys.exit(str(e))
    else:
        reference_rate, reference_model = REINFORCEMENT_LEARNING_RATE_REFERENCE
        rate = args.learning_rate or hyperparam_utils.transfer_lr(reference_rate, reference_model, args.sampler)
        config = trainer.TrainingConfig(args.iterations, args.tasks_per_iteration, args.group_size, rate, args.lora_rank,
                                        args.max_turns, args.evaluate_every, args.evaluation_attempts, args.backend)
        run_id = trainer.create_run(args.name, args.environment, args.sampler, config)
    if Backend(trainer.run_detail(run_id)["run"]["config"]["backend"]) is Backend.MODAL:
        from .cloud.dispatch import start_trainer

        asyncio.run(start_trainer(run_id))
        print(f"Training run {run_id} is training in the cloud. Follow it with: rl-rollout-platform training-run {run_id}")
        return
    print(f"Training run {run_id}. Resume with: rl-rollout-platform train --resume {run_id}", flush=True)
    try:
        asyncio.run(trainer.train(run_id, args.slots))
    except (trainer.RunIsBusy, trainer.LeaseLost) as e:
        sys.exit(str(e))
    _print_training_run(run_id)


def _print_training_run(run_id: str) -> None:
    from . import trainer

    try:
        detail = trainer.run_detail(run_id)
    except ValueError as e:
        sys.exit(str(e))
    run = detail["run"]
    print(f"\nTraining run {run['id']} ({run['name']}): {run['sampler']} on {run['environment']}, {run['status']}")
    print(f"config: {json.dumps(run['config'])}")
    print(f"\n{'iter':>4} {'job':<10} {'reward':>7} {'vs random':>9} {'signal':>8} {'tokens':>9} {'loss':>10} {'sample s':>8} {'train s':>7}")
    for row in detail["iterations"]:
        m = row["metrics"]
        if m is None:
            print(f"{row['number']:>4} {row['job_id']:<10} running")
            continue
        print(f"{row['number']:>4} {row['job_id']:<10} {_fmt(m['mean_reward'], '.3f'):>7} {_fmt(m['mean_reward_above_random'], '+.3f'):>9} "
              f"{str(m['groups_with_signal']) + '/' + str(m['groups']):>8} {m['tokens']:>9} {_fmt(m['loss'], '.1f'):>10} "
              f"{m['sampling_seconds']:>8} {m['training_seconds']:>7}")
    print("\nHeld-out evaluations (compare any two with `rl-rollout-platform compare <job> <job>`):")
    for row in detail["evaluations"]:
        print(f"  after iteration {row['after_iteration']:>3}: job {row['job_id']}  mean reward {_fmt(row['mean_reward'], '.3f')}  "
              f"({row['graded']}/{row['rollouts']} graded)")


def command_training_run(args) -> None:
    _print_training_run(args.run_id)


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

    subcommands.add_parser("build-images", help="Build every environment's world and grader Docker images").set_defaults(handler=command_build_images)

    p = subcommands.add_parser("validate", help="Check every verifier against scripted submissions")
    p.add_argument("--environment", nargs="+", choices=sorted(registry.environments()), help="Default: every environment")
    p.add_argument("--backend", choices=[b.value for b in Backend], default=Backend.DOCKER.value)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--concurrency", type=int, default=8)
    p.set_defaults(handler=command_validate)

    subcommands.add_parser("migrate", help="Apply database migrations").set_defaults(handler=command_migrate)

    p = subcommands.add_parser("run", help="Submit a job, run it to completion, and print results by task")
    p.add_argument("--environment", choices=sorted(registry.environments()), default=registry.DEFAULT_ENVIRONMENT)
    p.add_argument("--model", default=DEFAULT_MODEL, help="A model name, or policy:<name> for a scripted policy")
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

    p = subcommands.add_parser("compare", help="Compare jobs on the tasks they share; differences are against the first job")
    p.add_argument("job_ids", nargs="+")
    p.set_defaults(handler=command_compare)

    p = subcommands.add_parser("train", help="Train an open-weight model through Tinker, or resume a training run")
    p.add_argument("--resume", metavar="RUN_ID", help="Continue this run from its last finished iteration; only --extend-to and --slots also apply")
    p.add_argument("--extend-to", type=int, metavar="ITERATIONS", help="With --resume: raise the run's number of iterations to this")
    p.add_argument("--name", default="training run")
    p.add_argument("--environment", choices=sorted(registry.environments()), default="lab")
    p.add_argument("--sampler", default=DEFAULT_SAMPLER, help="Tinker base model to train and sample from")
    p.add_argument("--iterations", type=int, default=40)
    p.add_argument("--tasks-per-iteration", type=int, default=32)
    p.add_argument("--group-size", type=int, default=8, help="Rollouts per task")
    p.add_argument("--learning-rate", type=float, help="Default: a reference rate transferred to the sampler's model")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--max-turns", type=int, default=30)
    p.add_argument("--evaluate-every", type=int, default=10, help="Evaluate on held-out tasks after every this many iterations")
    p.add_argument("--evaluation-attempts", type=int, default=8)
    p.add_argument("--backend", choices=[b.value for b in Backend], default=Backend.LOCAL.value,
                   help="modal trains in the cloud and returns at once; local and docker train in this process")
    p.add_argument("--slots", type=int, default=48, help="Rollouts at once, for local and docker backends")
    p.set_defaults(handler=command_train)

    p = subcommands.add_parser("training-run", help="Print a training run's iterations and held-out evaluations")
    p.add_argument("run_id")
    p.set_defaults(handler=command_training_run)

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
