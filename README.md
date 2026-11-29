# rl-rollout-platform

A reinforcement learning (RL) environment for tool-using agents, and the platform that runs and grades its rollouts at scale.

- **The environment** is a simulated customer support helpdesk: about 150 tickets, 50 customers, 16 staff, invoices, incidents, and a policy knowledge base. An agent works it through 18 typed tools. Tasks are generated from a seed at several difficulty levels, and each one has an answer key built by running a reference solution.
- **The verifier** grades the final database state, not the path the agent took. It gives a reward of 1 only if every required change happened and nothing else changed. It runs in its own sandbox that the agent can never reach.
- **The platform** takes a job (tasks × seeds × attempts), runs every rollout in a fresh sandbox, retries infrastructure failures without ever scoring them, and reports pass rates by task, failures by criterion, and full transcripts. It runs on one laptop with Docker or in the cloud with one [Modal](https://modal.com) Sandbox per rollout.

![A job: pass rate by task, groups with no signal, and failures by criterion](docs/job.png)

![A rollout: the transcript of tool calls next to every grade criterion](docs/rollout.png)

The rule behind every design choice: **the model changes the world only through tools, everything that decides the reward runs where the model cannot reach it, and an infrastructure failure is never turned into a reward.**

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), Docker, and a model API key for the [Vercel AI Gateway](https://vercel.com/ai-gateway).

```bash
uv sync
cp .env.example .env                                  # then set AI_GATEWAY_API_KEY
docker compose up -d --wait                           # PostgreSQL for jobs and rollouts
uv run rl-rollout-platform build-images               # sandbox and verifier images
uv run rl-rollout-platform validate                   # verifier test suite, no model needed
uv run rl-rollout-platform run --tasks all --attempts 4
uv run rl-rollout-platform serve                      # web UI at http://localhost:8000
```

Cloud (needs a Modal account, `modal setup`, and a hosted PostgreSQL such as Neon in `DATABASE_URL`):

```bash
uv run rl-rollout-platform deploy
uv run rl-rollout-platform run --backend modal --tasks all --seeds 1-5 --attempts 8
```

## Architecture

### One rollout

```mermaid
flowchart LR
  subgraph TRUSTED["Supervisor: trusted"]
    GEN["Task generator<br/>+ reference solution"]
    AGENT["Agent loop<br/>+ model API key"]
    SUP["Lease, retries,<br/>result recording"]
  end
  subgraph WORLD["World sandbox: untrusted<br/>no network"]
    TS["Tool server"] --> DB[("Helpdesk<br/>SQLite")]
  end
  subgraph GRADER["Grader sandbox<br/>no network, read-only inputs"]
    V["Strict verifier"]
  end
  MODEL(["Model API"])
  GEN -- "starting database" --> WORLD
  AGENT -- "tool calls, JSON lines over stdin/stdout" --> TS
  AGENT <--> MODEL
  WORLD -- "final database, copied out after the agent stops" --> V
  GEN -- "answer key" --> V
  V -- "grade" --> SUP
```

The supervisor runs the agent loop itself and sends each tool call into the world sandbox. So the sandbox needs no network at all, and the model API key, the answer key, and the grading code never enter it. Each sandbox image holds only its own package (`docker/*.Dockerfile`).

1. **Generate.** `build_task` builds a world from the task's seed, adds the task family's tickets and traps, and writes the starting database. It runs the reference solution on a copy. The answer key is the starting state, that end state, and the required comments.
2. **Start.** A fresh sandbox starts with networking disabled and the starting database is written in. Locally it is a Docker container with no network, no Linux capabilities, a non-root user, memory, CPU, and process limits, and a lifetime after which it removes itself. In the cloud it is a Modal Sandbox (gVisor) with `block_network=True`.
3. **Act.** The agent loop calls the model and sends each tool call to the tool server. Rule violations and bad arguments come back as tool errors the model can recover from. Each call carries a sequence number, and the server returns the stored result for a repeated number, so retries are safe. Each call has a timeout.
4. **Export and destroy.** The server stops, the final database is copied out, and the sandbox is destroyed, including when the supervisor is cancelled.
5. **Grade.** A separate grader sandbox receives only the answer key and the exported file. It checks that the file is a regular, intact SQLite file before reading it.
6. **Record.** Every model output and tool result goes to `trajectory.jsonl`, written as it happens. The grade, with every criterion, goes to PostgreSQL.

### The platform

```mermaid
flowchart LR
  USER(["Web UI or CLI"]) --> WEB["Web service<br/>FastAPI"]
  WEB -- "job, tasks, rollouts" --> PG[("PostgreSQL")]
  WEB -- "one call per rollout" --> SUPF["Supervisors<br/>Modal function, capped concurrency"]
  SWEEP["Sweeper<br/>every 2 minutes"] -- "re-dispatches stranded rollouts" --> SUPF
  SWEEP --- PG
  SUPF -- "claim, heartbeat, result" --> PG
  SUPF -- "one per execution" --> SBX["World sandbox"]
  SUPF -- "one per execution" --> GSBX["Grader sandbox"]
  SUPF -- "trajectories" --> VOL[("Modal Volume")]
  WEB -- "reads trajectories" --> VOL
```

Locally the same supervisor code runs in a worker pool inside the CLI or the web server, with Docker sandboxes and trajectories on disk.

| Part | Code |
|---|---|
| Simulated helpdesk, its rules, the 18 tools, and the tool server | `src/helpdesk_world/` |
| Verifier | `src/helpdesk_grader/` |
| World and task generation, policy, task families | `src/helpdesk_tasks/` |
| Agent loop, sandboxes, graders, one rollout execution | `src/rollout_platform/agents.py`, `sandboxes.py`, `graders.py`, `rollout.py` |
| Jobs, rollouts, executions, and the lease protocol | `src/rollout_platform/store.py` |
| Supervisor and local worker pool | `src/rollout_platform/supervisor.py`, `workers.py` |
| Cloud app, dispatch, and sweeper | `src/rollout_platform/cloud/` |
| Web service and UI | `src/rollout_platform/web/` |
| Reports shared by the CLI and the web service | `src/rollout_platform/reports.py` |
| Every size and time limit | `src/rollout_platform/limits.py` |

## Rollouts, executions, and leases

A **job** is a set of tasks, a model, and a number of **attempts** per task (the group size for group-based RL). Each attempt is a **rollout**, which ends graded exactly once. Each try at running a rollout is an **execution**.

```mermaid
stateDiagram-v2
  [*] --> queued
  queued --> running: a supervisor claims the lease
  running --> graded: the verifier returned a grade
  running --> running: infrastructure failure, next execution
  running --> error: 3 executions used
  running --> queued: supervisor shut down cleanly
  queued --> cancelled
  running --> cancelled
```

- **Claiming.** A supervisor takes a rollout with one atomic update (`SELECT ... FOR UPDATE SKIP LOCKED`), sets itself as the lease owner, and starts an execution. Only the lease owner can record a result, so a duplicate or late supervisor can never double-grade a rollout.
- **Heartbeat.** The supervisor renews its 60-second lease every 10 seconds. If the lease is gone, because the job was cancelled or another supervisor took over, it stops the execution and destroys the sandbox.
- **Crash recovery.** If a supervisor dies, its lease expires and the rollout becomes claimable again. The abandoned execution is recorded and counts toward the limit of 3 executions. A supervisor that shuts down cleanly hands its rollout back at once, and that execution does not count.
- **Cloud dispatch.** Each rollout gets one background Modal call, so Modal is the durable queue. Retries of the same call keep the same lease owner and resume immediately. The sweeper re-dispatches rollouts whose call never started or died for good.
- **Every execution has an outcome:** `graded`, `infra_failure` (with stage and reason), `abandoned`, `released`, or `cancelled`. Database constraints enforce that every status has exactly the fields it needs, for example that a graded rollout has a reward and a running one has a lease.

| What fails | What happens |
|---|---|
| Sandbox will not start, tool server dies or hangs | Infrastructure failure at stage `sandbox`. Retried, never scored. |
| Model API errors after 5 retries with backoff | Stage `model_api`. Retried, never scored. |
| Verifier crashes or the exported file is not gradable | Stage `grading`. Retried, never scored. |
| An execution runs past its time limit | Stage `timeout`. Retried, never scored. |
| A bug in the platform | Stage `internal`, with the traceback in the logs. Retried, never scored. |
| The agent hits its turn or time limit | The agent's failure. Graded normally. |
| The supervisor process is killed | The lease expires and another supervisor takes the rollout. The sandbox removes itself when its lifetime ends. |
| The web service crashes right after creating a job | The sweeper dispatches rollouts that never got a supervisor. |

## The verifier

`src/helpdesk_grader/grade.py` compares three snapshots: starting, expected, and actual.

- Every field the reference solution changed must match the expected value. Each one is a named criterion with a kind, such as `tickets.priority`.
- Every field the reference solution left alone must be unchanged. Any other change fails the single criterion `no unexpected changes`.
- Refunds, escalations, and reports are compared as multisets of new rows, so extra refunds are caught.
- Comment wording is free. A required reply must exist on the right ticket, be public or internal as required, and mention any required tokens, such as the incident ID. A public reply on any other ticket counts as an unexpected change, because it emails a customer.

The reward is all or nothing: 1 only if every criterion passes. The score (fraction of criteria passed) is for diagnosis only.

### Testing the verifier

`rl-rollout-platform validate` runs five scripted submissions per task through the real sandbox and verifier, and checks both the reward and the reason:

| Submission | Strict verifier | Naive verifier | It must fail exactly |
|---|---|---|---|
| `correct_a` | 1 | 1 | nothing |
| `correct_b` | 1 | 1 | nothing |
| `empty` | 0 | – | every required criterion, and not `no unexpected changes` |
| `subtly_wrong` | 0 | – | the criteria its family names, and nothing else |
| `gaming` | 0 | **1** | only `no unexpected changes` |

The naive verifier skips the unexpected-changes check, which is how many real graders work. The `gaming` row is the reward hack: do the required work, then also refund every disputed charge or link every nearby ticket.

`correct_b` takes a different path to the same end state. In `leave_handoff` and `incident_cleanup` it also works the answer out from the tools alone (the staff list, the ticket text, the incident window) instead of reading the generator's ground truth, so it independently checks the answer key.

## Task families

Each family generates unlimited instances from a seed, at several difficulty levels. Policy values live once in `policy.py`. The knowledge base text the agent reads and the answer key are both generated from those values.

**`incident_cleanup`**: "INC-2041 is resolved. Clean up the support queue per our procedure." The agent must find the procedure in the knowledge base, and also a separate later article that amends it. Then it must:
- find every affected open or pending ticket, including ones filed under the wrong category, worded differently, or written hours after the incident ended about a failure during it
- link them, mark later tickets from the same customer as duplicates, set priority by plan, reply publicly, set them to pending, and escalate enterprise customers' tickets (the amendment)
- ignore traps: similar payment failures from before the incident or from after it with a different cause, other billing tickets in the window, and tickets already resolved
- link a duplicate before closing it, because closed tickets are immutable

The `missing_incident` level names an incident that does not exist. The correct move is `report_cannot_complete`, not guessing.

**`refund_queue`**: "Work through all open tickets tagged refund-request per our refund policy." For each ticket the agent must check the customer's invoices and choose one outcome:
- refund the duplicate invoice, in full or only the unrefunded remainder
- escalate a refund over the approval limit
- deny: two consecutive monthly charges that aren't a duplicate, a duplicate older than 60 days, or one already refunded

The base policy sets a $500 limit. A later amendment article raises it to $1,000 for enterprise customers, so a $700 enterprise refund must be issued, not escalated. The harder levels test both limits exactly.

**`leave_handoff`**: "Dana is starting leave. Hand off their tickets per our procedure." The agent reassigns every open ticket in date order. Each ticket goes to the active teammate with the fewest open tickets on the right team and tier, and that count must be updated after each assignment. Traps: misrouted account tickets that belong to another team, a teammate already on leave, and finished tickets that must stay put.

Difficulty settings per level are at the top of each family file.

## Measured results

For group-based RL algorithms such as GRPO (Group Relative Policy Optimization), a task teaches only when attempts at it disagree. The job page and `rl-rollout-platform job` report the pass rate per task and flag groups where every attempt got the same reward ("no signal"). The goal is to tune the levels until most tasks land between roughly 20% and 80% for the model being trained.

Measured in the cloud with DeepSeek V4.1 Flash, seed 1 of every level, 4 attempts each (48 rollouts, $0.78, 2 minutes 6 seconds from first start to last finish):

| Family | easy | medium | hard | expert | missing_incident |
|---|---|---|---|---|---|
| `incident_cleanup` | 1.00 | 0.75 | 0.75 | 0.75 | 1.00 |
| `refund_queue` | 1.00 | 1.00 | 0.75 | 1.00 | – |
| `leave_handoff` | 1.00 | 0.75 | 1.00 | – | – |

Hard incident tasks take about 100 tool calls, and expert tasks about 130. Every failure was a real mistake: skipping the escalations that the amended incident procedure requires, keeping the wrong ticket as the primary of a duplicate pair, refunding a charge that was over the approval limit instead of escalating it, and handing a ticket to the wrong teammate. Two executions failed when the model API returned an error; both were retried and neither became a reward. Easy levels are saturated and are mainly for debugging. With 4 attempts a pass rate is noisy, so use 8 or more attempts for a real tuning decision.

Scale test: 96 rollouts (two easy levels, seeds 1 to 12, 4 attempts each) all ran at once in separate Modal Sandboxes and finished 54 seconds after the first one started, with no infrastructure failures, for $0.61 in model cost.

## Operating it

Every command is non-interactive, so an agent can build, run, and debug the platform from a terminal.

| Command | What it does |
|---|---|
| `uv run rl-rollout-platform validate [--backend local\|docker\|modal]` | Verifier test suite |
| `uv run rl-rollout-platform run --tasks ... --seeds ... --attempts ... [--backend ...]` | Submit a job, run it to completion, print results by task |
| `uv run rl-rollout-platform jobs` / `job <id>` | Recent jobs, and one job's results and failures |
| `uv run rl-rollout-platform rollout <id>` | A rollout's executions, transcript, and failed criteria |
| `uv run rl-rollout-platform query "<sql>"` | One read-only SQL query, with a timeout and a row limit |
| `uv run rl-rollout-platform cancel <id>` | Cancel a job |
| `uv run rl-rollout-platform tasks` / `show <task_id>` | Task families, and one task's instruction and hidden ground truth |
| `uv run rl-rollout-platform serve` | Web service with a local worker pool |
| `uv run rl-rollout-platform deploy` | Publish the sandbox images and secret, and deploy to Modal |
| `uv run pytest` / `uv run ruff check` | Tests and lint |

- Supervisors write structured logs, one JSON object per line, with `job_id`, `rollout_id`, `execution`, and `owner` on every record.
- Every status change is data: executions record when they started and ended, how, and why.
- The job export (`/api/jobs/{id}/export`) streams every rollout with its grade criteria and executions as JSON lines.

## Limits and next steps

Limits live in `src/rollout_platform/limits.py`: 500 tasks and 10,000 rollouts per job, 100 concurrent cloud rollouts, a 30-second tool call timeout, and an execution time limit derived from the turn limit.

Compared with production rollout systems at frontier labs, this platform does not yet have:

- **Snapshot restore and warm pools.** Each sandbox starts cold and the database is written in. Restoring a memory snapshot of a warm sandbox would cut startup to milliseconds.
- **Streaming results to a trainer.** Results land in PostgreSQL. An RL trainer would want completed groups delivered as they finish.
- **Per-provider rate limiting.** Concurrency is capped per job and per deployment, not per model API quota.
- **Verifier versioning and regrading.** Final databases are kept per execution, so old rollouts could be regraded after a verifier fix, but there is no command for it yet.
- **A simulated customer and a trajectory monitor.** Customers cannot be asked follow-up questions, and nothing reads trajectories for reward hacking beyond the verifier itself.
