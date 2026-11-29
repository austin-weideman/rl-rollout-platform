# Agent instructions

Read `README.md` first. It explains the environment, the verifier, the platform, and the lease protocol.

## Commands

- Setup: `uv sync`, `cp .env.example .env`, `docker compose up -d --wait`, `uv run rl-rollout-platform build-images`
- Lint: `uv run ruff check`
- Tests: `uv run pytest` (needs the PostgreSQL from `compose.yaml`, or `TEST_DATABASE_URL`)
- Verifier suite: `uv run rl-rollout-platform validate` (add `--backend local` for a fast run without Docker)
- Migrate: `uv run rl-rollout-platform migrate` (the web service and `run` also migrate on start)
- Run a job: `uv run rl-rollout-platform run --tasks all --attempts 4 [--backend docker|local|modal]`
- Deploy: `uv run rl-rollout-platform deploy`

## Debugging a job

- `uv run rl-rollout-platform jobs`, then `job <id>` for results by task and failures by criterion and stage.
- `uv run rl-rollout-platform rollout <id>` prints executions, the transcript, and failed criteria.
- `uv run rl-rollout-platform query "<sql>"` runs one read-only query. The tables are `jobs`, `job_tasks`, `rollouts`, and `rollout_executions`.
- Supervisor logs are JSON lines with `job_id`, `rollout_id`, `execution`, and `owner`. In the cloud: `modal app logs rl-rollout-platform`.

## Rules

- Change the verifier or a task family only together with `validate`, and keep every scripted submission failing for its stated reason.
- Put new limits in `src/rollout_platform/limits.py`, and derive timeouts from each other there.
- Schema changes go in a new entry in `MIGRATIONS` in `src/rollout_platform/store.py`, with constraints for every status rule.
