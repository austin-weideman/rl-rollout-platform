# Agent instructions

Read `README.md` first. It explains the environment, the verifier, the platform, and the lease protocol.

## Commands

- Setup: `uv sync`, `cp .env.example .env`, `docker compose up -d --wait`, `uv run rl-rollout-platform build-images`
- Lint: `uv run ruff check`
- Tests: `uv run pytest` (needs the PostgreSQL from `compose.yaml`, or `TEST_DATABASE_URL`)
- Setup with every optional dependency: `uv sync --extra train --extra baselines` (Tinker for training, scikit-learn for the Bayesian optimization baseline)
- Verifier suite: `uv run rl-rollout-platform validate` (add `--backend local` for a fast run without Docker, `--environment lab` for one environment)
- Vendor lab datasets: `uv run python scripts/vendor_datasets.py`
- Migrate: `uv run rl-rollout-platform migrate` (the web service and `run` also migrate on start)
- Run a job: `uv run rl-rollout-platform run --environment helpdesk|lab --tasks all --attempts 4 [--backend docker|local|modal] [--model policy:random]`
- Train: `uv run rl-rollout-platform train ...`, resume with `train --resume <run_id>`, inspect with `training-run <run_id>`
- Compare jobs on shared tasks: `uv run rl-rollout-platform compare <job_id> <job_id>`
- Deploy: `uv run rl-rollout-platform deploy`

## Debugging a job

- `uv run rl-rollout-platform jobs`, then `job <id>` for results by task and failures by criterion and stage.
- `uv run rl-rollout-platform rollout <id>` prints executions, the transcript, and failed criteria.
- `uv run rl-rollout-platform query "<sql>"` runs one read-only query. The tables are `jobs`, `job_tasks`, `rollouts`, `rollout_executions`, `training_runs`, `training_iterations`, and `training_evaluations`.
- Supervisor logs are JSON lines with `job_id`, `rollout_id`, `execution`, and `owner`. In the cloud: `modal app logs rl-rollout-platform`.

## Rules

- Change a grader or a task family only together with `validate`, and keep every scripted case getting its stated grade for its stated reason.
- Platform code in `src/rollout_platform/` reaches environments only through `registry.py`. A new environment implements `Environment` in `environments.py` and adds its packages to `.dockerignore`, `pyproject.toml`, and `cloud/modal_app.py`.
- A new lab dataset is a new entry in `scripts/vendor_datasets.py`. Never edit files in `src/lab_tasks/data/` by hand.
- Put new limits in `src/rollout_platform/limits.py`, and derive timeouts from each other there.
- Schema changes go in a new entry in `MIGRATIONS` in `src/rollout_platform/store.py`, with constraints for every status rule.
