"""Every size and time limit in the platform. Timeouts are derived so each inner limit always fires before the outer one."""

MAX_TASKS_PER_JOB = 500
MAX_ATTEMPTS_PER_TASK = 64
MAX_ROLLOUTS_PER_JOB = 10_000

DEFAULT_MAX_TURNS = 80
MAX_TURNS_LIMIT = 300
AGENT_SECONDS_PER_TURN = 15

TOOL_CALL_TIMEOUT_S = 30
MAX_TOOL_RESULT_CHARS = 20_000
SANDBOX_SETUP_AND_GRADING_S = 300

MAX_EXECUTIONS_PER_ROLLOUT = 3
LEASE_TTL_S = 60
HEARTBEAT_INTERVAL_S = 10

MAX_CONCURRENT_CLOUD_ROLLOUTS = 100
CLOUD_ROLLOUTS_PER_CONTAINER = 20


def agent_time_limit_s(max_turns: int) -> int:
    return max_turns * AGENT_SECONDS_PER_TURN


def execution_timeout_s(max_turns: int) -> int:
    return agent_time_limit_s(max_turns) + SANDBOX_SETUP_AND_GRADING_S


SUPERVISOR_TIMEOUT_S = MAX_EXECUTIONS_PER_ROLLOUT * execution_timeout_s(MAX_TURNS_LIMIT) + 600
