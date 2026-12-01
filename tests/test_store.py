import os
import uuid

import psycopg
import pytest

from rollout_platform import store
from rollout_platform.agents import AgentResult
from rollout_platform.backends import Backend
from rollout_platform.environments import TaskSpec
from rollout_platform.limits import MAX_EXECUTIONS_PER_ROLLOUT
from rollout_platform.outcome import AgentStop, FailureStage, Graded, InfraFailure

SERVER_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://rollouts:rollouts@localhost:5433/rollouts")


@pytest.fixture(autouse=True)
def database(monkeypatch):
    name = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(SERVER_URL, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    monkeypatch.setenv("DATABASE_URL", SERVER_URL.rsplit("/", 1)[0] + f"/{name}")
    monkeypatch.setattr(store, "_pool", None)
    store.migrate()
    yield
    store._get_pool().close()
    with psycopg.connect(SERVER_URL, autocommit=True) as admin:
        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def one_rollout() -> str:
    task = store.NewTask(TaskSpec("helpdesk", "refund_queue", "easy", 1), "instruction")
    _, (rollout_id,) = store.create_job("test", Backend.LOCAL, "model", 1, 10, [task])
    return rollout_id


def expire_lease(rollout_id: str) -> None:
    with store.connect() as c:
        c.execute("UPDATE rollouts SET lease_expires_at = now() - interval '1 second' WHERE id = %s", (rollout_id,))


def rollout(rollout_id: str) -> dict:
    return store.rows("SELECT * FROM rollouts WHERE id = %s", rollout_id)[0]


def execution_outcomes(rollout_id: str) -> list[str | None]:
    return [r["outcome"] for r in store.rows("SELECT outcome FROM rollout_executions WHERE rollout_id = %s ORDER BY number", rollout_id)]


def test_a_held_lease_blocks_other_supervisors_until_it_expires():
    rollout_id = one_rollout()
    first = store.claim("a")
    assert first.execution == 1
    assert store.claim("b") is None
    expire_lease(rollout_id)
    second = store.claim("b")
    assert second.execution == 2
    assert execution_outcomes(rollout_id) == ["abandoned", None]
    assert not store.renew_lease(first, "a")
    assert not store.record_graded(first, "a", Graded(1.0, 1.0, AgentStop.FINISHED), AgentResult(AgentStop.FINISHED, 1, 1), {"criteria": []})
    assert rollout(rollout_id)["status"] == "running"


def test_infrastructure_failures_retry_then_end_in_error():
    rollout_id = one_rollout()
    claim = store.claim("a")
    for execution in range(1, MAX_EXECUTIONS_PER_ROLLOUT + 1):
        assert claim.execution == execution
        retry = store.record_infra_failure(claim, "a", InfraFailure(FailureStage.SANDBOX, f"boom {execution}"))
        assert retry == (execution < MAX_EXECUTIONS_PER_ROLLOUT)
        claim = store.claim("a", rollout_id=rollout_id)
    assert claim is None
    final = rollout(rollout_id)
    assert final["status"] == "error"
    assert f"boom {MAX_EXECUTIONS_PER_ROLLOUT}" in final["error"]
    assert execution_outcomes(rollout_id) == ["infra_failure"] * MAX_EXECUTIONS_PER_ROLLOUT


def test_crashed_supervisors_count_toward_the_execution_limit():
    rollout_id = one_rollout()
    for n in range(MAX_EXECUTIONS_PER_ROLLOUT):
        assert store.claim(f"crashed-{n}") is not None
        expire_lease(rollout_id)
    assert store.claim("next") is None
    assert rollout(rollout_id)["status"] == "error"


def test_cancel_takes_the_lease_and_discards_a_late_result():
    rollout_id = one_rollout()
    claim = store.claim("a")
    assert store.cancel_job(claim.job_id) == 1
    assert not store.renew_lease(claim, "a")
    assert not store.record_graded(claim, "a", Graded(1.0, 1.0, AgentStop.FINISHED), AgentResult(AgentStop.FINISHED, 1, 1), {"criteria": []})
    assert rollout(rollout_id)["status"] == "cancelled"
    assert execution_outcomes(rollout_id) == ["cancelled"]
    assert store.claim("b") is None


def test_released_executions_do_not_use_up_the_limit_and_grading_finishes_the_rollout():
    rollout_id = one_rollout()
    for n in range(MAX_EXECUTIONS_PER_ROLLOUT):
        store.release(store.claim(f"shut-down-{n}"), f"shut-down-{n}")
    claim = store.claim("b")
    assert claim.execution == MAX_EXECUTIONS_PER_ROLLOUT + 1
    criteria = [{"name": "x", "kind": "k", "passed": True, "detail": ""}]
    assert store.record_graded(claim, "b", Graded(1.0, 1.0, AgentStop.FINISHED), AgentResult(AgentStop.FINISHED, 3, 7), {"criteria": criteria})
    final = rollout(rollout_id)
    assert (final["status"], final["reward"], final["tool_calls"], final["lease_owner"]) == ("graded", 1.0, 7, None)
    assert execution_outcomes(rollout_id) == ["released"] * MAX_EXECUTIONS_PER_ROLLOUT + ["graded"]
    assert store.job_is_finished(claim.job_id)


def test_a_claim_for_one_rollout_waits_for_a_lock_instead_of_skipping_it():
    import threading

    rollout_id = one_rollout()
    locked, release = threading.Event(), threading.Event()

    def hold_row_lock():
        with store.connect() as c, c.transaction():
            c.execute("UPDATE rollouts SET dispatched_at = now() WHERE id = %s", (rollout_id,))
            locked.set()
            release.wait(10)

    holder = threading.Thread(target=hold_row_lock)
    holder.start()
    locked.wait(10)
    assert store.claim("any") is None
    threading.Timer(0.5, release.set).start()
    assert store.claim("named", rollout_id=rollout_id).execution == 1
    holder.join()
