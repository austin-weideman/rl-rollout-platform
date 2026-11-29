"""Grades a final helpdesk state by diffing it against the starting state and the expected end state.

Every field the reference solution changed must match. Every field it left alone must stay unchanged.
"""

from collections import Counter
from dataclasses import asdict, dataclass

from .projection import APPEND_ONLY_TABLES, KEYED_TABLES

VERIFIER_VERSION = "strict-v1"
NO_UNEXPECTED_CHANGES = "no unexpected changes"


@dataclass
class Criterion:
    name: str
    kind: str
    passed: bool
    detail: str = ""


def _keyed_diff(starting: dict, expected: dict, actual: dict) -> tuple[list[Criterion], list[str]]:
    criteria, unexpected = [], []
    for table, (_, columns) in KEYED_TABLES.items():
        starting_rows, expected_rows, actual_rows = starting[table], expected[table], actual[table]
        for row_id in sorted(set(starting_rows) | set(expected_rows) | set(actual_rows)):
            starting_row = starting_rows.get(row_id, {})
            expected_row = expected_rows.get(row_id, {})
            actual_row = actual_rows.get(row_id, {})
            for column in columns:
                starting_value = starting_row.get(column)
                expected_value = expected_row.get(column)
                actual_value = actual_row.get(column)
                if expected_value != starting_value:
                    criteria.append(Criterion(f"{table} {row_id}: {column} = {expected_value!r}", f"{table}.{column}",
                                              actual_value == expected_value, f"found {actual_value!r}"))
                elif actual_value != starting_value:
                    unexpected.append(f"{table} {row_id}: {column} changed from {starting_value!r} to {actual_value!r}")
    return criteria, unexpected


def _append_only_diff(starting: dict, expected: dict, actual: dict) -> tuple[list[Criterion], list[str]]:
    criteria, unexpected = [], []
    for table, columns in APPEND_ONLY_TABLES.items():
        starting_rows = Counter(tuple(r) for r in starting[table])
        actual_rows = Counter(tuple(r) for r in actual[table])
        new_expected = Counter(tuple(r) for r in expected[table]) - starting_rows
        new_actual = actual_rows - starting_rows
        for row in (starting_rows - actual_rows).elements():
            unexpected.append(f"{table}: existing row {dict(zip(columns, row, strict=False))} was removed")
        for row in sorted(new_expected.elements()):
            label = f"{table}: new row {dict(zip(columns, row, strict=False))}"
            found = new_actual[row] > 0
            if found:
                new_actual[row] -= 1
            criteria.append(Criterion(label, f"{table}.new_row", found))
        for row in sorted((+new_actual).elements()):
            unexpected.append(f"{table}: unexpected new row {dict(zip(columns, row, strict=False))}")
    return criteria, unexpected


def _comment_diff(starting: list, actual: list, requirements: list[dict]) -> tuple[list[Criterion], list[str]]:
    criteria, unexpected = [], []
    starting_by_id = {c["id"]: c for c in starting}
    actual_by_id = {c["id"]: c for c in actual}
    for comment_id, c in starting_by_id.items():
        if actual_by_id.get(comment_id) != c:
            unexpected.append(f"comments: existing comment {comment_id} on {c['ticket_id']} was changed or removed")
    new = [c for comment_id, c in actual_by_id.items() if comment_id not in starting_by_id]
    for requirement in requirements:
        kind = "internal note" if requirement["internal"] else "public reply"
        tokens = [t.lower() for t in requirement["must_mention"]]
        label = f"{kind} on {requirement['ticket_id']}" + (f" mentioning {requirement['must_mention']}" if tokens else "")
        found = any(
            c["ticket_id"] == requirement["ticket_id"]
            and c["internal"] == requirement["internal"]
            and all(t in c["body"].lower() for t in tokens)
            for c in new
        )
        criteria.append(Criterion(label, "comments." + kind.replace(" ", "_"), found))
    public_allowed = {r["ticket_id"] for r in requirements if not r["internal"]}
    for c in new:
        if not c["internal"] and c["ticket_id"] not in public_allowed:
            unexpected.append(f"comments: unexpected public reply on {c['ticket_id']}")
    return criteria, unexpected


def grade(answer_key: dict, final_state: dict, check_unexpected_changes: bool = True) -> dict:
    starting, expected = answer_key["starting_state"], answer_key["expected_state"]
    criteria, unexpected = [], []
    for part_criteria, part_unexpected in (
        _keyed_diff(starting["keyed"], expected["keyed"], final_state["keyed"]),
        _append_only_diff(starting["append_only"], expected["append_only"], final_state["append_only"]),
        _comment_diff(starting["comments"], final_state["comments"], answer_key["comment_requirements"]),
    ):
        criteria += part_criteria
        unexpected += part_unexpected
    if check_unexpected_changes:
        criteria.append(Criterion(NO_UNEXPECTED_CHANGES, "no_unexpected_changes", not unexpected, "; ".join(unexpected[:25])))
    passed = sum(c.passed for c in criteria)
    return {
        "verifier": VERIFIER_VERSION if check_unexpected_changes else "naive-v1",
        "task_id": answer_key["task_id"],
        "reward": 1.0 if passed == len(criteria) else 0.0,
        "score": passed / len(criteria),
        "criteria": [asdict(c) for c in criteria],
        "unexpected_changes": unexpected,
    }
