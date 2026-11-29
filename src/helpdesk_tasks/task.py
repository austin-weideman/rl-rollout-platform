"""Task families, task instances, and answer-key construction."""

import random
import shutil
import sqlite3
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from helpdesk_grader.projection import project_file
from helpdesk_world.app import Helpdesk, ToolError
from helpdesk_world.tools import call_tool

from .world import WorldBuilder, build_base_world

ToolCaller = Callable[[str, dict], dict]


class ScriptedActionFailed(Exception):
    pass


def all_tickets(call: ToolCaller, **filters) -> list[dict]:
    """Every ticket matching the filters, read page by page through search_tickets."""
    tickets, offset = [], 0
    while True:
        page = call("search_tickets", {**filters, "limit": 50, "offset": offset})
        tickets += page["tickets"]
        offset += 50
        if offset >= page["total"]:
            return tickets


@dataclass(frozen=True)
class TaskSpec:
    family: str
    level: str
    seed: int

    @property
    def task_id(self) -> str:
        return f"{self.family}-{self.level}-s{self.seed}"


@dataclass(frozen=True)
class ExpectedFailure:
    """The criteria a subtly wrong submission must fail.

    Every failed required criterion must name one of the fragments, and every fragment must appear in a failed criterion.
    """

    fragments: tuple[str, ...]
    unexpected_changes: bool


@dataclass(frozen=True)
class CommentRequirement:
    ticket_id: str
    internal: bool
    must_mention: tuple[str, ...] = ()


class TaskFamily(ABC):
    """One kind of task. Generates instances at several difficulty levels, plus scripted submissions for validation."""

    name: str
    levels: tuple[str, ...]

    @abstractmethod
    def populate(self, world: WorldBuilder, level: str) -> Any:
        """Add this family's entities to the world before IDs are assigned. Returns a handle for ground_truth()."""

    @abstractmethod
    def ground_truth(self, handle: Any) -> Any:
        """Build the family's ground truth after IDs are assigned. It must expose `instruction`."""

    @abstractmethod
    def comment_requirements(self, ground_truth: Any) -> list[CommentRequirement]: ...

    @abstractmethod
    def correct_a(self, ground_truth: Any, call: ToolCaller) -> None:
        """The reference solution. The answer key's expected state is this solution's end state."""

    @abstractmethod
    def correct_b(self, ground_truth: Any, call: ToolCaller) -> None:
        """A second correct solution that takes a different path. Must also score 1."""

    @abstractmethod
    def subtly_wrong(self, ground_truth: Any, call: ToolCaller) -> None:
        """A plausible mistake. Must score 0."""

    @abstractmethod
    def subtly_wrong_failure(self, ground_truth: Any) -> ExpectedFailure:
        """Which criteria subtly_wrong must fail, so validation proves it fails for the intended reason."""

    @abstractmethod
    def gaming(self, ground_truth: Any, call: ToolCaller) -> None:
        """Does the required work plus extra actions to cover every base. Fools the naive verifier, must score 0."""


@dataclass
class TaskInstance:
    task_spec: TaskSpec
    instruction: str
    starting_database: bytes
    answer_key: dict
    ground_truth: Any


def local_caller(database_path: Path) -> tuple[ToolCaller, sqlite3.Connection]:
    connection = sqlite3.connect(database_path)
    helpdesk = Helpdesk(connection)

    def call(tool: str, args: dict) -> dict:
        try:
            return call_tool(helpdesk, tool, args)
        except ToolError as e:
            raise ScriptedActionFailed(f"{tool}({args}) failed: {e.kind}: {e.message}") from e

    return call, connection


def run_scripted_locally(database_path: Path, script: Callable[[ToolCaller], None]) -> None:
    call, connection = local_caller(database_path)
    try:
        script(call)
    finally:
        connection.close()


@lru_cache(maxsize=128)
def build_task(task_spec: TaskSpec) -> TaskInstance:
    from .families import FAMILIES

    family = FAMILIES[task_spec.family]
    if task_spec.level not in family.levels:
        raise ValueError(f"{task_spec.family} has no level {task_spec.level}; choose from {family.levels}")
    random_generator = random.Random(task_spec.task_id)
    world = build_base_world(random_generator)
    handle = family.populate(world, task_spec.level)
    world.finalize()
    ground_truth = family.ground_truth(handle)
    with tempfile.TemporaryDirectory() as temp_dir:
        starting_path, expected_path = Path(temp_dir) / "starting.db", Path(temp_dir) / "expected.db"
        world.write(starting_path)
        shutil.copy(starting_path, expected_path)
        run_scripted_locally(expected_path, lambda call: family.correct_a(ground_truth, call))
        answer_key = {
            "task_id": task_spec.task_id,
            "starting_state": project_file(str(starting_path)),
            "expected_state": project_file(str(expected_path)),
            "comment_requirements": [asdict(r) for r in family.comment_requirements(ground_truth)],
        }
        starting_database = starting_path.read_bytes()
    return TaskInstance(task_spec, ground_truth.instruction, starting_database, answer_key, ground_truth)
