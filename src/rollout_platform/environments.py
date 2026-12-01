"""What an environment provides to the platform: tasks, a tool server, a grader, and scripted submissions that test the grader.

The platform never imports an environment's code directly. It reaches every environment through `registry.py`.
"""

import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

ToolCaller = Callable[[str, dict], dict]


class ScriptedActionFailed(Exception):
    pass


class ImageRole(Enum):
    WORLD = "world"
    GRADER = "grader"


@dataclass(frozen=True)
class TaskSpec:
    environment: str
    family: str
    level: str
    seed: int

    @property
    def task_id(self) -> str:
        return f"{self.family}-{self.level}-s{self.seed}"


@dataclass(frozen=True)
class Task:
    spec: TaskSpec
    system_prompt: str
    instruction: str
    starting_state: bytes
    answer_key: dict
    hidden: Any
    """Ground truth for `show`, scripted cases, and scripted policies. Never sent to a model or into the world sandbox."""


@dataclass(frozen=True)
class ScriptedCase:
    """A fixed submission and the grade it must get. `problems` returns what is wrong with the grade, if anything."""

    name: str
    script: Callable[[ToolCaller], None]
    expected: str
    problems: Callable[[dict, dict | None], list[str]]
    alternate_grader_flags: tuple[str, ...] | None = None


ScriptedPolicy = Callable[[Task, ToolCaller], None]


class Environment(ABC):
    name: str
    world_module: str
    """Run as `python -m <world_module> --state <path>`: the tool server. The state file is exported when the agent stops."""
    grader_module: str
    """Run as `python -m <grader_module> --answer-key <path> --final-state <path>`: prints one JSON grade."""

    @property
    @abstractmethod
    def families(self) -> dict[str, tuple[str, ...]]:
        """Task family name to its levels. Family names are unique across all environments."""

    @abstractmethod
    def build_task(self, spec: TaskSpec) -> Task: ...

    @abstractmethod
    def scripted_cases(self, task: Task) -> list[ScriptedCase]: ...

    @abstractmethod
    def describe_hidden(self, task: Task) -> str: ...

    @property
    def scripted_policies(self) -> dict[str, ScriptedPolicy]:
        """Non-model policies that act through the same tools, such as statistical baselines."""
        return {}

    def training_task_specs(self, rng: random.Random, count: int) -> list[TaskSpec]:
        """Distinct tasks to train on, drawn with `rng`. Never a task from `held_out_task_specs`."""
        raise NotImplementedError(f"{self.name} does not define training tasks")

    def held_out_task_specs(self) -> list[TaskSpec]:
        """The fixed tasks a trained model is evaluated on. No training task shares their data."""
        raise NotImplementedError(f"{self.name} does not define held-out tasks")

    def reference_rewards(self, task: Task) -> dict[str, float]:
        """Named rewards known without running anything, such as the exact expectation of a random policy."""
        return {}

    def package(self, role: ImageRole) -> str:
        module = {ImageRole.WORLD: self.world_module, ImageRole.GRADER: self.grader_module}[role]
        return module.split(".")[0]

    def docker_image(self, role: ImageRole) -> str:
        return f"rl-rollout-platform-{self.name}-{role.value}:latest"

    def modal_image(self, role: ImageRole) -> str:
        return f"rl-rollout-platform-{self.name}-{role.value}"
