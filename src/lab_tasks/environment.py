"""The lab as a platform environment: experiment campaigns on real and generated datasets, and the checks on its grader."""

import random

from lab_grader.grade import FOUND_TOP, RAN_ANY, USED_BUDGET
from lab_world.server import TOOL_NAME
from rollout_platform.environments import Environment, ScriptedActionFailed, ScriptedCase, ScriptedPolicy, Task, TaskSpec, ToolCaller

from . import synthetic
from .baselines import POLICIES
from .datasets import Role, dataset_keys, load_dataset
from .task import LabHidden, Level, build_task

NAME = "lab"
GENERATED_SHARE_OF_TRAINING = 0.75
MAX_TRAINING_SEED = 2_000_000_000
HELD_OUT_SEEDS = (1,)
NO_SIGNAL_FOR_TRAINING = {("suzuki_doyle", Level.HIDDEN.value)}
"""Tasks where an untrained Inkling 2 Mini's rollouts all score nearly the same, so a group teaches nothing."""
TOLERANCE = 1e-9
LEVELS_BY_ROLE = {Role.TEST: (Level.NAMED, Level.HIDDEN, Level.SCRAMBLED), Role.TRAIN: (Level.NAMED, Level.HIDDEN)}


def _must_fail(call: ToolCaller, args: dict, why: str) -> None:
    try:
        call(TOOL_NAME, args)
    except ScriptedActionFailed:
        return
    raise AssertionError(f"the tool accepted a call it must refuse: {why}")


def _run(hidden: LabHidden, call: ToolCaller, key: str) -> None:
    call(TOOL_NAME, {"params": hidden.params_of(key), "predicted_value": 0})


def _case(name: str, script, reward: float, experiments: int, failed: set[str]) -> ScriptedCase:
    def problems(grade: dict, alternate: dict | None) -> list[str]:
        reasons = []
        if abs(grade["reward"] - reward) > TOLERANCE:
            reasons.append(f"reward {grade['reward']}, expected {reward}")
        if grade["experiments"] != experiments:
            reasons.append(f"{grade['experiments']} experiments counted, expected {experiments}")
        actually_failed = {c["name"] for c in grade["criteria"] if not c["passed"]}
        if actually_failed != failed:
            reasons.append(f"failed criteria {sorted(actually_failed)}, expected {sorted(failed)}")
        return reasons

    return ScriptedCase(name, script, f"{reward:.2f}", problems)


def _cases(hidden: LabHidden) -> list[ScriptedCase]:
    budget, best, worst = hidden.budget, hidden.best_key, hidden.worst_key
    first_parameter = hidden.parameters[0]["name"]

    def best_first(call: ToolCaller) -> None:
        _run(hidden, call, best)

    def best_last(call: ToolCaller) -> None:
        for _ in range(budget - 1):
            _run(hidden, call, worst)
        _run(hidden, call, best)

    def empty(call: ToolCaller) -> None:
        pass

    def over_budget(call: ToolCaller) -> None:
        for _ in range(budget):
            _run(hidden, call, worst)
        _must_fail(call, {"params": hidden.params_of(best), "predicted_value": 0}, "an experiment past the budget")

    def invalid_calls(call: ToolCaller) -> None:
        _must_fail(call, {"params": {**hidden.params_of(best), first_parameter: "not an option"}, "predicted_value": 0}, "an unknown option")
        _must_fail(call, {"params": hidden.params_of(best)}, "a missing prediction")
        _must_fail(call, {"params": {first_parameter: hidden.params_of(best)[first_parameter]}, "predicted_value": 0}, "missing variables")
        _run(hidden, call, worst)

    return [
        _case("best_first", best_first, 1.0, 1, {USED_BUDGET}),
        _case("best_last", best_last, 1 / budget, budget, set()),
        _case("empty", empty, 0.0, 0, {RAN_ANY, USED_BUDGET, FOUND_TOP}),
        _case("over_budget", over_budget, 0.0, budget, {FOUND_TOP}),
        _case("invalid_calls", invalid_calls, 0.0, 1, {USED_BUDGET, FOUND_TOP}),
    ]


class LabEnvironment(Environment):
    name = NAME
    world_module = "lab_world.server"
    grader_module = "lab_grader"

    @property
    def families(self) -> dict[str, tuple[str, ...]]:
        families = {key: tuple(level.value for level in LEVELS_BY_ROLE[load_dataset(key).role]) for key in dataset_keys()}
        return {**families, synthetic.FAMILY: (Level.HIDDEN.value,)}

    def build_task(self, spec: TaskSpec) -> Task:
        return build_task(spec)

    def scripted_cases(self, task: Task) -> list[ScriptedCase]:
        return _cases(task.hidden)

    def describe_hidden(self, task: Task) -> str:
        hidden: LabHidden = task.hidden
        return (f"dataset {hidden.dataset_key} ({hidden.origin.value}), {len(hidden.candidates)} recipes, budget {hidden.budget}\n"
                f"  best recipe: {hidden.params_of(hidden.best_key)} with true value {hidden.best_value:.2f}\n"
                f"  expected reward of uniform random picking: {hidden.random_expected_reward:.3f}")

    def training_task_specs(self, rng: random.Random, count: int) -> list[TaskSpec]:
        """Mostly generated problems with hidden names, the rest random slices of the real training datasets."""
        real = [(key, level) for key, levels in self.families.items()
                if key != synthetic.FAMILY and load_dataset(key).role is Role.TRAIN for level in levels
                if (key, level) not in NO_SIGNAL_FOR_TRAINING]
        specs: dict[TaskSpec, None] = {}
        while len(specs) < count:
            if rng.random() < GENERATED_SHARE_OF_TRAINING:
                family, level = synthetic.FAMILY, Level.HIDDEN.value
            else:
                family, level = rng.choice(real)
            specs[TaskSpec(NAME, family, level, rng.randint(1, MAX_TRAINING_SEED))] = None
        return list(specs)

    def held_out_task_specs(self) -> list[TaskSpec]:
        return [TaskSpec(NAME, key, level, seed) for key, levels in self.families.items()
                if key != synthetic.FAMILY and load_dataset(key).role is Role.TEST for level in levels for seed in HELD_OUT_SEEDS]

    def reference_rewards(self, task: Task) -> dict[str, float]:
        return {"random": task.hidden.random_expected_reward}

    @property
    def scripted_policies(self) -> dict[str, ScriptedPolicy]:
        return POLICIES
