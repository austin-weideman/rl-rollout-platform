"""Builds one experiment campaign: which recipes exist, how they are presented, what the agent is shown, and the answer key."""

import json
import random
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from math import ceil, prod

from lab_world.server import recipe_key
from rollout_platform.environments import Task, TaskSpec

from . import synthetic
from .datasets import Dataset, Direction, Origin, Recipe, Role, load_dataset
from .prompt import INSTRUCTION, system_prompt
from .scoring import expected_random_reward, true_scores, true_values

BUDGET = 20
TOP_FRACTION = 0.05
MIN_SLICE_RECIPES = 48
MIN_OPTIONS_TO_SLICE = 4


class Level(Enum):
    NAMED = "named"
    HIDDEN = "hidden"
    SCRAMBLED = "scrambled"
    """Visible names, but every result shown to the agent is another recipe's result. Scoring still uses true values."""


HIDES_NAMES = {Level.NAMED: False, Level.HIDDEN: True, Level.SCRAMBLED: False}
SCRAMBLES_FEEDBACK = {Level.NAMED: False, Level.HIDDEN: False, Level.SCRAMBLED: True}


@dataclass(frozen=True)
class LabHidden:
    dataset_key: str
    origin: Origin
    budget: int
    direction: Direction
    parameters: tuple[dict, ...]
    """The variables exactly as the agent sees them: name, label, options."""
    candidates: tuple[str, ...]
    best_key: str
    worst_key: str
    best_value: float
    random_expected_reward: float

    def params_of(self, key: str) -> dict:
        indices = [int(i) for i in key.split(",")]
        return {p["name"]: p["options"][i] for p, i in zip(self.parameters, indices, strict=True)}


def _slice(dataset: Dataset, rng: random.Random) -> list[list[int]]:
    """Kept option indices per parameter. Training datasets lose a random part of one parameter's options."""
    kept = [list(range(len(p.options))) for p in dataset.parameters]
    sliceable = [i for i, p in enumerate(dataset.parameters) if len(p.options) >= MIN_OPTIONS_TO_SLICE]
    if dataset.role is Role.TEST or dataset.origin is Origin.GENERATED or not sliceable:
        return kept
    chosen = rng.choice(sliceable)
    total = len(dataset.parameters[chosen].options)
    size = rng.randint(ceil(total / 2), total - 1)
    if prod(len(k) for k in kept) // total * size >= MIN_SLICE_RECIPES:
        kept[chosen] = sorted(rng.sample(range(total), size))
    return kept


def _presented(dataset: Dataset, kept: list[list[int]], hide_names: bool, rng: random.Random) -> tuple[list[dict], list[list[int]]]:
    """The variables as shown to the agent, and for each one the dataset option index behind each shown option."""
    order = list(range(len(dataset.parameters)))
    option_order = [list(k) for k in kept]
    if hide_names:
        rng.shuffle(order)
        for indices in option_order:
            rng.shuffle(indices)
    parameters, behind = [], []
    for position, source in enumerate(order):
        parameter = dataset.parameters[source]
        if hide_names:
            parameters.append({"name": f"x{position + 1}", "label": "",
                               "options": [f"option_{n + 1}" for n in range(len(option_order[source]))]})
        else:
            parameters.append({"name": parameter.name, "label": parameter.label,
                               "options": [parameter.options[i] for i in option_order[source]]})
        behind.append(option_order[source])
    return parameters, [order, behind]


def _source_recipe(shown: tuple[int, ...], order: list[int], behind: list[list[int]]) -> Recipe:
    recipe = [0] * len(order)
    for position, source in enumerate(order):
        recipe[source] = behind[position][shown[position]]
    return tuple(recipe)


def _dataset(spec: TaskSpec) -> Dataset:
    return synthetic.generate(spec.seed, BUDGET) if spec.family == synthetic.FAMILY else load_dataset(spec.family)


@lru_cache(maxsize=256)
def build_task(spec: TaskSpec) -> Task:
    level, dataset, rng = Level(spec.level), _dataset(spec), random.Random(spec.task_id)
    kept = _slice(dataset, rng)
    parameters, (order, behind) = _presented(dataset, kept, HIDES_NAMES[level], rng)
    shown_recipes = [tuple(indices) for indices in _grid(len(options) for options in behind)]
    source = {recipe_key(shown): _source_recipe(shown, order, behind) for shown in shown_recipes}
    values = true_values({key: dataset.recipes[recipe] for key, recipe in source.items()})
    scores = true_scores(values, dataset.objective.direction)
    keys = list(source)
    feedback = dict(zip(keys, rng.sample(keys, len(keys)), strict=True)) if SCRAMBLES_FEEDBACK[level] else {key: key for key in keys}
    state = {
        "budget": BUDGET,
        "parameters": [{"name": p["name"], "options": p["options"]} for p in parameters],
        "shown": {key: list(dataset.recipes[source[feedback[key]]]) for key in keys},
        "noise_seed": rng.getrandbits(32),
        "experiments": [],
    }
    ranked = sorted(keys, key=scores.__getitem__, reverse=True)
    answer_key = {
        "task_id": spec.task_id,
        "budget": BUDGET,
        "scores": scores,
        "values": values,
        "top_score": scores[ranked[max(0, ceil(TOP_FRACTION * len(ranked)) - 1)]],
    }
    hide = HIDES_NAMES[level]
    prompt = system_prompt(None if hide else dataset.description, "the response" if hide else dataset.objective.label,
                           "" if hide else dataset.objective.unit, dataset.objective.direction, parameters, BUDGET)
    hidden = LabHidden(dataset.key, dataset.origin, BUDGET, dataset.objective.direction, tuple(parameters), tuple(keys),
                       ranked[0], ranked[-1], values[ranked[0]], expected_random_reward(list(scores.values()), BUDGET))
    return Task(spec, prompt, INSTRUCTION, json.dumps(state).encode(), answer_key, hidden)


def _grid(sizes) -> list[list[int]]:
    recipes: list[list[int]] = [[]]
    for size in sizes:
        recipes = [recipe + [index] for recipe in recipes for index in range(size)]
    return recipes
