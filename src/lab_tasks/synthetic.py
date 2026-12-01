"""Generated practice datasets: a parameter grid with main effects, pairwise interactions, and sometimes a dead option or noise."""

import random
from itertools import product
from math import exp, prod
from statistics import fmean, pstdev

from .datasets import Dataset, Direction, Objective, Origin, Parameter, Role
from .scoring import expected_best_of_random, true_scores, true_values

FAMILY = "synthetic"
MIN_RECIPES, MAX_RECIPES = 60, 3000
RANDOM_AFTER_BUDGET_RANGE = (0.45, 0.80)
"""Accepted range for the expected best score of `difficulty_budget` random picks. The real lab datasets span 0.71 to 0.93;
this range sits lower so that an untrained model rarely scores near the ceiling."""
MAX_ATTEMPTS = 500


def _grid_shape(rng: random.Random) -> list[int]:
    while True:
        shape = [rng.randint(2, 12) for _ in range(rng.randint(3, 5))]
        if MIN_RECIPES <= prod(shape) <= MAX_RECIPES:
            return shape


def _candidate(rng: random.Random, seed: int) -> Dataset:
    shape = _grid_shape(rng)
    scales = [rng.uniform(0.3, 1.5) for _ in shape]
    main = [[rng.gauss(0, scale) for _ in range(levels)] for levels, scale in zip(shape, scales, strict=True)]
    pairs = [tuple(rng.sample(range(len(shape)), 2)) for _ in range(rng.randint(1, 4))]
    interactions = {pair: [[rng.gauss(0, 1.0) for _ in range(shape[pair[1]])] for _ in range(shape[pair[0]])] for pair in pairs}
    dead = (rng.randrange(len(shape)), 0) if rng.random() < 0.5 else None
    recipes = list(product(*(range(levels) for levels in shape)))
    raw = {r: sum(main[i][level] for i, level in enumerate(r)) + sum(table[r[a]][r[b]] for (a, b), table in interactions.items())
           for r in recipes}
    mean, spread = fmean(raw.values()), pstdev(raw.values()) or 1.0
    steepness, offset = rng.uniform(1.0, 2.5), rng.uniform(0.3, 1.5)
    noise = rng.uniform(2.0, 8.0) if rng.random() < 0.3 else 0.0

    def response(recipe: tuple[int, ...]) -> float:
        value = 100 / (1 + exp(-steepness * ((raw[recipe] - mean) / spread - offset)))
        return value * 0.05 if dead is not None and recipe[dead[0]] == dead[1] else value

    def measurements(recipe: tuple[int, ...]) -> tuple[float, ...]:
        value = response(recipe)
        if not noise:
            return (round(value, 2),)
        return tuple(round(min(100.0, max(0.0, rng.gauss(value, noise))), 2) for _ in range(3))

    return Dataset(
        key=f"{FAMILY}_{seed}", role=Role.TRAIN, origin=Origin.GENERATED, description="A generated response surface.",
        objective=Objective("the response", "", Direction.MAXIMIZE),
        parameters=tuple(Parameter(f"p{i + 1}", f"variable {i + 1}", tuple(range(1, levels + 1))) for i, levels in enumerate(shape)),
        recipes={recipe: measurements(recipe) for recipe in recipes},
    )


def generate(seed: int, difficulty_budget: int) -> Dataset:
    """A dataset where random picking leaves room to improve, drawn deterministically from the seed."""
    rng = random.Random(f"{FAMILY}:{seed}")
    low, high = RANDOM_AFTER_BUDGET_RANGE
    for _ in range(MAX_ATTEMPTS):
        dataset = _candidate(rng, seed)
        values = true_values(dataset.recipes)
        if len(set(values.values())) > 1:
            scores = list(true_scores(values, dataset.objective.direction).values())
            if low <= expected_best_of_random(scores, difficulty_budget) <= high:
                return dataset
    raise RuntimeError(f"no generated dataset for seed {seed} met the difficulty range in {MAX_ATTEMPTS} attempts")
