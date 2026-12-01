"""True scores for a dataset's recipes, and what uniform random picking achieves on them."""

from math import comb
from statistics import fmean

from lab_grader.grade import reward_of

from .datasets import Direction, Recipe


def true_values(recipes: dict[Recipe, tuple[float, ...]]) -> dict[Recipe, float]:
    return {recipe: fmean(values) for recipe, values in recipes.items()}


def true_scores(values: dict[Recipe, float], direction: Direction) -> dict[Recipe, float]:
    """0 for the worst recipe and 1 for the best, whichever direction the objective runs."""
    low, high = min(values.values()), max(values.values())
    if high == low:
        raise ValueError("every recipe has the same value, so there is nothing to optimize")
    if direction is Direction.MAXIMIZE:
        return {recipe: (value - low) / (high - low) for recipe, value in values.items()}
    return {recipe: (high - value) / (high - low) for recipe, value in values.items()}


def expected_best_of_random(scores: list[float], picks: int) -> float:
    """The expected best score among `picks` distinct recipes chosen uniformly at random."""
    ordered, total = sorted(scores), comb(len(scores), picks)
    return sum(score * comb(rank, picks - 1) for rank, score in enumerate(ordered)) / total


def expected_random_reward(scores: list[float], budget: int) -> float:
    return fmean(expected_best_of_random(scores, picks) for picks in range(1, budget + 1))


__all__ = ["expected_best_of_random", "expected_random_reward", "reward_of", "true_scores", "true_values"]
