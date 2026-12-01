"""Scores a campaign from the experiments it ran, using only the true measured values in the answer key.

Every recipe has a true score between 0 (the worst recipe) and 1 (the best). The reward is the area under the
best-score-so-far curve over the whole budget, so finding good recipes early is worth more than finding them late.
"""

RAN_ANY = "ran at least one experiment"
USED_BUDGET = "used the full budget"
FOUND_TOP = "found a top recipe"


def best_so_far_curve(scores: list[float], budget: int) -> list[float]:
    """The best score after each of `budget` experiments. Unused experiments keep the last best; no experiments means 0."""
    curve, best = [], 0.0
    for step in range(budget):
        if step < len(scores):
            best = max(best, scores[step])
        curve.append(best)
    return curve


def reward_of(scores: list[float], budget: int) -> float:
    return sum(best_so_far_curve(scores, budget)) / budget


def _criterion(name: str, kind: str, passed: bool, detail: str) -> dict:
    return {"name": name, "kind": kind, "passed": passed, "detail": detail}


def grade(answer_key: dict, experiments: list[dict]) -> dict:
    budget, true_scores = answer_key["budget"], answer_key["scores"]
    scores = [true_scores[e["key"]] for e in experiments]
    curve = best_so_far_curve(scores, budget)
    errors = [abs(e["predicted"] - answer_key["values"][e["key"]]) for e in experiments]
    return {
        "reward": sum(curve) / budget,
        "score": curve[-1],
        "criteria": [
            _criterion(RAN_ANY, "experiments.any", bool(experiments), f"{len(experiments)} experiments"),
            _criterion(USED_BUDGET, "experiments.budget", len(experiments) == budget, f"{len(experiments)} of {budget} experiments"),
            _criterion(FOUND_TOP, "best.top", curve[-1] >= answer_key["top_score"],
                       f"best score {curve[-1]:.3f}, top recipes score at least {answer_key['top_score']:.3f}"),
        ],
        "curve": curve,
        "experiments": len(experiments),
        "mean_prediction_error": sum(errors) / len(errors) if errors else None,
    }
