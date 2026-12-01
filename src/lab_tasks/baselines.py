"""Statistical baselines that run a campaign through the same tool the model uses."""

import random

from lab_world.server import TOOL_NAME
from rollout_platform.environments import Task, ToolCaller

from .datasets import Direction
from .task import LabHidden

BAYESOPT_INITIAL_RANDOM = 5


def _run(hidden: LabHidden, call: ToolCaller, key: str, predicted: float) -> float:
    return call(TOOL_NAME, {"params": hidden.params_of(key), "predicted_value": predicted})["measured"]


def random_policy(task: Task, call: ToolCaller) -> None:
    hidden: LabHidden = task.hidden
    for key in random.sample(hidden.candidates, min(hidden.budget, len(hidden.candidates))):
        _run(hidden, call, key, 0.0)


def _one_hot(hidden: LabHidden, key: str) -> list[float]:
    features: list[float] = []
    for parameter, index in zip(hidden.parameters, key.split(","), strict=True):
        features += [1.0 if n == int(index) else 0.0 for n in range(len(parameter["options"]))]
    return features


def bayesopt_policy(task: Task, call: ToolCaller) -> None:
    """A Gaussian process on one-hot encoded options, choosing each next recipe by expected improvement."""
    import numpy as np
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    hidden: LabHidden = task.hidden
    sign = 1.0 if hidden.direction is Direction.MAXIMIZE else -1.0
    candidates = list(hidden.candidates)
    features = np.array([_one_hot(hidden, key) for key in candidates])
    tried: list[int] = random.sample(range(len(candidates)), min(BAYESOPT_INITIAL_RANDOM, hidden.budget, len(candidates)))
    measured = [_run(hidden, call, candidates[i], 0.0) for i in tried]
    while len(tried) < min(hidden.budget, len(candidates)):
        targets = sign * np.array(measured)
        model = GaussianProcessRegressor(ConstantKernel() * Matern(nu=2.5) + WhiteKernel(), normalize_y=True, n_restarts_optimizer=2,
                                         random_state=random.getrandbits(31))
        model.fit(features[tried], targets)
        mean, deviation = model.predict(features, return_std=True)
        gain = mean - targets.max()
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(deviation > 0, gain / deviation, 0.0)
        improvement = np.where(deviation > 0, gain * norm.cdf(z) + deviation * norm.pdf(z), 0.0)
        improvement[tried] = -np.inf
        chosen = int(np.argmax(improvement))
        measured.append(_run(hidden, call, candidates[chosen], float(sign * mean[chosen])))
        tried.append(chosen)


POLICIES = {"random": random_policy, "bayesopt": bayesopt_policy}
