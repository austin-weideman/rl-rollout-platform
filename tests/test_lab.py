import json
import random
from itertools import combinations
from statistics import fmean

import pytest

from lab_grader.grade import reward_of
from lab_tasks.datasets import dataset_keys, load_dataset
from lab_tasks.scoring import expected_best_of_random
from lab_tasks.task import build_task
from rollout_platform.environments import TaskSpec


def spec(family: str, level: str, seed: int = 1) -> TaskSpec:
    return TaskSpec("lab", family, level, seed)


def test_every_vendored_dataset_is_a_complete_grid():
    assert all(load_dataset(key).recipes for key in dataset_keys())


def test_expected_best_of_random_matches_enumeration():
    scores = [random.Random(7).random() for _ in range(9)]
    enumerated = fmean(max(picks) for picks in combinations(scores, 4))
    assert expected_best_of_random(scores, 4) == pytest.approx(enumerated)


def test_reward_counts_unused_budget_at_the_last_best():
    assert reward_of([0.2, 0.8], 4) == pytest.approx((0.2 + 0.8 + 0.8 + 0.8) / 4)
    assert reward_of([], 4) == 0


def test_hidden_names_reveal_nothing_from_the_dataset():
    task, dataset = build_task(spec("direct_arylation", "hidden")), load_dataset("direct_arylation")
    seen_by_agent = task.system_prompt + json.dumps(json.loads(task.starting_state)["parameters"])
    leaked = [text for p in dataset.parameters for text in (p.name, p.label, *map(str, p.options)) if len(text) > 3 and text in seen_by_agent]
    assert leaked == []
    assert dataset.description not in seen_by_agent


def test_scrambled_feedback_changes_what_is_shown_but_not_the_scores():
    named, scrambled = build_task(spec("buchwald_b", "named")), build_task(spec("buchwald_b", "scrambled"))
    shown_named, shown_scrambled = json.loads(named.starting_state)["shown"], json.loads(scrambled.starting_state)["shown"]
    assert named.answer_key["scores"] == scrambled.answer_key["scores"]
    assert sorted(map(tuple, shown_named.values())) == sorted(map(tuple, shown_scrambled.values()))
    assert sum(shown_named[key] != shown_scrambled[key] for key in shown_named) > len(shown_named) / 2


def test_every_sampled_token_is_trained_once_even_when_a_prompt_does_not_extend_the_last_turn():
    from rollout_platform.training_data import example, sequences

    turns = [
        {"prompt_tokens": [1, 2], "sampled_tokens": [3, 4], "logprobs": [-0.1, -0.2]},
        {"prompt_tokens": [1, 2, 3, 4, 5], "sampled_tokens": [6], "logprobs": [-0.3]},
        {"prompt_tokens": [1, 2, 3, 9, 5, 6, 7], "sampled_tokens": [8], "logprobs": [-0.4]},
    ]
    first, second = sequences(turns)
    assert first.tokens == [1, 2, 3, 4, 5, 6] and second.tokens == [1, 2, 3, 9, 5, 6, 7, 8]
    trained = [example(s, 0.5) for s in (first, second)]
    assert [lp for e in trained for lp, a in zip(e.logprobs, e.advantages, strict=True) if a] == [-0.1, -0.2, -0.3, -0.4]
    assert trained[1].target_tokens[-1] == 8 and trained[1].advantages[:-1] == [0.0] * 6


def test_training_tasks_never_use_held_out_data():
    from lab_tasks.datasets import Role
    from rollout_platform import registry

    lab = registry.environment("lab")
    held_out = {s.family for s in lab.held_out_task_specs()}
    training = {s.family for s in lab.training_task_specs(random.Random(0), 300)}
    assert held_out and not held_out & training
    assert all(load_dataset(family).role is Role.TEST for family in held_out)


def test_group_advantages_are_in_units_of_spread_with_a_floor():
    from rollout_platform.training_data import MIN_GROUP_SPREAD, group_advantages

    assert group_advantages([0.5, 0.5, 0.5]) is None
    assert group_advantages([0.2, 0.8]) == pytest.approx([-1.0, 1.0])
    assert group_advantages([0.50, 0.51]) == pytest.approx([-0.005 / MIN_GROUP_SPREAD, 0.005 / MIN_GROUP_SPREAD])
