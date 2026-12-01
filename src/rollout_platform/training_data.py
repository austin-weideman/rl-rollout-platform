"""Turns a rollout's token-level record into training sequences. Pure functions, no model service.

Each turn records the exact prompt tokens, the sampled tokens, and their log-probabilities. Consecutive turns form one
sequence while each prompt extends the previous prompt and output token for token. Rebuilding a conversation can
tokenize the same text differently; where that happens the turn starts a new sequence, so every sampled token is
trained exactly once against the prompt it was actually sampled from.
"""

from dataclasses import dataclass
from statistics import fmean, pstdev

MIN_GROUP_SPREAD = 0.05


@dataclass(frozen=True)
class Sequence:
    tokens: list[int]
    sampled_logprobs: list[float | None]
    """For each token: its log-probability when sampled, or None when the token was part of a prompt."""


@dataclass(frozen=True)
class TrainingExample:
    """Next-token prediction over a sequence. Positions that were not sampled have zero advantage."""

    input_tokens: list[int]
    target_tokens: list[int]
    logprobs: list[float]
    advantages: list[float]


def sequences(turns: list[dict]) -> list[Sequence]:
    finished: list[Sequence] = []
    tokens: list[int] = []
    logprobs: list[float | None] = []
    for turn in turns:
        prompt = turn["prompt_tokens"]
        if tokens and prompt[:len(tokens)] == tokens:
            added = prompt[len(tokens):]
        else:
            if tokens:
                finished.append(Sequence(tokens, logprobs))
            tokens, logprobs, added = [], [], prompt
        tokens = tokens + added + turn["sampled_tokens"]
        logprobs = logprobs + [None] * len(added) + list(turn["logprobs"])
    if tokens:
        finished.append(Sequence(tokens, logprobs))
    return finished


def example(sequence: Sequence, advantage: float) -> TrainingExample:
    following = sequence.sampled_logprobs[1:]
    return TrainingExample(sequence.tokens[:-1], sequence.tokens[1:], [lp or 0.0 for lp in following],
                           [advantage if lp is not None else 0.0 for lp in following])


def group_advantages(rewards: list[float]) -> list[float] | None:
    """Each reward minus the group's mean, in units of the group's spread, so easy and hard tasks pull equally.

    The spread has a floor, so a group whose rewards barely differ is not blown up into a strong signal. None when the
    group has no signal at all: fewer than two rollouts, or all rewards equal.
    """
    if len(rewards) < 2 or max(rewards) == min(rewards):
        return None
    mean, spread = fmean(rewards), max(pstdev(rewards), MIN_GROUP_SPREAD)
    return [(reward - mean) / spread for reward in rewards]
