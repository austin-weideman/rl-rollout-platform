"""Experiment datasets: every recipe of a parameter grid with its measured values. Loaded from the vendored files in data/."""

import json
from dataclasses import dataclass
from enum import Enum
from functools import cache
from itertools import product
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

Recipe = tuple[int, ...]


class Role(Enum):
    TRAIN = "train"
    TEST = "test"


class Origin(Enum):
    LAB = "lab"
    SIMULATION = "simulation"
    GENERATED = "generated"


class Direction(Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


@dataclass(frozen=True)
class Objective:
    label: str
    unit: str
    direction: Direction


@dataclass(frozen=True)
class Parameter:
    name: str
    label: str
    options: tuple


@dataclass(frozen=True)
class Dataset:
    key: str
    role: Role
    origin: Origin
    description: str
    objective: Objective
    parameters: tuple[Parameter, ...]
    recipes: dict[Recipe, tuple[float, ...]]
    """Every combination of options, by option index, with one or more measured values."""

    def __post_init__(self):
        grid = set(product(*(range(len(p.options)) for p in self.parameters)))
        if set(self.recipes) != grid:
            raise ValueError(f"{self.key}: {len(self.recipes)} recipes measured, but the grid has {len(grid)} combinations")
        if not all(self.recipes.values()):
            raise ValueError(f"{self.key}: a recipe has no measured value")


def dataset_keys() -> list[str]:
    return sorted(path.stem for path in DATA_DIR.glob("*.json"))


@cache
def load_dataset(key: str) -> Dataset:
    raw = json.loads((DATA_DIR / f"{key}.json").read_text())
    objective = raw["objective"]
    return Dataset(
        key=raw["key"], role=Role(raw["role"]), origin=Origin(raw["origin"]), description=raw["description"],
        objective=Objective(objective["label"], objective["unit"], Direction(objective["direction"])),
        parameters=tuple(Parameter(p["name"], p["label"], tuple(p["options"])) for p in raw["parameters"]),
        recipes={tuple(indices): tuple(values) for indices, values in raw["recipes"]},
    )
