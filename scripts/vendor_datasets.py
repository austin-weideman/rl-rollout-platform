"""Downloads each lab dataset from its pinned upstream commit and writes it to src/lab_tasks/data/ in one format.

Run once per upstream change: `uv run python scripts/vendor_datasets.py`. The written files are committed.
"""

import csv
import io
import json
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "lab_tasks" / "data"
OLYMPUS_REPO, OLYMPUS_COMMIT = "gomesgroup/olympus", "7b4bb35c04eb31dc57a8e46cc79a9cab71dee06d"
EDBO_REPO, EDBO_COMMIT = "b-shields/edbo", "9b41eac3f6d9e520547702fd5b0c7ef6441625a4"


@dataclass(frozen=True)
class Objective:
    name: str
    label: str
    unit: str
    direction: str


@dataclass(frozen=True)
class Spec:
    key: str
    role: str
    origin: str
    repo: str
    commit: str
    path: str
    paper: str
    paper_doi: str | None
    description: str
    objective: Objective
    parameter_labels: dict[str, str]
    measurement: str = ""


YIELD = Objective("yield", "reaction yield", "%", "maximize")

SPECS = [
    Spec("direct_arylation", "test", "lab", EDBO_REPO, EDBO_COMMIT, "experiments/data/direct_arylation/experiment_index.csv",
         "Bayesian reaction optimization as a tool for chemical synthesis", "10.1038/s41586-021-03213-y",
         "Palladium-catalysed direct arylation of an imidazole with an aryl bromide. Each experiment sets the base, the phosphine "
         "ligand, the solvent, the concentration, and the temperature. Options for the base, ligand, and solvent are SMILES strings.",
         YIELD, {"Base_SMILES": "base", "Ligand_SMILES": "phosphine ligand", "Solvent_SMILES": "solvent",
                 "Concentration": "concentration (M)", "Temp_C": "temperature (°C)"}),
    Spec("buchwald_b", "test", "lab", OLYMPUS_REPO, OLYMPUS_COMMIT, "src/olympus/datasets/dataset_buchwald_b",
         "Predicting reaction performance in C-N cross-coupling using machine learning", "10.1126/science.aar5169",
         "Palladium-catalysed Buchwald-Hartwig amination of 4-methylaniline with a 4-methoxyphenyl halide, run in the presence of "
         "an isoxazole additive. Each experiment sets the aryl halide, the additive, the base, and the ligand. Options are SMILES strings.",
         YIELD, {"aryl_halide": "aryl halide", "additive": "isoxazole additive", "base": "base", "ligand": "ligand"}),
    Spec("reductive_amination", "train", "lab", OLYMPUS_REPO, OLYMPUS_COMMIT, "src/olympus/datasets/dataset_Reductive_Amination",
         "Miniaturization of popular reactions from the medicinal chemists' toolbox for ultrahigh-throughput experimentation",
         "10.1038/s44160-023-00351-1",
         "Reductive amination of staurosporine with an aldehyde or ketone building block, using acetic acid (AcOH) and titanium "
         "tetraisopropoxide (TTIP) before reduction with sodium triacetoxyborohydride.",
         Objective("percent_conversion", "conversion of the starting material to product", "%", "maximize"),
         {"substrate": "aldehyde or ketone building block", "AcOH_equiv": "acetic acid loading (equivalents)",
          "TTIP_equiv": "titanium tetraisopropoxide loading (equivalents)", "solvent": "solvent",
          "reaction_concentration_mM": "reaction concentration (mM)"}),
    Spec("suzuki_doyle", "train", "lab", OLYMPUS_REPO, OLYMPUS_COMMIT, "src/olympus/datasets/dataset_Suzuki_Doyle",
         "A platform for automated nanomole-scale reaction screening and micromole-scale synthesis in flow", "10.1126/science.aap9112",
         "Palladium-catalysed Suzuki-Miyaura cross-coupling of a quinoline electrophile with an indazole boron nucleophile. "
         "Each experiment sets the electrophile, the nucleophile, the base, the ligand, and the solvent. Options are SMILES strings.",
         YIELD, {"electrophile": "electrophile", "nucleophile": "boron nucleophile", "base": "base", "ligand": "ligand",
                 "solvent": "solvent"}),
    Spec("chan_lam", "train", "lab", OLYMPUS_REPO, OLYMPUS_COMMIT, "src/olympus/datasets/dataset_Chan_Lam_Full",
         "Chan-Lam coupling of primary sulfonamides with boronic acids", "10.26434/chemrxiv-2024-22jrq",
         "Copper-catalysed Chan-Lam coupling of a primary sulfonamide with an aryl boronic acid at 60 °C under air. Each experiment "
         "sets the boronic acid, the sulfonamide, the copper catalyst, the base, and the solvent. Options are SMILES strings. "
         "Measurements are noisy: running the same recipe twice gives different results.",
         Objective("desired_yield", "yield of the desired N-arylated product", "%", "maximize"),
         {"boronic_acid_reactant": "boronic acid", "sulfonamide_reactant": "sulfonamide", "catalyst_catalyst": "copper catalyst",
          "base_reagent": "base", "solvent": "solvent"}, measurement="desired_yield"),
    Spec("dye_lasers", "train", "simulation", OLYMPUS_REPO, OLYMPUS_COMMIT, "src/olympus/datasets/dataset_dye_lasers",
         "Olympus dye lasers dataset (computed photophysical properties)", None,
         "Computational screen of symmetric pentamer molecules for organic dye lasers. Each candidate joins three molecular "
         "fragments. Options are SMILES strings.",
         Objective("peak_score", "fluorescence peak score", "", "maximize"),
         {"frag_a": "fragment A", "frag_b": "fragment B", "frag_c": "fragment C"}, measurement="peak_score"),
    Spec("mmli_opv", "train", "simulation", OLYMPUS_REPO, OLYMPUS_COMMIT, "src/olympus/datasets/dataset_mmli_opv",
         "Olympus organic photovoltaics dataset (density functional theory calculations)", None,
         "Computational screen of organic photovoltaic molecules built from a donor-bridge block and an acceptor block.",
         Objective("PredictedSO", "predicted spectral overlap", "", "maximize"),
         {"DB_block": "donor-bridge block", "A_block": "acceptor block"}),
    Spec("perovskites", "train", "simulation", OLYMPUS_REPO, OLYMPUS_COMMIT, "src/olympus/datasets/dataset_perovskites",
         "Olympus hybrid organic-inorganic perovskites dataset (HSE06 band gaps)", None,
         "Computed band gaps of hybrid organic-inorganic perovskites. Each candidate combines an organic cation, a metal cation, "
         "and a halide anion.",
         Objective("hse_gap", "band gap", "eV", "minimize"),
         {"organic": "organic cation", "cation": "metal cation", "anion": "halide anion"}),
]


def fetch(repo: str, commit: str, path: str) -> str:
    with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{commit}/{path}", timeout=60) as response:
        return response.read().decode()


def _number_or_text(text: str) -> float | int | str:
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() else number


def olympus_rows(spec: Spec) -> tuple[list[str], list[tuple[list[str], float]]]:
    config = json.loads(fetch(spec.repo, spec.commit, f"{spec.path}/config.json"))
    names = [p["name"] for p in config["parameters"]]
    measurements = [m["name"] for m in config["measurements"]]
    column = len(names) + measurements.index(spec.measurement or spec.objective.name)
    rows = [r for r in csv.reader(io.StringIO(fetch(spec.repo, spec.commit, f"{spec.path}/data.csv"))) if r]
    return names, [(r[:len(names)], float(r[column])) for r in rows]


def edbo_rows(spec: Spec) -> tuple[list[str], list[tuple[list[str], float]]]:
    rows = list(csv.DictReader(io.StringIO(fetch(spec.repo, spec.commit, spec.path))))
    names = [k for k in rows[0] if k not in ("entry", "yield")]
    return names, [([r[k] for k in names], float(r["yield"])) for r in rows]


def vendor(spec: Spec) -> dict:
    names, rows = (edbo_rows if spec.repo == EDBO_REPO else olympus_rows)(spec)
    if set(names) != set(spec.parameter_labels):
        raise SystemExit(f"{spec.key}: upstream parameters {names} do not match the labels in this script")
    options = [list(dict.fromkeys(values[i] for values, _ in rows)) for i in range(len(names))]
    for column in options:
        column.sort(key=lambda text: (isinstance(_number_or_text(text), str), _number_or_text(text)))
    recipes: dict[tuple[int, ...], list[float]] = {}
    for values, measured in rows:
        recipes.setdefault(tuple(options[i].index(v) for i, v in enumerate(values)), []).append(measured)
    return {
        "source": {"repo": f"https://github.com/{spec.repo}", "commit": spec.commit, "path": spec.path, "license": "MIT",
                   "paper": spec.paper, "paper_doi": spec.paper_doi, "retrieved": date.today().isoformat()},
        "key": spec.key,
        "role": spec.role,
        "origin": spec.origin,
        "description": spec.description,
        "objective": {"name": spec.objective.name, "label": spec.objective.label, "unit": spec.objective.unit,
                      "direction": spec.objective.direction},
        "parameters": [{"name": name, "label": spec.parameter_labels[name], "options": [_number_or_text(o) for o in options[i]]}
                       for i, name in enumerate(names)],
        "recipes": [[list(indices), values] for indices, values in sorted(recipes.items())],
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        dataset = vendor(spec)
        (DATA_DIR / f"{spec.key}.json").write_text(json.dumps(dataset, separators=(",", ":")) + "\n")
        print(f"{spec.key}: {len(dataset['recipes'])} recipes, {sum(len(v) for _, v in dataset['recipes'])} measurements")


if __name__ == "__main__":
    main()
