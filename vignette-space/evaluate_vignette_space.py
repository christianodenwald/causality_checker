#!/usr/bin/env python3
"""Evaluate deduplicated vignette-space representatives."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATED_DIR = Path(__file__).resolve().parent / "generated"
sys.path.insert(0, str(PROJECT_ROOT))

from src.helpers import setting_is_at_least_as_normal
from src.theories.gallow import evaluate_gallow, evaluate_gallow_productive
from src.theories.hp2015 import evaluate_hp2015


class GeneratedVignette:
    def __init__(self, structure, equations, context, values):
        self.variables = structure["variables"]
        self.context = context
        self.ranges = {variable: [0, 1] for variable in self.variables}
        self.default_values = {variable: [0] for variable in self.variables}
        self.values_in_example = values
        self.values = dict(values)
        self.equations = {}
        self.children = {variable: [] for variable in self.variables}

        for parent, child in structure["edges"]:
            self.children[parent].append(child)

        for variable, parents, table in equations:
            def equation(current_values, parents=parents, table=table):
                row = sum(
                    current_values[parent] << index
                    for index, parent in enumerate(parents)
                )
                return int(table[row])

            self.equations[variable] = equation

    def reset_values(self):
        self.values = {variable: None for variable in self.variables}

    def set_exogenous_values(self):
        endogenous = set(self.equations)
        for variable in self.variables:
            self.values[variable] = (
                None if variable in endogenous else self.values_in_example[variable]
            )

    def set_value(self, variable, value):
        self.values[variable] = value

    def propagate_set_values(self):
        for variable in self.variables:
            if self.values[variable] is None:
                self.values[variable] = self.equations[variable](self.values)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=GENERATED_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV; defaults to evaluation.csv under --input-dir.",
    )
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def load_inputs(input_dir):
    structures = {}
    with (input_dir / "structures.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            variables = [chr(ord("A") + i) for i in range(int(row["n"]))]
            edges = [tuple(edge.split("->")) for edge in row["edges"].split(", ")]
            structures[row["structure_id"]] = {
                "variables": variables,
                "exogenous": list(row["exogenous"]),
                "edges": edges,
            }

    sems = {}
    with (input_dir / "sems.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            edges = structures[row["structure_id"]]["edges"]
            equations = []
            for encoded in row["equations"].split("|"):
                variable, table = encoded.split(":", 1)
                parents = sorted(parent for parent, child in edges if child == variable)
                equations.append((variable, parents, table))
            sems[row["sem_id"]] = equations
    return structures, sems


def evaluate_hp(vignette, cause_variables, cause_values, effect, effect_value, normality):
    query = SimpleNamespace(effect_contrast=None)
    subset_cache = {}

    def subset_is_cause(subset_variables, subset_values):
        key = (tuple(subset_variables), tuple(subset_values), normality)
        if key not in subset_cache:
            subset_cache[key] = evaluate_hp(
                vignette, subset_variables, subset_values, effect, effect_value, normality
            )
        return subset_cache[key]["result"]

    return evaluate_hp2015(
        vignette=vignette,
        query=query,
        cause_variables=cause_variables,
        cause_values=cause_values,
        effect_variable=effect,
        effect_value=effect_value,
        normality=normality,
        setting_is_at_least_as_normal=setting_is_at_least_as_normal,
        subset_is_cause=subset_is_cause,
    )


def evaluate_row(row, structures, sems):
    structure = structures[row["structure_id"]]
    context = {
        variable: int(value)
        for variable, value in zip(structure["exogenous"], row["context"])
    }
    values = {
        variable: int(value)
        for variable, value in zip(structure["variables"], row["world"])
    }
    vignette = GeneratedVignette(
        structure, sems[row["sem_id"]], context, values
    )
    cause_variables = row["cause"].split("&")
    cause_values = [int(value) for value in row["cause_value"]]
    effect = row["effect"]
    effect_value = int(row["effect_value"])

    hp = evaluate_hp(vignette, cause_variables, cause_values, effect, effect_value, False)
    hp_normal = evaluate_hp(
        vignette, cause_variables, cause_values, effect, effect_value, True
    )
    gallow = evaluate_gallow(
        vignette=vignette,
        query=SimpleNamespace(effect_contrast=None),
        cause_variables=cause_variables,
        cause_values=cause_values,
        effect_variable=effect,
        effect_value=effect_value,
        subset_is_cause=lambda _variables, _values: False,
    )
    gallow_productive = evaluate_gallow_productive(
        vignette=vignette,
        query=SimpleNamespace(effect_contrast=None),
        cause_variables=cause_variables,
        cause_values=cause_values,
        effect_variable=effect,
        effect_value=effect_value,
        subset_is_cause=lambda _variables, _values: False,
    )
    return {
        "instance_id": row["instance_id"],
        "structure_id": row["structure_id"],
        "sem_id": row["sem_id"],
        "hp2015": hp["result"],
        "hp2015_normality": hp_normal["result"],
        "gallow": gallow["result"],
        "gallow_productive": gallow_productive["result"],
    }


def main():
    args = parse_args()
    output = args.output or args.input_dir / "evaluation.csv"
    structures, sems = load_inputs(args.input_dir)
    output.parent.mkdir(parents=True, exist_ok=True)

    with (args.input_dir / "instances.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if args.limit is not None:
        rows = rows[:args.limit]

    results = [evaluate_row(row, structures, sems) for row in rows]
    with output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(results[0]) if results else [
            "instance_id", "structure_id", "sem_id",
            "hp2015", "hp2015_normality", "gallow",
            "gallow_productive",
        ])
        writer.writeheader()
        writer.writerows(results)

    print(f"Evaluated {len(results):,} deduplicated vignettes; wrote {output}")


if __name__ == "__main__":
    main()
