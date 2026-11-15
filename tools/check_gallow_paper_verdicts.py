"""Check the Gallow (2021) paper verdicts against the implemented theories.

The paper's figures are translated into explicit SCMs below.  This keeps the
reconstructed equations, normality ordering, query, and paper verdict next to
one another so that a mismatch is inspectable rather than hidden in prose.

Run from the repository root::

    python tools/check_gallow_paper_verdicts.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.main import Query, Vignette, check_causality


@dataclass(frozen=True)
class PaperCase:
    name: str
    model: str
    variables: tuple[str, ...]
    ranges: dict[str, tuple[int, ...]]
    equations: dict[str, str]
    context: dict[str, int]
    cause: str
    effect: str
    expected: bool
    productive_expected: bool | None = None
    defaults: dict[str, tuple[int, ...]] | None = None
    deviance_pairs: dict[str, tuple[tuple[int, int], ...]] | None = None
    note: str = ""

    def vignette(self) -> Vignette:
        defaults = self.defaults or {
            variable: (0,) for variable in self.variables
        }
        vignette = Vignette(
            vignette_id=self.name,
            model_id=self.model,
            title=self.name,
            vignette_text=None,
            variables=list(self.variables),
            ranges={variable: list(values) for variable, values in self.ranges.items()},
            values={},
            default_values={
                variable: list(values) for variable, values in defaults.items()
            },
            equations=self.equations,
            context=self.context,
        )
        vignette.deviance_pairs = self.deviance_pairs or {}
        return vignette

    def query(self) -> Query:
        return Query(
            v_id=self.name,
            cause=self.cause,
            effect=self.effect,
            query_id=self.name,
        )


def c(
    name: str,
    model: str,
    variables: Iterable[str],
    equations: dict[str, str],
    context: dict[str, int],
    cause: str,
    effect: str,
    expected: bool,
    *,
    ranges: dict[str, tuple[int, ...]] | None = None,
    productive_expected: bool | None = None,
    defaults: dict[str, tuple[int, ...]] | None = None,
    deviance_pairs: dict[str, tuple[tuple[int, int], ...]] | None = None,
    note: str = "",
) -> PaperCase:
    variable_tuple = tuple(variables)
    return PaperCase(
        name=name,
        model=model,
        variables=variable_tuple,
        ranges=ranges or {variable: (0, 1) for variable in variable_tuple},
        equations=equations,
        context=context,
        cause=cause,
        effect=effect,
        expected=expected,
        productive_expected=productive_expected,
        defaults=defaults,
        deviance_pairs=deviance_pairs,
        note=note,
    )


M1_EQ = {"B": "A and not C", "D": "C", "E": "B or D"}
M2_EQ = {"Bbar": "Abar and not C", "D": "C", "Ebar": "Bbar or D"}
M11_DEVIANCE = {"S": ((3, 1),)}
M11_RANGES = {
    "D": (0, 1), "M": (0, 1), "S": (1, 2, 3),
    "L": (0, 1), "R": (0, 1), "E": (0, 1),
}


CASES = (
    # Figure 1.
    c("M1-C", "M1", ("A", "C", "B", "D", "E"), M1_EQ, {"A": 1, "C": 1},
      "C=1", "E=1", True),
    c("M1-A", "M1", ("A", "C", "B", "D", "E"), M1_EQ, {"A": 1, "C": 1},
      "A=1", "E=1", False),
    c("M1-minus-D-C", "M1^-D", ("A", "C", "B", "E"),
      {"B": "A and not C", "E": "B or C"}, {"A": 1, "C": 1},
      "C=1", "E=1", True),
    c("M1-minus-A-minus-B-C", "M1^-A,-B", ("C", "D", "E"),
      {"D": "C", "E": "not C or D"}, {"C": 1},
      "C=1", "E=1", True),
    c("M1-minus-D-minus-B-A", "M1^-D,-B", ("A", "C", "E"),
      {"E": "A or C"}, {"A": 1, "C": 1},
      "A=1", "E=1", False),
    c("M1-minus-D-minus-B-C", "M1^-D,-B", ("A", "C", "E"),
      {"E": "A or C"}, {"A": 1, "C": 1},
      "C=1", "E=1", False),
    # Figure 2: barred variables are represented by their paper names.
    c("M2-C", "M2", ("Abar", "C", "Bbar", "D", "Ebar"), M2_EQ,
      {"Abar": 1, "C": 1}, "C=1", "Ebar=1", False,
      defaults={"Abar": (1,), "C": (0,), "Bbar": (1,), "D": (0,), "Ebar": (1,)}),
    c("M2-minus-A-C", "M2^-A", ("C", "Bbar", "D", "Ebar"),
      {"Bbar": "not C", "D": "C", "Ebar": "Bbar or D"}, {"C": 1},
      "C=1", "Ebar=1", False,
      defaults={"C": (0,), "Bbar": (1,), "D": (0,), "Ebar": (1,)}),
    c("M2-minus-A-minus-B-C", "M2^-A,-B", ("C", "D", "Ebar"),
      {"D": "C", "Ebar": "not C or D"}, {"C": 1},
      "C=1", "Ebar=1", False,
      defaults={"C": (0,), "D": (0,), "Ebar": (1,)}),
    c("M2-minus-A-minus-D-C", "M2^-A,-D", ("C", "Bbar", "Ebar"),
      {"Bbar": "not C", "Ebar": "Bbar"}, {"C": 1},
      "C=1", "Ebar=1", False,
      defaults={"C": (0,), "Bbar": (1,), "Ebar": (1,)}),

    # Figures 4-6.
    c("M4-A", "M4", ("A", "C", "E"), {"E": "A and not C"},
      {"A": 1, "C": 0}, "A=1", "E=1", True),
    c("M4-C", "M4", ("A", "C", "E"), {"E": "A and not C"},
      {"A": 1, "C": 0}, "C=0", "E=1", True, productive_expected=False),
    c("M5-C", "M5", ("A", "C", "E"), {"E": "A and not C"},
      {"A": 1, "C": 1}, "C=1", "E=0", True, productive_expected=False),
    c("M6-C", "M6", ("A", "C", "E"), {"E": "A or C"},
      {"A": 1, "C": 1}, "C=1", "E=1", False),
    c("M6-A", "M6", ("A", "C", "E"), {"E": "A or C"},
      {"A": 1, "C": 1}, "A=1", "E=1", False),
    c("M6-joint", "M6", ("A", "C", "E"), {"E": "A or C"},
      {"A": 1, "C": 1}, "A=1 and C=1", "E=1", True),

    # Figures 7a/7b and 8.
    c("M7a-C", "M7a", ("A", "C", "B", "E"),
      {"B": "max(A - C, 0)", "E": "B > 0"}, {"A": 2, "C": 1},
      "C=1", "E=1", False, ranges={"A": (0, 1, 2), "C": (0, 1),
      "B": (0, 1, 2), "E": (0, 1)}),
    c("M7a-A-strong", "M7a", ("A", "C", "B", "E"),
      {"B": "max(A - C, 0)", "E": "B > 0"}, {"A": 2, "C": 1},
      "A=2", "E=1", True, ranges={"A": (0, 1, 2), "C": (0, 1),
      "B": (0, 1, 2), "E": (0, 1)}),
    c("M7b-A-strong", "M7b", ("A", "C", "B", "E"),
      {"B": "max(A - C, 0)", "E": "B > 0"}, {"A": 2, "C": 0},
      "A=2", "E=1", True, ranges={"A": (0, 1, 2), "C": (0, 1),
      "B": (0, 1, 2), "E": (0, 1)}),
    c("M8-C", "M8", ("A", "C", "B", "D", "E"), M1_EQ,
      {"A": 1, "C": 0}, "C=0", "E=1", False),
    c("M8-A", "M8", ("A", "C", "B", "D", "E"), M1_EQ,
      {"A": 1, "C": 0}, "A=1", "E=1", True),

    # Figures 9-10.
    c("M9-C", "M9", ("A", "C", "G", "B", "D", "H", "I", "F", "E"),
      {"B": "A and not C", "D": "C", "H": "G", "I": "H",
       "F": "(B or H) and not D", "E": "I and not F"},
      {"A": 0, "C": 1, "G": 1}, "C=1", "E=1", True,
      productive_expected=False,
      defaults={"A": (0,), "C": (0,), "G": (0,), "B": (0,), "D": (0,),
                "H": (0,), "I": (0,), "F": (0,), "E": (0,)}),
    c("M9-G", "M9", ("A", "C", "G", "B", "D", "H", "I", "F", "E"),
      {"B": "A and not C", "D": "C", "H": "G", "I": "H",
       "F": "(B or H) and not D", "E": "I and not F"},
      {"A": 0, "C": 1, "G": 1}, "G=1", "E=1", True,
      defaults={"A": (0,), "C": (0,), "G": (0,), "B": (0,), "D": (0,),
                "H": (0,), "I": (0,), "F": (0,), "E": (0,)}),
    c("M10-C", "M10", ("A", "B", "C", "D", "E"),
      {"D": "A and not C", "E": "B and not D"}, {"A": 1, "B": 1, "C": 1},
      "C=1", "E=1", True, productive_expected=False),
    c("M10-minus-A-minus-B-C", "M10^-A,-B", ("C", "D", "E"),
      {"D": "not C", "E": "not D"}, {"C": 1}, "C=1", "E=1", True,
      productive_expected=False),
    c("M10-minus-A-minus-B-minus-D-C", "M10^-A,-B,-D", ("C", "E"),
      {"E": "C"}, {"C": 1}, "C=1", "E=1", True),

    # Figure 11a.
    c("M11-M", "M11", ("D", "M", "S", "L", "R", "E"),
      {"S": "2 * M + D", "L": "S == 2", "R": "S == 3", "E": "L or R"},
      {"D": 1, "M": 1}, "M=1", "E=1", True,
      ranges=M11_RANGES,
      deviance_pairs=M11_DEVIANCE,
      defaults={"D": (0,), "M": (0,), "S": (1, 2), "L": (0,), "R": (0,), "E": (0,)}),
    c("M11-D-E", "M11", ("D", "M", "S", "L", "R", "E"),
      {"S": "2 * M + D", "L": "S == 2", "R": "S == 3", "E": "L or R"},
      {"D": 1, "M": 1}, "D=1", "E=1", False,
      ranges=M11_RANGES,
      deviance_pairs=M11_DEVIANCE,
      defaults={"D": (0,), "M": (0,), "S": (1, 2), "L": (0,), "R": (0,), "E": (0,)}),
    c("M11-D-R", "M11", ("D", "M", "S", "L", "R", "E"),
      {"S": "2 * M + D", "L": "S == 2", "R": "S == 3", "E": "L or R"},
      {"D": 1, "M": 1}, "D=1", "R=1", True, productive_expected=False,
      ranges=M11_RANGES,
      deviance_pairs=M11_DEVIANCE,
      defaults={"D": (0,), "M": (0,), "S": (1, 2), "L": (0,), "R": (0,), "E": (0,)}),
    c("M11-R-E", "M11", ("D", "M", "S", "L", "R", "E"),
      {"S": "2 * M + D", "L": "S == 2", "R": "S == 3", "E": "L or R"},
      {"D": 1, "M": 1}, "R=1", "E=1", True,
      ranges=M11_RANGES,
      deviance_pairs=M11_DEVIANCE,
      defaults={"D": (0,), "M": (0,), "S": (1, 2), "L": (0,), "R": (0,), "E": (0,)}),
    c("M11-joint", "M11", ("D", "M", "S", "L", "R", "E"),
      {"S": "2 * M + D", "L": "S == 2", "R": "S == 3", "E": "L or R"},
      {"D": 1, "M": 1}, "D=1 and M=1", "E=1", False,
      ranges=M11_RANGES,
      deviance_pairs=M11_DEVIANCE,
      defaults={"D": (0,), "M": (0,), "S": (1, 2), "L": (0,), "R": (0,), "E": (0,)}),

    c("M12-joint", "M12", ("A", "C", "E"), {"C": "A", "E": "A or C"},
      {"A": 1}, "A=1 and C=1", "E=1", True),
    c("M12-A", "M12", ("A", "C", "E"), {"C": "A", "E": "A or C"},
      {"A": 1}, "A=1", "E=1", True),
    c("Mil-major", "Mil", ("M", "S", "A"),
      {"A": "M if M != 0 else (S if S != 0 else 1)"},
      {"M": 2, "S": 2}, "M=2", "A=2", True,
      ranges={"M": (0, 1, 2), "S": (0, 1, 2), "A": (1, 2)},
      defaults={"M": (0,), "S": (0,), "A": (1,)},
      productive_expected=False),
    c("Mil-sergeant", "Mil", ("M", "S", "A"),
      {"A": "M if M != 0 else (S if S != 0 else 1)"},
      {"M": 2, "S": 2}, "S=2", "A=2", False,
      ranges={"M": (0, 1, 2), "S": (0, 1, 2), "A": (1, 2)},
      defaults={"M": (0,), "S": (0,), "A": (1,)}),
)


def evaluate(case: PaperCase, theory: str) -> bool | None:
    return check_causality(
        theory=theory,
        vignette=case.vignette(),
        query=case.query(),
        gt="intuition",
    ).result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--theory",
        choices=("gallow", "gallow_productive", "both"),
        default="both",
    )
    args = parser.parse_args()
    theories = ("gallow", "gallow_productive") if args.theory == "both" else (args.theory,)

    mismatches = 0
    print("case | model | paper | gallow | productive | status")
    print("--- | --- | ---: | ---: | ---: | ---")
    for case in CASES:
        values = {theory: evaluate(case, theory) for theory in theories}
        expected = {
            "gallow": case.expected,
            "gallow_productive": (
                case.productive_expected
                if case.productive_expected is not None
                else case.expected
            ),
        }
        matches = all(values[theory] == expected[theory] for theory in theories)
        mismatches += not matches
        print(
            f"{case.name} | {case.model} | {case.expected} | "
            f"{values.get('gallow', '-')} | {values.get('gallow_productive', '-')} | "
            f"{'OK' if matches else 'MISMATCH'}"
        )
        if case.note:
            print(f"  note: {case.note}")
    print(f"\n{len(CASES)} cases checked; {mismatches} mismatches.")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
