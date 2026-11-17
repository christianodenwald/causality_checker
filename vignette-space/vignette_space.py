"""
Enumerate causal vignettes (SEM, context, query) on n binary variables.

Pipeline:
  1. all labeled connected DAGs on {0, ..., n-1}
  2. all labeled instances: non-degenerate equations x contexts x queries
  3. identify instances up to renaming (action of S_n), once, at the end

Orbits never cross isomorphism classes of DAGs, so labeled DAGs are grouped
by isomorphism class only to keep memory small. That grouping is bookkeeping,
not part of the definition.

Each representative records two weights:
  orbit_size   = n!/|Stab|      number of labeled instances in its class
  weight_named = |Aut(G)|/|Stab| number of instances in its class within one fixed
                                 naming (the weights used in the current draft)
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

Edges = tuple[tuple[int, int], ...]
TruthTable = tuple[int, ...]
SEM = tuple[Optional[TruthTable], ...]  # one entry per node; None = exogenous


# --------------------------------------------------------------------------
# Graphs
# --------------------------------------------------------------------------

def parents_of(n: int, edges: Edges) -> tuple[tuple[int, ...], ...]:
    pa: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        pa[v].append(u)
    return tuple(tuple(sorted(p)) for p in pa)


def children_of(n: int, edges: Edges) -> list[list[int]]:
    ch: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        ch[u].append(v)
    return ch


def topological_order(n: int, edges: Edges) -> Optional[list[int]]:
    """Kahn's algorithm. Returns None if the graph has a cycle."""
    indeg = [0] * n
    for _, v in edges:
        indeg[v] += 1
    ch = children_of(n, edges)
    stack = [v for v in range(n) if indeg[v] == 0]
    order = []
    while stack:
        u = stack.pop()
        order.append(u)
        for v in ch[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    return order if len(order) == n else None


def is_connected(n: int, edges: Edges) -> bool:
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    seen, stack = {0}, [0]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return len(seen) == n


def labeled_connected_dags(n: int) -> Iterator[Edges]:
    """Brute force: every pair of nodes gets no edge, u->v, or v->u."""
    pairs = list(itertools.combinations(range(n), 2))
    for choice in itertools.product(range(3), repeat=len(pairs)):
        edges = tuple(sorted(
            (u, v) if c == 1 else (v, u)
            for (u, v), c in zip(pairs, choice) if c
        ))
        if is_connected(n, edges) and topological_order(n, edges) is not None:
            yield edges


def relabel_edges(edges: Edges, perm: tuple[int, ...]) -> Edges:
    return tuple(sorted((perm[u], perm[v]) for u, v in edges))


def relabel_mask(mask: int, perm: tuple[int, ...]) -> int:
    out = 0
    for i, j in enumerate(perm):
        if mask >> i & 1:
            out |= 1 << j
    return out


def conventional_naming_key(n: int, edges: Edges):
    """Prefer labelings with exogenous nodes first and all edges pointing
    from lower to higher index (the naming convention of the paper).
    Used only to pick presentable representatives."""
    pa = parents_of(n, edges)
    exo = [v for v in range(n) if not pa[v]]
    conventional = exo == list(range(len(exo))) and all(u < v for u, v in edges)
    return (not conventional, edges)


# --------------------------------------------------------------------------
# Equations
# --------------------------------------------------------------------------

def depends_on_all_inputs(tt: TruthTable, k: int) -> bool:
    return all(
        any(tt[a] != tt[a ^ (1 << i)] for a in range(1 << k))
        for i in range(k)
    )


@lru_cache(maxsize=None)
def truth_tables(k: int, mode: str) -> tuple[TruthTable, ...]:
    """Truth tables for a node with k parents.
    Index a encodes the parent values: bit i = value of the i-th parent
    (parents sorted by node index).

    modes:
      'boolean'      non-degenerate Boolean functions        d(k) of them
      'boolean_all'  all Boolean functions                   2^(2^k)
      'neuron'       neuron diagrams with >=1 stimulating    2^k - 1
      'neuron_all'   all neuron diagrams                     2^k
    """
    if mode in ("boolean", "boolean_all"):
        tables = [tuple((m >> a) & 1 for a in range(1 << k))
                  for m in range(1 << (1 << k))]
        if mode == "boolean":
            tables = [t for t in tables if depends_on_all_inputs(t, k)]
        return tuple(tables)

    if mode in ("neuron", "neuron_all"):
        tables = []
        for signs in itertools.product((1, 0), repeat=k):  # 1 stim, 0 inhib
            if mode == "neuron" and not any(signs):
                continue
            tt = []
            for a in range(1 << k):
                on = [(a >> i) & 1 for i in range(k)]
                stim = any(o and s for o, s in zip(on, signs))
                inhib = any(o and not s for o, s in zip(on, signs))
                tt.append(int(stim and not inhib))
            tables.append(tuple(tt))
        return tuple(tables)

    raise ValueError(f"unknown equation mode {mode!r}")


def iter_sems(n: int, pa, mode: str) -> Iterator[SEM]:
    choices = [truth_tables(len(pa[v]), mode) if pa[v] else (None,)
               for v in range(n)]
    return itertools.product(*choices)


def is_standard_neuron_sem(sem: SEM, parents) -> bool:
    """Return whether every endogenous equation is a standard ND equation."""
    return all(
        tt is None or tt in truth_tables(len(parents[v]), "neuron")
        for v, tt in enumerate(sem)
    )


def relabel_sem(n: int, edges: Edges, pa, tts: SEM,
                perm: tuple[int, ...]) -> tuple[Edges, SEM]:
    """Apply the renaming v -> perm[v] to an SEM. Values are unchanged;
    the truth table is permuted because the sorted parent order may change."""
    new_tts: list[Optional[TruthTable]] = [None] * n
    for v in range(n):
        tt = tts[v]
        if tt is None:
            continue
        old_pa = pa[v]
        new_pa = sorted(perm[p] for p in old_pa)
        pos = [new_pa.index(perm[p]) for p in old_pa]
        k = len(old_pa)
        new_tt = [0] * (1 << k)
        for a in range(1 << k):
            b = 0
            for i in range(k):
                if a >> i & 1:
                    b |= 1 << pos[i]
            new_tt[b] = tt[a]
        new_tts[perm[v]] = tuple(new_tt)
    return relabel_edges(edges, perm), tuple(new_tts)


def evaluate(pa, order, tts: SEM, context: int) -> int:
    """Actual world as a bitmask, given the exogenous values in `context`."""
    world = context
    for v in order:
        tt = tts[v]
        if tt is None:
            continue
        a = 0
        for i, p in enumerate(pa[v]):
            if world >> p & 1:
                a |= 1 << i
        if tt[a]:
            world |= 1 << v
    return world


# --------------------------------------------------------------------------
# Queries
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Query:
    X: int              # bitmask of putative causes
    Y: int              # effect (endogenous node)
    ancestors_ok: bool  # filter (i): every conjunct is an ancestor of Y
    path_ok: bool       # filter (ii): every conjunct reaches Y avoiding the others


def reaches(children, src: int, dst: int, blocked: int) -> bool:
    stack, seen = [src], {src}
    while stack:
        u = stack.pop()
        if u == dst:
            return True
        for w in children[u]:
            if w not in seen and not (blocked >> w & 1):
                seen.add(w)
                stack.append(w)
    return False


def candidate_queries(n: int, pa, mode: str) -> list[Query]:
    """mode: 'all' | 'ancestors' (filter i) | 'relevant' (filters i and ii)."""
    children = [[] for _ in range(n)]
    for v in range(n):
        for p in pa[v]:
            children[p].append(v)

    out = []
    for Y in range(n):
        if not pa[Y]:  # exogenous variables cannot be effects
            continue
        others = [v for v in range(n) if v != Y]
        for r in range(1, len(others) + 1):
            for Xs in itertools.combinations(others, r):
                X = sum(1 << x for x in Xs)
                anc = all(reaches(children, x, Y, 0) for x in Xs)
                path = all(reaches(children, x, Y, X & ~(1 << x)) for x in Xs)
                if mode == "ancestors" and not anc:
                    continue
                if mode == "relevant" and not path:
                    continue
                out.append(Query(X, Y, anc, path))
    return out


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

@dataclass
class Instance:
    structure: int
    edges: Edges
    parents: tuple
    sem: SEM
    context: int
    query: Query
    world: int
    orbit_size: int    # labeled instances in the class  (= n!/|Stab|)
    weight_named: int  # instances in the class within one naming (= |Aut|/|Stab|)

    def describe(self) -> str:
        n = len(self.sem)
        val = lambda v: (self.world >> v) & 1
        eqs = "; ".join(
            f"{LETTERS[v]} := {format_function(tt, self.parents[v])}"
            for v, tt in enumerate(self.sem) if tt is not None)
        ctx = ", ".join(f"{LETTERS[u]}={val(u)}"
                        for u in range(n) if self.sem[u] is None)
        X = " ∧ ".join(f"{LETTERS[x]}={val(x)}"
                       for x in range(n) if self.query.X >> x & 1)
        Y = self.query.Y
        return (f"{eqs}  |  {ctx}  |  Is {X} a cause of {LETTERS[Y]}={val(Y)}?"
                f"  [orbit {self.orbit_size}, named weight {self.weight_named}]")


def format_function(tt: TruthTable, parents) -> str:
    if all(tt):
        return "1"
    if not any(tt):
        return "0"
    terms = []
    for a, out in enumerate(tt):
        if out:
            lits = [LETTERS[p] if a >> i & 1 else "¬" + LETTERS[p]
                    for i, p in enumerate(parents)]
            terms.append("∧".join(lits))
    if len(terms) == 1:
        return terms[0]
    return " ∨ ".join(f"({t})" if "∧" in t else t for t in terms)


@dataclass
class StructureStats:
    n: int
    structure: int
    edges: Edges          # edges of the representative naming
    aut: int              # |Aut(G)|
    labelings: int        # n!/|Aut(G)|
    contexts: int
    queries: int
    sems: int             # SEMs in one naming
    sem_orbits: int       # SEMs up to renaming
    named_instances: int  # instances in one naming (the draft's unreduced count)
    labeled_instances: int
    orbits: int


# --------------------------------------------------------------------------
# Main enumeration
# --------------------------------------------------------------------------

def enumerate_vignettes(n: int, equations: str = "boolean",
                        queries: str = "relevant", verify: bool = True):
    """Return (representatives, per-structure statistics).

    Every orbit of a structure G has members on every labeling of G, so all
    orbits are discovered on the first labeling. With verify=True all other
    labelings are still generated and checked against the orbits; this is
    the "generate everything, deduplicate at the end" pipeline. With
    verify=False only the first labeling is enumerated, which is faster and
    gives identical results.
    """
    n_fact = math.factorial(n)
    perms = list(itertools.permutations(range(n)))  # perms[0] is the identity
    mask_img = [[relabel_mask(m, p) for m in range(1 << n)] for p in perms]

    groups: dict[Edges, list[Edges]] = defaultdict(list)
    for edges in labeled_connected_dags(n):
        canon = min(relabel_edges(edges, p) for p in perms)
        groups[canon].append(edges)

    def encode(sid: int, ctx: int, X: int, Y: int) -> int:
        return ((((sid << n) | ctx) << n) | X) * n + Y

    instances: list[Instance] = []
    stats: list[StructureStats] = []

    for s_idx, canon in enumerate(sorted(groups, key=lambda e: (len(e), e))):
        labelings = sorted(groups[canon],
                           key=lambda e: conventional_naming_key(n, e))
        aut = n_fact // len(labelings)

        seen: set[int] = set()      # encoded labeled instances already covered
        sem_id: dict = {}           # interned labeled SEMs -> small ints
        intern = lambda s: sem_id.setdefault(s, len(sem_id))

        labeled = named = n_sems = sem_orbits = 0
        n_ctx = n_q = 0
        first_instance = len(instances)

        for li, edges in enumerate(labelings):
            if li > 0 and not verify:
                break
            pa = parents_of(n, edges)
            order = topological_order(n, edges)
            exo = [v for v in range(n) if not pa[v]]
            contexts = [sum(b << u for b, u in zip(bits, exo))
                        for bits in itertools.product((0, 1), repeat=len(exo))]
            qs = candidate_queries(n, pa, queries)
            if li == 0:
                n_ctx, n_q = len(contexts), len(qs)

            for tts in iter_sems(n, pa, equations):
                sem = (edges, tts)
                imgs = None
                if sem not in sem_id:  # new SEM up to renaming
                    sem_orbits += 1
                    imgs = [intern(relabel_sem(n, edges, pa, tts, p))
                            for p in perms]
                sid = sem_id[sem]
                if li == 0:
                    n_sems += 1

                for c in contexts:
                    world = None
                    for q in qs:
                        labeled += 1
                        if li == 0:
                            named += 1
                        if encode(sid, c, q.X, q.Y) in seen:
                            continue
                        # new class: generate its full orbit under S_n
                        if imgs is None:
                            imgs = [intern(relabel_sem(n, edges, pa, tts, p))
                                    for p in perms]
                        orbit = {encode(imgs[i], mask_img[i][c],
                                        mask_img[i][q.X], perms[i][q.Y])
                                 for i in range(n_fact)}
                        seen.update(orbit)
                        if world is None:
                            world = evaluate(pa, order, tts, c)
                        assert len(orbit) % len(labelings) == 0
                        instances.append(Instance(
                            structure=s_idx, edges=edges, parents=pa, sem=tts,
                            context=c, query=q, world=world,
                            orbit_size=len(orbit),
                            weight_named=len(orbit) // len(labelings)))

        group = instances[first_instance:]
        labeled_total = named * len(labelings)
        if verify:
            assert labeled == labeled_total == len(seen)
        assert sum(r.orbit_size for r in group) == labeled_total
        assert sum(r.weight_named for r in group) == named

        stats.append(StructureStats(
            n=n, structure=s_idx, edges=labelings[0], aut=aut,
            labelings=len(labelings), contexts=n_ctx, queries=n_q,
            sems=n_sems, sem_orbits=sem_orbits, named_instances=named,
            labeled_instances=labeled_total, orbits=len(group)))

    return instances, stats


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def edge_string(edges: Edges) -> str:
    return ", ".join(f"{LETTERS[u]}→{LETTERS[v]}" for u, v in edges)


def print_summary(n: int, stats: list[StructureStats]) -> None:
    print(f"\n=== n = {n} ===")
    header = (f"{'#':>3} {'edges':<28} {'|Aut|':>5} {'lab.':>5} {'ctx':>4} "
              f"{'qry':>4} {'SEMs':>11} {'named inst':>11} "
              f"{'labeled inst':>13} {'orbits':>9}")
    print(header)
    print("-" * len(header))
    for s in stats:
        print(f"{s.structure:>3} {edge_string(s.edges):<28} {s.aut:>5} "
              f"{s.labelings:>5} {s.contexts:>4} {s.queries:>4} "
              f"{f'{s.sems}→{s.sem_orbits}':>11} {s.named_instances:>11,} "
              f"{s.labeled_instances:>13,} {s.orbits:>9,}")
    tot = lambda attr: sum(getattr(s, attr) for s in stats)
    sems = f"{tot('sems')}→{tot('sem_orbits')}"
    print("-" * len(header))
    print(f"{'':>3} {'total':<28} {'':>5} {tot('labelings'):>5} "
          f"{tot('contexts'):>4} {tot('queries'):>4} {sems:>11} "
          f"{tot('named_instances'):>11,} {tot('labeled_instances'):>13,} "
          f"{tot('orbits'):>9,}")


def structure_id(n: int, index: int) -> str:
    """Return a stable identifier for a structure within an n-variable space."""
    return f"{n}.{index + 1:02d}"


def _letters(values: list[int] | tuple[int, ...]) -> str:
    return "".join(LETTERS[v] for v in values)


def _edge_string_csv(edges: Edges) -> str:
    return ", ".join(f"{LETTERS[u]}->{LETTERS[v]}" for u, v in edges)


def _sem_string(sem: SEM) -> str:
    return "|".join(
        f"{LETTERS[v]}:{''.join(map(str, tt))}"
        for v, tt in enumerate(sem) if tt is not None
    )


def _write_csv(path: str, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_csvs(
    output_dir: str,
    instances: list[Instance],
    stats: list[StructureStats],
    equations: str,
    queries: str,
) -> None:
    """Write one row per deduplicated vignette and supporting metadata."""
    os.makedirs(output_dir, exist_ok=True)
    stats_by_index = {(s.n, s.structure): s for s in stats}
    structure_rows = []
    sem_rows = []
    instance_rows = []
    summary_rows = []
    sem_ids: dict[tuple[int, int, SEM], str] = {}

    for stat in stats:
        sid = structure_id(stat.n, stat.structure)
        exo = [v for v in range(stat.n) if not parents_of(stat.n, stat.edges)[v]]
        endo = [v for v in range(stat.n) if v not in exo]
        structure_rows.append({
            "structure_id": sid,
            "n": stat.n,
            "edges": _edge_string_csv(stat.edges),
            "exogenous": _letters(exo),
            "endogenous": _letters(endo),
            "automorphisms": stat.aut,
            "labelings": stat.labelings,
            "contexts": stat.contexts,
            "queries": stat.queries,
            "sems": stat.sems,
            "sem_orbits": stat.sem_orbits,
            "named_instances": stat.named_instances,
            "labeled_instances": stat.labeled_instances,
            "vignettes": stat.orbits,
        })

    for instance_index, instance in enumerate(instances):
        n = len(instance.sem)
        stat = stats_by_index[(n, instance.structure)]
        sid = structure_id(n, instance.structure)
        sem_key = (n, instance.structure, instance.sem)
        if sem_key not in sem_ids:
            sem_id = f"{sid}:sem{sum(1 for key in sem_ids if key[:2] == (n, instance.structure)) + 1:05d}"
            sem_ids[sem_key] = sem_id
            sem_rows.append({
                "sem_id": sem_id,
                "structure_id": sid,
                "equations": _sem_string(instance.sem),
            })
        sem_id = sem_ids[sem_key]
        exo = [v for v, tt in enumerate(instance.sem) if tt is None]
        cause = [v for v in range(n) if instance.query.X >> v & 1]
        instance_rows.append({
            "instance_id": f"{sid}:v{instance_index + 1:06d}",
            "structure_id": sid,
            "sem_id": sem_id,
            "context": "".join(str((instance.context >> v) & 1) for v in exo),
            "world": "".join(str((instance.world >> v) & 1) for v in range(n)),
            "cause": "&".join(LETTERS[v] for v in cause),
            "cause_value": "".join(str((instance.world >> v) & 1) for v in cause),
            "effect": LETTERS[instance.query.Y],
            "effect_value": (instance.world >> instance.query.Y) & 1,
            "all_causes_ancestors": instance.query.ancestors_ok,
            "path_ok": instance.query.path_ok,
            "standard_neuron_diagram": is_standard_neuron_sem(
                instance.sem, instance.parents
            ),
            "orbit_size": instance.orbit_size,
            "weight_named": instance.weight_named,
        })

    for stat in stats:
        sid = structure_id(stat.n, stat.structure)
        summary_rows.append({
            "structure_id": sid,
            "n": stat.n,
            "vignettes": stat.orbits,
            "named_instances": stat.named_instances,
            "labeled_instances": stat.labeled_instances,
        })

    _write_csv(os.path.join(output_dir, "structures.csv"), structure_rows)
    _write_csv(os.path.join(output_dir, "sems.csv"), sem_rows)
    _write_csv(os.path.join(output_dir, "instances.csv"), instance_rows)
    _write_csv(os.path.join(output_dir, "summary.csv"), summary_rows)
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "variables": sorted({stat.n for stat in stats}),
            "equations": equations,
            "queries": queries,
            "deduplicated_vignettes": len(instances),
            "definition": "one row per instance orbit under variable renaming",
        }, handle, indent=2)


def generate(
    max_variables: int = 4,
    equations: str = "boolean",
    queries: str = "ancestors",
    verify: bool = True,
    output_dir: str | None = None,
) -> tuple[list[Instance], list[StructureStats]]:
    """Generate the deduplicated vignette space, optionally writing CSV files."""
    all_instances: list[Instance] = []
    all_stats: list[StructureStats] = []
    for n in range(2, max_variables + 1):
        instances, stats = enumerate_vignettes(
            n, equations=equations, queries=queries, verify=verify
        )
        all_instances.extend(instances)
        all_stats.extend(stats)
    if output_dir:
        write_csvs(output_dir, all_instances, all_stats, equations, queries)
    return all_instances, all_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-variables", type=int, choices=(2, 3, 4, 5), default=4)
    parser.add_argument("--equations", choices=("boolean", "boolean_all", "neuron", "neuron_all"),
                        default="boolean")
    parser.add_argument("--queries", choices=("all", "ancestors", "relevant"), default="ancestors")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "generated"),
    )
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    instances, stats = generate(
        max_variables=args.max_variables,
        equations=args.equations,
        queries=args.queries,
        verify=not args.no_verify,
        output_dir=args.output_dir,
    )
    for n in range(2, args.max_variables + 1):
        print_summary(n, [s for s in stats if s.n == n])
    print(f"\nDeduplicated vignettes: {len(instances):,}")
