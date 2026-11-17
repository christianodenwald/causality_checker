import itertools
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .ac_conditions import check_ac1


Edge = Tuple[str, str]
Network = frozenset[Edge]


def _generate_paths(
    children_map: Dict[str, List[str]], # dict of parent -> list of children
    start: str,
    target: str,
) -> List[List[Edge]]:
    """Return all simple directed paths from ``start`` to ``target``."""

    paths: List[List[Edge]] = []

    # DFS to find all paths
    def visit(current: str, visited: Set[str], path: List[Edge]) -> None:
        if current == target:
            paths.append(path.copy())
            return
        for child in children_map.get(current, []):
            if child in visited:
                continue
            visit(child, visited | {child}, path + [(current, child)])

    visit(start, {start}, [])
    return paths


def _generate_networks_for_cause_tuple(
    children_map: Dict[str, List[str]],
    cause_variables: List[str],
    effect_variable: str,
) -> List[Network]:
    """Generate unions of paths with one non-empty path set per cause."""
    per_cause: List[List[Network]] = [] # list of lists of networks, one list per cause variable
    # For each cause variable, generate all paths to the effect variable and create networks from combinations of those paths
    for cause_variable in cause_variables:
        paths = _generate_paths(children_map, cause_variable, effect_variable)
        options: Set[Network] = set()
        for size in range(1, len(paths) + 1):
            for selected in itertools.combinations(paths, size):
                options.add(frozenset(edge for path in selected for edge in path))
        if not options:
            return []
        per_cause.append(list(options))

    networks: Set[Network] = set()
    for selection in itertools.product(*per_cause):
        networks.add(frozenset(edge for network in selection for edge in network))
    # todo: assert that all causes are connected to the effect in each network
    # todo: could filter out non-minimal networks here
    return list(networks)


def _parents_in_network(network: Network) -> Dict[str, Set[str]]:
    """turns a set of edges into a parent map"""
    parents: Dict[str, Set[str]] = {}
    for parent, child in network:
        parents.setdefault(child, set()).add(parent)
    return parents


def _evaluate_structural_equation(
    vignette: Any,
    variable: str,
    values: Dict[str, int],
) -> int:
    equation = vignette.equations.get(variable)
    if equation is None:
        raise ValueError(f"Structural equation for {variable} required.")
    return int(equation(values))


def _local_dependence(
    vignette: Any,
    variable: str,
    network_parents: Set[str],
    contrasts: Dict[str, int],
) -> bool:
    """Check Gallow's local dependence condition for one network variable."""
    #todo check if this is correct
    actual_values = dict(vignette.values_in_example)
    contrast_values = dict(actual_values)
    for parent in network_parents:
        if parent not in contrasts:
            return False
        contrast_values[parent] = contrasts[parent]

    actual_result = _evaluate_structural_equation(vignette, variable, actual_values)
    contrast_result = _evaluate_structural_equation(vignette, variable, contrast_values)
    return (
        actual_result == vignette.values_in_example[variable]
        and contrast_result == contrasts[variable]
    )


def _is_more_deviant(vignette: Any, variable: str, value: int, contrast: int) -> bool:
    """Use the dataset's default-value encoding as Gallow's deviance ordering."""
    ordered_pairs = getattr(vignette, "deviance_pairs", {}).get(variable)
    if ordered_pairs is not None:
        return (value, contrast) in ordered_pairs

    # todo: implement more general ordering in whole codebase
    # if no defaults are specified, assume 0 is the default value
    defaults = vignette.default_values.get(variable)
    if not defaults:
        defaults = [0]
    return value not in defaults and contrast in defaults


def _network_parents_and_nodes(network: Network) -> Tuple[Dict[str, Set[str]], Set[str]]:
    """Return the parent map and node set for a network."""
    parents = _parents_in_network(network)
    nodes = set(parents)
    nodes.update(parent for edge in network for parent in edge[:1])
    return parents, nodes


def _departure_return_pairs(
    vignette: Any,
    network: Network,
) -> Set[Tuple[str, str]]:
    """Find network departure/return pairs with an omitted route between them."""
    _, nodes = _network_parents_and_nodes(network)

    pairs: Set[Tuple[str, str]] = set()
    for departure in nodes:
        for return_variable in nodes - {departure}:
            all_paths = _generate_paths(
                vignette.children, departure, return_variable
            )
            if any(not any(edge in network for edge in path) for path in all_paths):
                pairs.add((departure, return_variable))
    return pairs


def _is_causal_network(
    vignette: Any,
    network: Network,
    cause_variables: List[str],
    effect_variable: str,
    deviant_endpoints: Set[str] | frozenset[str] = frozenset(),
) -> Optional[Dict[str, Any]]:
    parents, nodes = _network_parents_and_nodes(network)
    ordered_nodes = sorted(nodes)
    contrasts_by_variable: Dict[str, List[int]] = {}
    for variable in ordered_nodes:
        # A contrast may equal the actual value. The effect is restricted
        # separately below to require a distinct contrast.
        contrasts_by_variable[variable] = list(vignette.ranges[variable])

    departure_return_variables = {
        variable
        for pair in _departure_return_pairs(vignette, network)
        for variable in pair
    }
    must_be_deviant = departure_return_variables | set(deviant_endpoints)

    # Iterate over all combinations of contrasts for the network variables
    for contrast_values in itertools.product(
        *(contrasts_by_variable[variable] for variable in ordered_nodes)
    ):
        contrasts = dict(zip(ordered_nodes, contrast_values))
        if contrasts[effect_variable] == vignette.values_in_example[effect_variable]:
            continue

        # Check local dependence for all non-cause variables in the network
        valid = True
        for variable in nodes - set(cause_variables):
            if not _local_dependence(
                vignette, variable, parents.get(variable, set()), contrasts
            ):
                valid = False
                break
        if not valid:
            continue

        if any(
            not _is_more_deviant(
                vignette,
                variable,
                vignette.values_in_example[variable],
                contrasts[variable],
            )
            for variable in must_be_deviant
        ):
            continue

        return {
            "network": network,
            "contrasts": contrasts,
        }
    return None


def _has_proper_causal_subnetwork(
    vignette: Any,
    network: Network,
    cause_variables: List[str],
    effect_variable: str,
) -> bool:
    """Check minimality condition over subnetworks and cause subtuples."""
    for size in range(1, len(cause_variables) + 1):
        for subset in itertools.combinations(cause_variables, size):
            for candidate in _generate_networks_for_cause_tuple(
                vignette.children, list(subset), effect_variable
            ):
                if not candidate < network:
                    continue
                if _is_causal_network(
                    vignette, candidate, list(subset), effect_variable
                ):
                    return True
    return False


def _evaluate_gallow_variant(
    theory_variant: str,
    vignette: Any,
    query: Any,
    cause_variables: List[str],
    cause_values: List[int],
    effect_variable: str,
    effect_value: int,
    subset_is_cause: Callable[[List[str], List[int]], bool],
    deviant_endpoints: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    del query, subset_is_cause

    ac1_violation = check_ac1(
        vignette=vignette,
        cause_variables=cause_variables,
        cause_values=cause_values,
        effect_variable=effect_variable,
        effect_value=effect_value,
    )
    if ac1_violation:
        return {
            "terminal": True,
            "result": False,
            "witness": None,
            "details": ac1_violation,
        }

    if not hasattr(vignette, "children") or not isinstance(vignette.children, dict):
        return {
            "terminal": True,
            "result": None,
            "witness": None,
            "details": "Gallow theories require `vignette.children` adjacency map.",
        }

    if theory_variant not in {"gallow", "gallow_productive"}:
        raise ValueError(f"Unknown Gallow variant: {theory_variant}")

    networks = _generate_networks_for_cause_tuple(
        vignette.children, cause_variables, effect_variable
    )
    for network in networks:
        witness = _is_causal_network(
            vignette,
            network,
            cause_variables,
            effect_variable,
            deviant_endpoints=deviant_endpoints or frozenset(),
        )
        if witness is None:
            continue
        if _has_proper_causal_subnetwork(
            vignette, network, cause_variables, effect_variable
        ):
            continue

        return {
            "terminal": False,
            "result": True,
            "witness": (
                f"Network={sorted(network)}, "
                f"Contrasts={witness['contrasts']}"
            ),
            "details": None,
        }

    return {
        "terminal": False,
        "result": False,
        "witness": None,
        "details": None,
    }


def evaluate_gallow(
    vignette: Any,
    query: Any,
    cause_variables: List[str],
    cause_values: List[int],
    effect_variable: str,
    effect_value: int,
    subset_is_cause: Callable[[List[str], List[int]], bool],
    deviant_endpoints: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Evaluate Gallow causation with an optional endpoint deviance constraint."""
    return _evaluate_gallow_variant(
        theory_variant="gallow",
        vignette=vignette,
        query=query,
        cause_variables=cause_variables,
        cause_values=cause_values,
        effect_variable=effect_variable,
        effect_value=effect_value,
        subset_is_cause=subset_is_cause,
        deviant_endpoints=deviant_endpoints,
    )


def evaluate_gallow_productive(
    vignette: Any,
    query: Any,
    cause_variables: List[str],
    cause_values: List[int],
    effect_variable: str,
    effect_value: int,
    subset_is_cause: Callable[[List[str], List[int]], bool],
) -> Dict[str, Any]:
    return _evaluate_gallow_variant(
        theory_variant="gallow_productive",
        vignette=vignette,
        query=query,
        cause_variables=cause_variables,
        cause_values=cause_values,
        effect_variable=effect_variable,
        effect_value=effect_value,
        subset_is_cause=subset_is_cause,
        deviant_endpoints=set(cause_variables) | {effect_variable},
    )
