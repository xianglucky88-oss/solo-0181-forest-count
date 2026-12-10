"""Intersect a packed syntax forest with bottom-up derivation states."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from .packed import Edge, Forest
from .parse_budget import ParseBudget


@dataclass(frozen=True, slots=True)
class Intersection:
    forest: Forest
    source: Forest
    automaton: object
    roots: tuple[tuple[int, int, tuple[str, int]], ...]


def intersect(forest, automaton, *, edge_limit=120_000, probe_limit=600_000, start=None):
    automaton.validate_grammar(forest.grammar)
    limits = ParseBudget(edge_limit, probe_limit)
    chart = {}
    available = {}
    for (i, j), cell in forest.chart.items():
        output = defaultdict(list)
        for symbol, edges in cell.items():
            states = set()
            for edge in edges:
                candidates = tuple(available.get(child, ()) for child in edge.children)
                for pair in product(*candidates):
                    limits.probe()
                    target = automaton.table.get((edge.key, pair))
                    if target is None:
                        continue
                    limits.edge()
                    children = tuple((a, b, (label, state))
                                     for (a, b, label), state in zip(edge.children, pair))
                    output[symbol, target].append(Edge(edge.key, edge.weight, children))
                    states.add(target)
            if states:
                available[i, j, symbol] = tuple(sorted(states))
        if output:
            chart[i, j] = MappingProxyType({key: tuple(edges) for key, edges in output.items()})
    end = len(forest.tokens)
    label = forest.grammar.start if start is None else start
    roots = tuple((0, end, (label, state)) for state in available.get((0, end, label), ()))
    return Intersection(Forest(forest.tokens, forest.grammar, MappingProxyType(chart), limits.edges, limits.probes),
                        forest, automaton, roots)
