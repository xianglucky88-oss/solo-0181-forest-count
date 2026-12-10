"""CYK construction with mask-aware split and topological publication."""
from collections import defaultdict
from types import MappingProxyType
from .cells import spans
from .masks import Constraints
from .packed import Edge, Forest
from .parse_budget import ParseBudget

def parse(grammar, tokens, constraints=None, edge_limit=100_000, probe_limit=500_000):
    tokens = tuple(tokens)
    if not 1 <= len(tokens) <= 192 or any(not isinstance(t, str) or not t for t in tokens):
        raise ValueError('expected 1 to 192 nonempty text tokens')
    constraints = constraints if constraints is not None else Constraints()
    constraints.validate(len(tokens))
    budget = ParseBudget(edge_limit, probe_limit)
    chart = {}
    for i, j in spans(len(tokens)):
        if not constraints.span(i, j):
            continue
        cell = defaultdict(list)
        for parent, edge in _alternatives(grammar.indexed, chart, tokens, constraints, budget, i, j):
            if constraints.label(i, j, parent):
                budget.edge()
                cell[parent].append(edge)
        if cell:
            chart[i, j] = MappingProxyType({sym: tuple(edges) for sym, edges in cell.items()})
    return Forest(tokens, grammar, MappingProxyType(chart), budget.edges, budget.probes)

def _alternatives(index, chart, tokens, constraints, budget, i, j):
    if j == i + 1:
        for rule, weight in index.lexical.get(tokens[i], ()):
            yield rule.parent, Edge(rule.key, weight)
        return
    for k in range(i + 1, j):
        if not constraints.split(i, k, j):
            continue
        for left in chart.get((i, k), ()):
            for right in chart.get((k, j), ()):
                budget.probe()
                for rule, weight in index.binary.get((left, right), ()):
                    yield rule.parent, Edge(rule.key, weight, ((i, k, left), (k, j, right)))
