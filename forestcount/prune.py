"""Filter alternatives by their original posterior, then remove dead roots."""
from types import MappingProxyType
from .marginals import alternatives
from .packed import Forest
from .root import root_node

def prune(result, minimum):
    if not 0 <= minimum <= 1:
        raise ValueError('invalid posterior threshold')
    retained = {(node, edge) for node, edge, score in alternatives(result) if score >= minimum}
    cells, reached = {}, set()
    for (i, j), cell in result.forest.chart.items():
        live = {}
        for symbol, edges in cell.items():
            node = (i, j, symbol)
            survivors = tuple(e for e in edges if (node, e) in retained and all(c in reached for c in e.children))
            if survivors:
                reached.add(node)
                live[symbol] = survivors
        if live:
            cells[i, j] = MappingProxyType(live)
    forest = Forest(result.forest.tokens, result.forest.grammar, MappingProxyType(cells),
                    sum(len(v) for cell in cells.values() for v in cell.values()), result.forest.probes)
    root_node(forest, result.root[2])
    return forest
