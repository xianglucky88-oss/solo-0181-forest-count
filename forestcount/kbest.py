"""Merge exact per-edge rank streams into ranked derivations."""
from heapq import merge
from itertools import islice
from .pairs import pair_prefix
from .root import root_node
from .tree import make_tree

def ranked_trees(forest, k, start=None):
    if type(k) is not int or not 1 <= k <= 32 or k * forest.edges > 400_000:
        raise ValueError('ranked tree budget exceeded')
    root = root_node(forest, start)
    ranks = {}
    for (i, j), cell in forest.chart.items():
        for symbol, alternatives in cell.items():
            node = (i, j, symbol)
            streams = [_edge_ranks(edge, ranks, k) for edge in alternatives]
            ranks[node] = tuple((-neg, make_tree(forest, node, edge, children))
                                for neg, _, edge, children in islice(
                                    merge(*streams, key=lambda row: (row[0], row[1], row[2].children)), k))
    return ranks[root]

def _edge_ranks(edge, ranks, k):
    if not edge.children:
        yield -edge.weight, edge.key, edge, ()
        return
    left, right = (ranks[c] for c in edge.children)
    for i, j in pair_prefix(left, right, k):
        score = (left[i][0] + right[j][0]) + edge.weight
        yield -score, edge.key, edge, (left[i][1], right[j][1])
