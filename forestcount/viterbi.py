"""Maximum-mass tree with deterministic rule and split ties."""
from .root import root_node
from .tree import make_tree

def best_tree(forest, start=None):
    root = root_node(forest, start)
    best = {}
    for (i, j), cell in forest.chart.items():
        for symbol, edges in cell.items():
            node = (i, j, symbol)
            def ordering(edge):
                score = edge.weight + sum(best[c][0] for c in edge.children)
                return -score, edge.key, edge.children
            edge = min(edges, key=ordering)
            best[node] = -ordering(edge)[0], make_tree(forest, node, edge, tuple(best[c][1] for c in edge.children))
    return best[root]
