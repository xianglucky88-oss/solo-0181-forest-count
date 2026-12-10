"""Conditional tree draws including all hidden derivation choices."""
from math import exp
from random import Random
from .tree import make_tree

def sample_tree(result, seed):
    rng = Random(seed)
    def draw(node):
        i, j, label = node
        edges = result.forest.chart[i, j][label]
        weights = [exp(e.weight + sum(result.interior[c] for c in e.children) - result.interior[node]) for e in edges]
        edge = rng.choices(edges, weights, k=1)[0]
        return make_tree(result.forest, node, edge, tuple(draw(c) for c in edge.children))
    return draw(result.root)
