"""Conditional tree draws including all hidden derivation choices."""
from math import exp
from random import Random
from .tree import make_tree


def sample_tree(result, seed):
    return _draw_subtree(result, result.root, Random(seed))


def _draw_subtree(result, node, rng):
    i, j, label = node
    edges = result.forest.chart[i, j][label]
    weights = [exp(edge.weight + sum(result.interior[child] for child in edge.children)
                   - result.interior[node]) for edge in edges]
    edge = rng.choices(edges, weights, k=1)[0]
    children = tuple(_draw_subtree(result, child, rng) for child in edge.children)
    return make_tree(result.forest, node, edge, children)
