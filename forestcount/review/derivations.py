"""Exhaustive but bounded enumeration of complete forest derivations."""
from math import exp

from ..logmass import ZERO


def edge_weight(forest, tree):
    """Log weight of the production that produced ``tree``."""
    i, j, label = tree.span[0], tree.span[1], tree.symbol
    for edge in forest.chart[i, j][label]:
        if edge.key == tree.rule:
            return edge.weight
    raise KeyError(tree.rule)


def log_tree_posterior(tree, post):
    """Log posterior probability of a complete tree."""
    weight = 0.0
    stack = [tree]
    while stack:
        current = stack.pop()
        weight += edge_weight(post.forest, current)
        stack.extend(current.children)
    return weight - post.log_mass


def tree_posterior(tree, post):
    """Probability of one complete tree under a normalized forest posterior."""
    if post.log_mass == ZERO:
        raise ValueError('posterior has no mass')
    return exp(log_tree_posterior(tree, post))


def enumerate_trees(forest, root, edge_rows=None, make_tree=None, limit=None):
    """Yield complete :class:`~forestcount.tree.Tree` derivations root-first.

    Enumeration is depth-first and left-child-first. ``edge_rows`` is an
    optional node->ordered edge cache used to share work with identity code.
    """
    if make_tree is None:
        from ..tree import make_tree
    if edge_rows is None:
        edge_rows = _edge_rows(forest)
    produced = 0

    def build(node):
        nonlocal produced
        i, j, label = node
        for edge in edge_rows[node]:
            if not edge.children:
                yield make_tree(forest, node, edge, ())
                continue
            left_node, right_node = edge.children
            for left in build(left_node):
                for right in build(right_node):
                    yield make_tree(forest, node, edge, (left, right))

    for tree in build(root):
        yield tree
        produced += 1
        if limit is not None and produced >= limit:
            return


def _edge_rows(forest):
    cache = {}

    def rows(node):
        if node in cache:
            return cache[node]
        i, j, label = node
        current = tuple(forest.chart[i, j][label])
        cache[node] = current
        for edge in current:
            for child in edge.children:
                rows(child)
        return current

    for (i, j), cell in forest.chart.items():
        for label in cell:
            rows((i, j, label))
    return cache


def count_derivations(forest, root):
    """Count complete derivations without materializing the trees."""
    counts = {}

    def visit(node):
        if node in counts:
            return counts[node]
        i, j, label = node
        total = 0
        for edge in forest.chart[i, j][label]:
            ways = 1
            for child in edge.children:
                ways *= visit(child)
            total += ways
        counts[node] = total
        return total

    return visit(root)
