"""Maximum-mass tree with deterministic rule and split ties.

The best tree is the first row of the forest's single canonical ranking, so it
is always identical to ``ranked_trees(forest, 1)[0]`` and to the first row of
any larger request.  Ties resolve through the canonical per-rule probability
tuple and the root-down, left-before-right whole-tree key rather than chart
publication order.
"""
from .kbest import canonical_ranks
from .pairs import LOG_SCORE, TREE
from .root import root_node


def best_tree(forest, start=None):
    root = root_node(forest, start)
    row = canonical_ranks(forest)[root][0]
    return row[LOG_SCORE], row[TREE]
