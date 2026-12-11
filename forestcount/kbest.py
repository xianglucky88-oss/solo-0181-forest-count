"""Exact bounded k-best derivation ranking.

Ranking uses three nested keys:

1. the log of the original-grammar tree probability, published under the
   existing query contract;
2. the canonical per-rule negative-log-probability tuple, whose lexicographic
   order is the exact whole-tree product order even when distinct probabilities
   round to one published log score and which is identical for the same tree in
   every forest;
3. a canonical whole-tree key built root-down and left-before-right from rule
   identities and split positions, fixing the order of genuinely equal-weight
   trees.

Two bounded strategies are used per node.  A node whose whole derivation set
fits in :data:`FULL_SORT_LIMIT` is enumerated and fully sorted, so the
non-separable tree-key tie-break is exact there.  A genuinely oversized node is
produced lazily with a best-first heap over its edges and the shared child
prefixes; the numeric coordinates are separable and monotone, so the explored
prefix is exact and the work stays linear in the candidate budget rather than
quadratic in the full Cartesian product.

One canonical ranking at :data:`MAX_RANK` depth is cached per forest and sliced
for every request, so the best tree, k-best prefixes and filtered candidates all
share a single order and smaller requests are nested prefixes of larger ones.
"""
from heapq import heappop, heappush, merge
from itertools import islice
from math import fsum, log
from .pairs import LOG_SCORE, MASS_TUPLE, TREE_KEY, TREE, add_rule_mass, merge_mass
from .root import root_node
from .tree import make_tree

MAX_RANK = 32
# Nodes up to this many derivations are fully enumerated and sorted, which keeps
# the tree-key tie-break exact; beyond it the linear lazy heap is used so a
# single highly ambiguous node cannot make ranking quadratic.
FULL_SORT_LIMIT = 256
_CANONICAL = {}


def clear_rank_cache(forest=None):
    """Drop cached canonical rankings, for one forest or for all forests."""
    if forest is None:
        _CANONICAL.clear()
    else:
        _CANONICAL.pop(forest.token, None)


def ranked_trees(forest, k, start=None):
    _check_rank_budget(forest, k)
    root = root_node(forest, start)
    return tuple((row[LOG_SCORE], row[TREE]) for row in canonical_ranks(forest)[root][:k])


def canonical_ranks(forest):
    """Return the shared per-node ranking capped at :data:`MAX_RANK`."""
    ranks = _CANONICAL.get(forest.token)
    if ranks is None:
        ranks = _rank_nodes(forest, MAX_RANK)
        _CANONICAL[forest.token] = ranks
    return ranks


def _check_rank_budget(forest, k):
    if type(k) is not int or not 1 <= k <= MAX_RANK or k * forest.edges > 400_000:
        raise ValueError('ranked tree budget exceeded')


def _rank_nodes(forest, k):
    ranks = {}
    counts = {}
    for (i, j), cell in forest.chart.items():
        for symbol, edges in cell.items():
            node = (i, j, symbol)
            count = _true_count(edges, ranks, counts)
            counts[node] = count
            # Fully sort nodes whose whole derivation set is cheap to hold, so
            # the non-separable tree-key tie-break is exact; genuinely oversized
            # nodes fall back to the linear lazy heap.
            if count <= FULL_SORT_LIMIT:
                ranks[node] = _full_ranks(forest, node, edges, ranks, k)
            else:
                ranks[node] = _lazy_ranks(forest, node, edges, ranks, k)
    return ranks


def _true_count(edges, ranks, counts):
    """Exact derivation count of a node from its child nodes' true counts."""
    total = 0
    for edge in edges:
        if not edge.children:
            total += 1
        else:
            total += counts[edge.children[0]] * counts[edge.children[1]]
    return total


def _full_ranks(forest, node, edges, ranks, k):
    candidates = []
    for edge in edges:
        candidates.extend(_edge_rows(forest, node, edge, ranks))
    candidates.sort(key=_row_order)
    return tuple(candidates[:k])


def _lazy_ranks(forest, node, edges, ranks, k):
    if not edges:
        return ()
    streams = [_edge_stream(forest, node, edge, ranks) for edge in edges]
    # The separable numeric key keeps every stream monotonically ordered, which
    # the stable merge requires; exact tree-key ties are resolved in the fully
    # sorted small-node path, and oversized-node ties stay deterministic by the
    # packed edge order.
    return tuple(islice(merge(*streams, key=_numeric_order), k))


def _edge_stream(forest, node, edge, ranks):
    neg_log = -log(forest.grammar.by_key[edge.key].probability)
    if not edge.children:
        yield edge.weight, add_rule_mass((), neg_log), (edge.key, ()), make_tree(forest, node, edge, ())
        return

    left, right = ranks[edge.children[0]], ranks[edge.children[1]]
    split = edge.children[0][1]
    heap = [(_pair_numeric(edge, neg_log, split, left[0], right[0]), 0, 0)]
    visited = {(0, 0)}
    while heap:
        _, a, b = heappop(heap)
        yield _combine(forest, edge, neg_log, node, split, left[a], right[b])
        for na, nb in ((a + 1, b), (a, b + 1)):
            if na < len(left) and nb < len(right) and (na, nb) not in visited:
                visited.add((na, nb))
                heappush(heap, (_pair_numeric(edge, neg_log, split, left[na], right[nb]), na, nb))


def _edge_rows(forest, node, edge, ranks):
    neg_log = -log(forest.grammar.by_key[edge.key].probability)
    if not edge.children:
        yield edge.weight, add_rule_mass((), neg_log), (edge.key, ()), make_tree(forest, node, edge, ())
        return
    split = edge.children[0][1]
    for lrow in ranks[edge.children[0]]:
        for rrow in ranks[edge.children[1]]:
            yield _combine(forest, edge, neg_log, node, split, lrow, rrow)


def _row_order(row):
    """Full canonical order, used when a node is enumerated and fully sorted."""
    return (-row[LOG_SCORE], row[MASS_TUPLE], row[TREE_KEY])


def _numeric_order(row):
    """Separable numeric order, safe for stable merging of lazy streams."""
    return (-row[LOG_SCORE], row[MASS_TUPLE])


def _pair_numeric(edge, neg_log, split, lrow, rrow):
    log_score = fsum((edge.weight, lrow[LOG_SCORE], rrow[LOG_SCORE]))
    mass_tuple = add_rule_mass(merge_mass(lrow[MASS_TUPLE], rrow[MASS_TUPLE]), neg_log)
    return (-log_score, mass_tuple)


def _combine(forest, edge, neg_log, node, split, lrow, rrow):
    log_score = fsum((edge.weight, lrow[LOG_SCORE], rrow[LOG_SCORE]))
    mass_tuple = add_rule_mass(merge_mass(lrow[MASS_TUPLE], rrow[MASS_TUPLE]), neg_log)
    tree_key = (edge.key, split, lrow[TREE_KEY], rrow[TREE_KEY])
    tree = make_tree(forest, node, edge, (lrow[TREE], rrow[TREE]))
    return log_score, mass_tuple, tree_key, tree
