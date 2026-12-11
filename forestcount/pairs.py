"""Shared ranking coordinates for whole-tree derivation order.

A ranking row is a ``(log_score, mass_tuple, tree_key, tree)`` tuple:

* ``log_score`` -- the grammar log weight of the whole tree, the value
  published under the existing query contract;
* ``mass_tuple`` -- the descending-sorted tuple of every rule's negative log
  probability in the tree.  Its lexicographic order is the exact
  product-probability order of the original grammar, and because it is a
  multiset it is bit-for-bit identical for the same derivation regardless of
  how the chart groups subtrees, so every entry point orders it alike;
* ``tree_key`` -- a canonical whole-tree key built root-down and
  left-before-right from rule identities and split positions.

This module also holds the sorted-merge helpers used to combine the per-rule
mass tuples of two child derivations.
"""
from heapq import merge as _heapmerge

LOG_SCORE, MASS_TUPLE, TREE_KEY, TREE = range(4)


def merge_mass(left_mass, right_mass):
    """Merge two descending mass tuples into one descending tuple."""
    return tuple(_heapmerge(left_mass, right_mass, reverse=True))


def add_rule_mass(mass_tuple, neg_log_probability):
    """Insert one rule's negative log probability into the descending tuple."""
    return tuple(_heapmerge((neg_log_probability,), mass_tuple, reverse=True))
