"""Adjoint expected rule usage over the mask-layered unary closure.

The inside pass solves, for every span and requirement mask, a linear system
``M x = b`` with ``M = I - A``.  The adjoint pass walks the same computation in
reverse: an adjoint vector ``lambda`` on a solution ``x`` is converted into an
adjoint ``v`` on the right-hand side by solving ``M^T v = lambda``.  Every
provenance term recorded during the inside pass then yields both its rule's
probability-weighted usage and the adjoint propagated to its dependencies
(binary child spans and smaller mask layers).

A rule appearing several times -- a unary rule used at many spans and mask
layers, or a binary rule at many splits -- contributes once per occurrence, so
the accumulated mass-weighted count reflects every appearance.  Dividing by the
root mass turns mass-weighted counts into conditional expected usage under the
distribution restricted to the finite, annotation-satisfying derivations.
"""
from math import fsum

from .linearsolve import solve_system
from .uinside import all_submasks


def _transpose(matrix):
    n = len(matrix)
    return [[matrix[r][c] for r in range(n)] for c in range(n)]


def unary_expectation(forest, closed, clock=None):
    """Return ``(root_mass, {rule_key: conditional expected usage})``."""
    records = forest.records
    length = len(forest.tokens)
    root_label = forest.grammar.start
    root_span = (0, length)
    if root_span not in records or root_label not in records[root_span].labels:
        raise ValueError("root span has no derivation")
    root_mass = closed[0, length, root_label]
    if root_mass <= 0.0:
        raise ValueError("cannot take expectations under zero root mass")
    node_adj = {}                                  # (i, j, label) -> mass adjoint
    count_mass = {rule.key: 0.0 for rule in forest.grammar.rules}

    for (i, j) in reversed(forest.span_order):
        record = records.get((i, j))
        if record is None:
            continue
        labels = record.labels
        n = len(labels)
        idx = {label: pos for pos, label in enumerate(labels)}
        full = record.required_mask
        lambdas = {mask: [0.0] * n for mask in all_submasks(full)}
        for pos, label in enumerate(labels):
            lambdas[full][pos] = node_adj.get((i, j, label), 0.0)
        # The root node's own inside mass is the quantity the likelihood tracks.
        if (i, j) == root_span:
            lambdas[full][idx[root_label]] += 1.0

        for mask in reversed(all_submasks(full)):
            matrix = record.matrices[mask]
            x = record.solutions[mask]
            if clock is not None:
                clock.tick(n)
            v = solve_system(_transpose(matrix), lambdas[mask], clock).x
            for pos, kind, payload, value in record.rhs_terms[mask]:
                if kind == "base":
                    edge = payload
                    count_mass[edge.rule_key] += v[pos] * value
                    for child in edge.children:
                        share = v[pos] * value / closed[child] if closed[child] > 0 else 0.0
                        node_adj[child] = node_adj.get(child, 0.0) + share
                elif kind == "unary-same":
                    key, weight, child_pos = payload
                    count_mass[key] += weight * v[pos] * x[child_pos]
                elif kind == "unary-cross":
                    key, weight, child_pos, residual = payload
                    count_mass[key] += v[pos] * value
                    lambdas[residual][child_pos] += v[pos] * weight

    expected = {key: fsum([count_mass[key]]) / root_mass for key in count_mass}
    return root_mass, expected
