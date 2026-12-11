"""Bracket moments needed for expected micro-averaged F1.

Only labelled non-lexical spans participate, matching
:func:`forestcount.brackets.brackets` with its default ``lexical=False``.
Reference trees follow the per-sentence forest posterior and sentences are
independent, so bracket expectations are marginal sums of inside-outside
constituent probabilities.
"""
from math import fsum

from ..brackets import brackets as concrete_brackets
from ..marginals import constituents


def _allowed(label, labels):
    return labels is None or label in labels


def bracket_marginals(post, labels=None):
    """Map each labelled non-lexical span to its reference posterior marginal."""
    marginals = constituents(post)
    result = {}
    for node, probability in marginals.items():
        i, j, label = node
        if j - i > 1 and _allowed(label, labels):
            result[(i, j, label)] = probability
    return result


def expected_reference_count(post, labels=None):
    """Expected number of scored reference brackets for one sentence."""
    return fsum(bracket_marginals(post, labels).values())


def candidate_brackets(tree, labels=None):
    """Scored labelled non-lexical brackets of one candidate tree."""
    return frozenset((span[0], span[1], label)
                     for span, label in concrete_brackets(tree)
                     if _allowed(label, labels))


def expected_matches(tree, post, labels=None, marginals=None):
    """Expected labelled bracket matches between one candidate and the reference."""
    if marginals is None:
        marginals = bracket_marginals(post, labels)
    return fsum(marginals.get(bracket, 0.0) for bracket in candidate_brackets(tree, labels))


def candidate_count(tree, labels=None):
    """Number of scored brackets on the candidate side."""
    return len(candidate_brackets(tree, labels))
