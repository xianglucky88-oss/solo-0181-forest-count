"""Compute acceptance mass, conditional marginals and labelled derivations."""
from collections import defaultdict
from dataclasses import dataclass
from math import exp, fsum
from random import Random
from types import MappingProxyType
from .inside import inside
from .kbest import LOG_SCORE, TREE, _check_rank_budget, canonical_ranks
from .logmass import ZERO, add
from .marginals import constituents
from .outside import contexts
from .root import Unparseable, root_node
from .sample import _draw_subtree
from .tree import Tree


@dataclass(frozen=True, slots=True)
class FilteredPosterior:
    forest: object
    roots: tuple
    interior: object
    exterior: object
    log_mass: float
    unrestricted_log_mass: float
    state_probabilities: tuple[float, ...]
    source: object = None
    automaton: object = None

    @property
    def acceptance_probability(self):
        return exp(min(0.0, self.log_mass - self.unrestricted_log_mass))


def conditional(product_forest, *, accepted=None):
    forest = product_forest.forest
    original = product_forest.source
    states = product_forest.automaton.states
    allowed = product_forest.automaton.accepting if accepted is None else frozenset(accepted)
    if any(type(i) is not int or not 0 <= i < states for i in allowed):
        raise ValueError('unknown root state')
    interior = inside(forest)
    roots = tuple(node for node in product_forest.roots if node[2][1] in allowed)
    total = ZERO
    for node in roots:
        total = add(total, interior[node])
    if total == ZERO:
        raise Unparseable('no derivation has an accepted root state')
    label = roots[0][2][0]
    unrestricted = inside(original)[0, len(original.tokens), label]
    probabilities = [0.0] * states
    for node in product_forest.roots:
        probabilities[node[2][1]] = exp(min(0.0, interior[node] - unrestricted))
    return FilteredPosterior(forest, roots, MappingProxyType(interior),
                             MappingProxyType(contexts(forest, roots, interior)), total,
                             unrestricted, tuple(probabilities), original,
                             product_forest.automaton)


def projected_constituents(posterior):
    grouped = defaultdict(list)
    for (i, j, (label, _)), weight in constituents(posterior).items():
        grouped[i, j, label].append(weight)
    return {node: min(1.0, fsum(weights)) for node, weights in grouped.items()}


def _strip_annotation(tree):
    return Tree(tree.span, tree.symbol[0], tree.rule,
                tuple(_strip_annotation(child) for child in tree.children), tree.terminal)


def filtered_ranked(posterior, k):
    _check_rank_budget(posterior.forest, k)
    accepted = {node[2][1] for node in posterior.roots}
    source = posterior.source
    label = posterior.roots[0][2][0]
    root = root_node(source, label)
    chosen = []
    # Walk the original forest's single canonical ranking and keep exactly the
    # derivations whose automaton state is accepted, so the result is an
    # order-preserving subsequence of the unfiltered ranking and nested across k.
    for row in canonical_ranks(source)[root]:
        state = posterior.automaton.classify(row[TREE])
        if state is not None and state in accepted:
            chosen.append((row[LOG_SCORE], _strip_annotation(row[TREE])))
            if len(chosen) == k:
                break
    return tuple(chosen)


def filtered_sample(posterior, seed):
    rng = Random(seed)
    root = rng.choices(posterior.roots, [exp(posterior.interior[node] - posterior.log_mass)
                                         for node in posterior.roots])[0]

    return _strip_annotation(_draw_subtree(posterior, root, rng))
