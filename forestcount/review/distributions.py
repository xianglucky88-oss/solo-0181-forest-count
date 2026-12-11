"""Joint reward distributions of reference bracket counts and matches.

For one candidate tree, every reference derivation carries two additive
rewards:

* ``a`` -- its number of scored labelled non-lexical brackets;
* ``m`` -- how many of the candidate's scored brackets it contains.

Both rewards add up over derivation nodes, so their joint distribution under
the forest posterior is computed with a packed-forest inside DP without
enumerating reference trees. The endpoint publishes these compact
distributions; the review endpoint convolves independent sentences to obtain
the exact whole-batch expected micro F1.
"""
from math import exp, fsum

from .brackets import candidate_brackets


def reward_distribution(forest, post, tree, labels=None):
    """Map ``(reference_count, match_count)`` to posterior probability.

    Only labelled non-lexical spans in ``labels`` participate on both sides;
    probabilities are normalized by the posterior forest mass so the values
    sum to one (within floating point tolerance).
    """
    wanted = candidate_brackets(tree, labels)
    raw = _node_distributions(forest, wanted, labels)
    root_dist = raw[post.root]
    normalized = {}
    total = fsum(root_dist.values())
    for key, mass in root_dist.items():
        probability = mass / total
        if probability > 0.0:
            normalized[key] = normalized.get(key, 0.0) + probability
    return _clean(normalized)


def _node_distributions(forest, wanted, labels):
    distributions = {}
    for (i, j), cell in forest.chart.items():
        for label, edges in cell.items():
            node = (i, j, label)
            merged = {}
            scored_span = (j - i > 1) and (labels is None or label in labels)
            node_match = 1 if (i, j, label) in wanted else 0
            for edge in edges:
                base = _combine_children(edge, distributions)
                edge_mass = exp(edge.weight)
                for (child_a, child_m), child_mass in base.items():
                    key = (child_a + (1 if scored_span else 0),
                           child_m + node_match)
                    merged[key] = merged.get(key, 0.0) + child_mass * edge_mass
            distributions[node] = _clean(merged)
    return distributions


def _combine_children(edge, distributions):
    if not edge.children:
        return {(0, 0): 1.0}
    current = {(0, 0): 1.0}
    for child in edge.children:
        child_dist = distributions[child]
        convolved = {}
        for (a1, m1), p1 in current.items():
            for (a2, m2), p2 in child_dist.items():
                key = (a1 + a2, m1 + m2)
                convolved[key] = convolved.get(key, 0.0) + p1 * p2
        current = _clean(convolved)
    return current


def _clean(distribution):
    return {key: value for key, value in distribution.items() if value > 0.0}


def distribution_to_json(distribution):
    return [[a, m, probability] for (a, m), probability in sorted(distribution.items())]


def distribution_from_json(payload):
    return {(int(a), int(m)): float(probability)
            for a, m, probability in payload}


def expected_match(distribution):
    return fsum(probability * matches for (_, matches), probability in distribution.items())


def expected_reference(distribution):
    return fsum(probability * count for (count, _), probability in distribution.items())


def expected_recall_ratio(distribution):
    """E[m / a] over reference draws with at least one scored bracket."""
    return fsum(probability * matches / count
                for (count, matches), probability in distribution.items() if count > 0)


def zero_mass(distribution):
    """Probability that the reference side has no scored brackets."""
    return fsum(probability for (count, _), probability in distribution.items() if count == 0)


def total_mass(distribution):
    return fsum(distribution.values())
