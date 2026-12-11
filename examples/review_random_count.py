"""Prove exact distribution scoring beats the linear approximation.

In a strictly binary grammar every full derivation of n tokens has n-1
non-lexical nodes, so the all-label reference count is constant. Restricting
scoring to specified labels changes that: with labels=('Z',) some reference
derivations carry scored Z spans while others carry none, so the reference
count itself is random and E[2TP/(PP+AP)] differs from the linear
2E[TP]/(PP+E[AP]).
"""
from math import isclose

from forestcount import Grammar, Rule, parse, posterior
from forestcount.review import (Scorer, canonical_trees, reward_distribution,
                                summarize)
from forestcount.review.derivations import tree_posterior
from forestcount.review.brackets import candidate_brackets

LABELS = ('Z',)


def random_count_grammar():
    return Grammar('S', (Rule('nested', 'S', ('A', 'Q'), 0.5),
                         Rule('flat', 'S', ('Z', 'B'), 0.5),
                         Rule('Q-RB', 'Q', ('R', 'B'), 1),
                         Rule('R-BB', 'R', ('B', 'B'), 1),
                         Rule('Z-ZB', 'Z', ('Z', 'B'), 0.5),
                         Rule('Z-BB', 'Z', ('B', 'B'), 0.5),
                         Rule('a', 'A', ('t',), 1),
                         Rule('b', 'B', ('t',), 1)))


def test_reference_count_is_random():
    forest = parse(random_count_grammar(), ('t', 't', 't', 't'))
    post = posterior(forest)
    candidate = canonical_trees(forest, post)[0]
    distribution = reward_distribution(forest, post, candidate, LABELS)
    marginal = {}
    for (count, _), probability in distribution.items():
        marginal[count] = marginal.get(count, 0.0) + probability
    assert set(marginal) >= {0, 2}
    assert isclose(sum(marginal.values()), 1.0, abs_tol=1e-15)
    print('random scored reference count marginal:', marginal)


def test_exact_score_differs_from_linear_approximation():
    forest = parse(random_count_grammar(), ('t', 't', 't', 't'))
    post = posterior(forest)
    summary = summarize('r', post, labels=LABELS)
    scorer = Scorer((summary,))
    references = [(tree, tree_posterior(tree, post))
                  for tree in canonical_trees(forest, post)]

    observed_gap = False
    for index, choice in enumerate(summary.choices):
        exact = scorer.score_indices((index,))
        linear = _linear_approximation(choice, summary)
        brute = _brute_force(forest, post, references, index)

        assert isclose(exact, brute, abs_tol=1e-12), (exact, brute)
        gap = abs(exact - linear)
        if gap > 1e-9:
            observed_gap = True
            print(f'choice {index}: exact={exact:.12f} linear={linear:.12f} '
                  f'gap={gap:.3e}')
    assert observed_gap, 'linear approximation should fail on a random count'
    print('exact expectation matches brute force; linear approximation is biased')


def _linear_approximation(choice, summary):
    expected_tp = choice.expected_match
    expected_ap = summary.expected_reference
    pp = choice.predicted_count
    if pp == 0 and expected_ap == 0.0:
        return 1.0
    return 2.0 * expected_tp / (pp + expected_ap)


def _brute_force(forest, post, references, index):
    total = 0.0
    candidates = canonical_trees(forest, post)
    candidate = candidates[index]
    pred = candidate_brackets(candidate, LABELS)
    for reference, probability in references:
        ref = candidate_brackets(reference, LABELS)
        matches = len(pred & ref)
        denominator = len(pred) + len(ref)
        total += probability * (1.0 if denominator == 0 else 2.0 * matches / denominator)
    return total


def test_upper_bound_never_underestimates():
    from forestcount.review import ReviewCoordinator
    rows = []
    for sid in ('a', 'b', 'c', 'd'):
        forest = parse(random_count_grammar(), ('t', 't', 't', 't'))
        rows.append(summarize(sid, posterior(forest), labels=LABELS))

    best = max(Scorer(rows).score_indices(indices)
               for indices in _product_range(len(rows)))
    coord = ReviewCoordinator(tuple(rows), quota=0)
    result = coord.run()
    assert result.upper_bound + 1e-12 >= best
    assert result.lower_bound - 1e-12 <= best
    print(f'true optimum={best:.12f} within [{result.lower_bound:.12f}, '
          f'{result.upper_bound:.12f}]')


def _product_range(length):
    def expand(prefix):
        if len(prefix) == length:
            yield tuple(prefix)
            return
        for value in (0, 1):
            prefix.append(value)
            yield from expand(prefix)
            prefix.pop()
    yield from expand([])


if __name__ == '__main__':
    test_reference_count_is_random()
    test_exact_score_differs_from_linear_approximation()
    test_upper_bound_never_underestimates()
    print('random-count precision checks passed')
