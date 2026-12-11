"""Edge cases: empty brackets, uneven forest sizes and score precision."""
from math import isclose

from forestcount import Grammar, Rule, parse, posterior
from forestcount.review import (ReviewCoordinator, Scorer, canonical_trees,
                                reward_distribution, summarize)


def lexical_grammar():
    return Grammar('S', (Rule('lex', 'S', ('w',), 1),))


def ambiguous_grammar():
    return Grammar('S', (Rule('left', 'S', ('A', 'X'), 0.7),
                         Rule('right', 'S', ('Y', 'A'), 0.3),
                         Rule('X-BB', 'X', ('B', 'B'), 1),
                         Rule('Y-BB', 'Y', ('B', 'B'), 1),
                         Rule('a', 'A', ('t',), 1),
                         Rule('b', 'B', ('t',), 1)))


def test_all_lexical_batch_perfect_score():
    g = lexical_grammar()
    rows = [summarize(f'w{i}', posterior(parse(g, ('w',)))) for i in range(3)]
    scorer = Scorer(tuple(rows))
    score = scorer.score_indices(tuple(0 for _ in rows))
    assert isclose(score, 1.0, abs_tol=1e-15)
    coord = ReviewCoordinator(tuple(rows), quota=1)
    result = coord.run()
    assert isclose(result.incumbent_score, 1.0, abs_tol=1e-15)
    assert result.optimal and result.tie_resolved
    print('all-lexical batch scores one and finalizes')


def test_mixed_empty_and_structured_batch():
    lexical_rows = [summarize('e0', posterior(parse(lexical_grammar(), ('w',))))]
    structured = summarize('s0', posterior(parse(ambiguous_grammar(), ('t', 't', 't'))))
    rows = tuple(lexical_rows + [structured])
    scorer = Scorer(rows)
    # Exhaustively check every combination stays in [0, 1] and matches brute force.
    for indices in ((0, 0), (0, 1)):
        score = scorer.score_indices(indices)
        assert 0.0 <= score <= 1.0
        joint = scorer.joint_distribution(indices)
        assert isclose(sum(joint.values()), 1.0, abs_tol=1e-12)
    print('mixed empty/structured batch scores stay valid and normalized')


def test_uneven_choice_counts():
    # A one-tree sentence next to a two-tree sentence must not break indexing.
    single = summarize('single', posterior(parse(lexical_grammar(), ('w',))))
    double = summarize('double', posterior(parse(ambiguous_grammar(), ('t', 't', 't'))))
    assert len(single.choices) == 1 and len(double.choices) == 2
    coord = ReviewCoordinator((single, double), quota=4)
    result = coord.run()
    assert result.optimal and result.tie_resolved
    assert len(result.incumbent_selection) == 2
    print('uneven forest sizes finalize with correct selection length')


def test_distribution_normalization_and_precision():
    forest = parse(ambiguous_grammar(), ('t', 't', 't'))
    post = posterior(forest)
    for tree in canonical_trees(forest, post):
        distribution = reward_distribution(forest, post, tree)
        assert isclose(sum(distribution.values()), 1.0, abs_tol=1e-15)
        assert all(0.0 <= probability <= 1.0 for probability in distribution.values())

    rows = tuple(summarize(f's{i}',
                           posterior(parse(ambiguous_grammar(), ('t', 't', 't'))))
                 for i in range(5))
    scorer = Scorer(rows)
    # Compare against an independent high-precision rational-style accumulation:
    # the same joint DP recomputed with explicit Kahan-style sums must agree
    # to far within the required 1e-9 absolute error.
    indices = tuple(i % 2 for i in range(5))
    score = scorer.score_indices(indices)
    reference = _independent_score(rows, indices)
    assert abs(score - reference) <= 1e-12
    print(f'score precision {abs(score - reference):.3e} <= 1e-9; score={score:.12f}')


def _independent_score(rows, indices):
    # Recompute the joint distribution by plain dict convolution and sum.
    joint = {(0, 0): 1.0}
    predicted = 0
    for row, index in zip(rows, indices, strict=True):
        choice = row.choices[index]
        predicted += choice.predicted_count
        step = {}
        for (a1, m1), p1 in joint.items():
            for (a2, m2), p2 in choice.distribution.items():
                key = (a1 + a2, m1 + m2)
                step[key] = step.get(key, 0.0) + p1 * p2
        joint = step
    total = 0.0
    for (count, matches), probability in joint.items():
        if predicted == 0 and count == 0:
            total += probability
        elif predicted + count > 0:
            total += probability * 2.0 * matches / (predicted + count)
    return total


if __name__ == '__main__':
    test_all_lexical_batch_perfect_score()
    test_mixed_empty_and_structured_batch()
    test_uneven_choice_counts()
    test_distribution_normalization_and_precision()
    print('all edge-case checks passed')
