"""Cross-check reward distributions and exact F1 against full enumeration."""
from math import isclose

from forestcount import Grammar, Rule, parse, posterior
from forestcount.review import (ReviewCoordinator, Scorer, canonical_trees,
                                reward_distribution, summarize)
from forestcount.review.derivations import tree_posterior
from forestcount.review.brackets import candidate_brackets, bracket_marginals
from forestcount.review.scoring import oracle_best


def grammar():
    return Grammar('S', (Rule('left', 'S', ('A', 'X'), 0.7),
                         Rule('right', 'S', ('Y', 'A'), 0.3),
                         Rule('X-BB', 'X', ('B', 'B'), 1),
                         Rule('Y-BB', 'Y', ('B', 'B'), 1),
                         Rule('a', 'A', ('t',), 1),
                         Rule('b', 'B', ('t',), 1)))


def enumerate_reference(forest, post):
    for tree in canonical_trees(forest, post):
        yield tree, tree_posterior(tree, post)


def harmonic(predicted, reference, matches):
    denominator = predicted + reference
    return 1.0 if denominator == 0 else 2.0 * matches / denominator


def test_distribution_matches_enumeration():
    forest = parse(grammar(), ('t', 't', 't'))
    post = posterior(forest)
    candidates = canonical_trees(forest, post)
    assert len(candidates) == 2
    assert isclose(sum(p for _, p in enumerate_reference(forest, post)),
                   1.0, abs_tol=1e-15)

    for candidate in candidates:
        distribution = reward_distribution(forest, post, candidate)
        assert isclose(sum(distribution.values()), 1.0, abs_tol=1e-15)
        wanted = candidate_brackets(candidate)

        expected = {}
        expected_match = 0.0
        expected_ref = 0.0
        for reference, probability in enumerate_reference(forest, post):
            ref_brackets = candidate_brackets(reference)
            key = (len(ref_brackets), len(wanted & ref_brackets))
            expected[key] = expected.get(key, 0.0) + probability
            expected_match += probability * key[1]
            expected_ref += probability * key[0]

        assert set(distribution) == set(expected)
        for key, probability in expected.items():
            assert isclose(distribution[key], probability, abs_tol=1e-15)

        assert isclose(sum(bracket_marginals(post).values()),
                       expected_ref, abs_tol=1e-15)
        assert isclose(sum(p * m for (_, m), p in distribution.items()),
                       expected_match, abs_tol=1e-15)
    print('reward distribution matches exhaustive enumeration')


def test_exact_expected_f1_matches_brute_force():
    rows = []
    forests = []
    for sid in ('q1', 'q2'):
        forest = parse(grammar(), ('t', 't', 't'))
        forests.append(forest)
        rows.append(summarize(sid, posterior(forest)))
    scorer = Scorer(rows)

    posts = [posterior(f) for f in forests]
    tree_sets = [canonical_trees(f, p) for f, p in zip(forests, posts)]

    for indices in ((0, 0), (0, 1), (1, 0), (1, 1)):
        got = scorer.score_indices(indices)
        expected = _brute_force_expected_f1(posts, tree_sets, indices)
        assert isclose(got, expected, abs_tol=1e-12), (got, expected)
    print('exact expected micro F1 matches brute force within 1e-12')


def _brute_force_expected_f1(posts, tree_sets, indices):
    total = 0.0
    candidates = [tree_sets[k][indices[k]] for k in range(len(indices))]
    predicted = sum(len(candidate_brackets(tree)) for tree in candidates)
    for r0, p0 in _refs(posts[0], tree_sets[0]):
        for r1, p1 in _refs(posts[1], tree_sets[1]):
            refs = (r0, r1)
            reference = sum(len(candidate_brackets(tree)) for tree in refs)
            matches = sum(len(candidate_brackets(candidates[k])
                              & candidate_brackets(refs[k]))
                          for k in range(2))
            total += p0 * p1 * harmonic(predicted, reference, matches)
    return total


def _refs(post, trees):
    return [(tree, tree_posterior(tree, post)) for tree in trees]


def test_empty_convention():
    g = Grammar('S', (Rule('lex', 'S', ('w',), 1),))
    forest = parse(g, ('w',))
    summary = summarize('e', posterior(forest))
    assert summary.choices[0].predicted_count == 0
    assert summary.expected_reference == 0.0
    scorer = Scorer((summary,))
    assert isclose(scorer.score_indices((0,)), 1.0, abs_tol=1e-15)
    print('both-empty convention yields perfect score')


def test_label_filter():
    forest = parse(grammar(), ('t', 't', 't'))
    post = posterior(forest)
    full = summarize('full', post)
    filtered = summarize('filtered', post, labels=('S',))
    for full_choice, filtered_choice in zip(full.choices, filtered.choices):
        assert filtered_choice.predicted_count <= full_choice.predicted_count
    print('label filter restricts scored brackets')


def test_coordinator_matches_oracle():
    rows = []
    for sid in ('q1', 'q2', 'q3'):
        forest = parse(grammar(), ('t', 't', 't'))
        rows.append(summarize(sid, posterior(forest)))
    coord = ReviewCoordinator(rows, quota=8)
    result = coord.run()
    oracle = oracle_best(Scorer(rows))
    assert isclose(result.incumbent_score, oracle.score, abs_tol=1e-12)
    assert result.optimal and result.tie_resolved
    assert result.upper_bound >= oracle.score - 1e-12
    print('coordinator reaches oracle:', result.incumbent_score)


if __name__ == '__main__':
    test_distribution_matches_enumeration()
    test_exact_expected_f1_matches_brute_force()
    test_empty_convention()
    test_label_filter()
    test_coordinator_matches_oracle()
    print('all enumeration cross-checks passed')
