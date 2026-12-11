"""Tie resolution, bound coverage and large combination-space behavior."""
from math import isclose

from forestcount import Grammar, Rule, parse, posterior
from forestcount.review import ReviewCoordinator, Scorer, summarize
from forestcount.review.scoring import oracle_best


def tie_grammar():
    # Two root rules with identical probability and identical bracket profile;
    # rule keys 'aaa' and 'bbb' decide the canonical order.
    return Grammar('S', (Rule('aaa', 'S', ('A', 'X'), 0.5),
                         Rule('bbb', 'S', ('Y', 'A'), 0.5),
                         Rule('X-BB', 'X', ('B', 'B'), 1),
                         Rule('Y-BB', 'Y', ('B', 'B'), 1),
                         Rule('a', 'A', ('t',), 1),
                         Rule('b', 'B', ('t',), 1)))


def test_exact_tie_resolution():
    rows = []
    for sid in ('s1', 's2'):
        forest = parse(tie_grammar(), ('t', 't', 't'))
        rows.append(summarize(sid, posterior(forest)))
    scorer = Scorer(rows)
    all_scores = {idx: scorer.score_indices(idx)
                  for idx in ((0, 0), (0, 1), (1, 0), (1, 1))}
    # All four combinations share the same expected F1.
    assert all(isclose(score, next(iter(all_scores.values())), abs_tol=1e-15)
               for score in all_scores.values())

    coord = ReviewCoordinator(rows, quota=4)
    result = coord.run()
    assert result.optimal and result.tie_resolved
    # Canonical winner: earliest sentence identity first, then path order;
    # path (0,...) uses rule 'aaa' which sorts before 'bbb'.
    expected = (('s1', rows[0].choices[0].path), ('s2', rows[1].choices[0].path))
    assert result.incumbent_selection == expected, result.incumbent_selection

    # Arrival order reversed must produce the same finalized ownership.
    reversed_coord = ReviewCoordinator(tuple(reversed(rows)), quota=4)
    reversed_result = reversed_coord.run()
    assert reversed_result.incumbent_selection == expected
    assert isclose(reversed_result.incumbent_score,
                   result.incumbent_score, abs_tol=1e-15)
    print('tie resolved by sentence identity then canonical path order')


def test_upper_bound_covers_optimum():
    rows = []
    for sid in range(6):
        forest = parse(tie_grammar(), ('t', 't', 't'))
        rows.append(summarize(f's{sid}', posterior(forest)))
    oracle = oracle_best(Scorer(rows[:3]))  # small exhaustive subset
    coord = ReviewCoordinator(tuple(rows[:3]), quota=1)
    result = coord.run()
    assert result.upper_bound >= oracle.score - 1e-12
    assert result.lower_bound <= oracle.score + 1e-12
    print('credible bounds cover the exhaustive optimum')


def test_large_space_tight_quota():
    # 2^14 = 16384 combinations with only two official submissions.
    rows = []
    for sid in range(14):
        forest = parse(tie_grammar(), ('t', 't', 't'))
        rows.append(summarize(f'sentence-{sid:02d}', posterior(forest)))
    coord = ReviewCoordinator(tuple(rows), quota=2)
    result = coord.run()
    assert result.quota_used <= 2
    assert result.incumbent_selection is not None
    assert len(result.incumbent_selection) == 14
    assert 0.0 <= result.lower_bound <= result.incumbent_score + 1e-12
    assert result.upper_bound >= result.incumbent_score - 1e-12
    assert result.upper_bound <= 1.0
    # Every chosen tree identity must be legal on its sentence.
    for sid, path in result.incumbent_selection:
        summary = next(row for row in rows if row.sentence_id == sid)
        assert any(choice.path == path for choice in summary.choices)
    print('large space with quota 2 -> legal choice and credible bounds:',
          result.lower_bound, result.upper_bound, result.quota_used)


def test_budget_monotonicity_on_large_space():
    rows = []
    for sid in range(10):
        forest = parse(tie_grammar(), ('t', 't', 't'))
        rows.append(summarize(f's{sid}', posterior(forest)))
    coord = ReviewCoordinator(tuple(rows), quota=0)
    r0 = coord.run()
    lo, up = r0.lower_bound, r0.upper_bound
    history = [(lo, up)]
    for extra in (1, 1, 2):
        coord.add_quota(extra)
        result = coord.run()
        history.append((result.lower_bound, result.upper_bound))
    for (prev_lo, prev_up), (next_lo, next_up) in zip(history, history[1:]):
        assert next_lo >= prev_lo - 1e-15
        assert next_up <= prev_up + 1e-15
    print('bounds stayed monotone across quota additions:', history)


if __name__ == '__main__':
    test_exact_tie_resolution()
    test_upper_bound_covers_optimum()
    test_large_space_tight_quota()
    test_budget_monotonicity_on_large_space()
    print('all tie and bound checks passed')
