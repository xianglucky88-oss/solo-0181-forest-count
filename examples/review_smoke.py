"""Smoke checks for the distributed forest review protocol."""
import itertools
import random
from math import isclose

from forestcount import Grammar, Rule, parse, posterior
from forestcount.review import (ReviewCoordinator, ReviewTimeout, Scorer,
                                oracle_best, restore_summary, summarize)


def grammar():
    return Grammar('S', (Rule('left', 'S', ('A', 'X'), 0.75),
                         Rule('right', 'S', ('Y', 'A'), 0.25),
                         Rule('X-BB', 'X', ('B', 'B'), 1),
                         Rule('Y-BB', 'Y', ('B', 'B'), 1),
                         Rule('a', 'A', ('t',), 1),
                         Rule('b', 'B', ('t',), 1)))


def summaries():
    rows = []
    for sid in ('s1', 's2', 's3'):
        forest = parse(grammar(), ('t', 't', 't'))
        post = posterior(forest)
        rows.append(summarize(sid, post))
    return rows


def brute_force_best(rows):
    scorer = Scorer(rows)
    best = None
    best_score = -1.0
    ranges = [range(len(r.choices)) for r in rows]
    for indices in itertools.product(*ranges):
        score = scorer.score_indices(indices)
        if score > best_score:
            best_score, best = score, indices
    return best, best_score


def test_exact_optimum_small():
    rows = summaries()
    coord = ReviewCoordinator(rows, quota=10)
    result = coord.run()
    indices, score = brute_force_best(rows)
    assert isclose(result.incumbent_score, score, abs_tol=1e-12), result
    assert result.optimal and result.tie_resolved, result
    assert result.lower_bound <= score + 1e-12 <= result.upper_bound + 1e-12
    # Upper bound covers the true optimum and never exceeds one.
    assert result.upper_bound >= score - 1e-12
    oracle = oracle_best(Scorer(rows))
    assert isclose(oracle.score, score, abs_tol=1e-12)
    print('exact optimum:', result.incumbent_score, result.upper_bound)


def test_bounds_and_monotone_quota():
    rows = summaries()
    coord = ReviewCoordinator(rows, quota=0)
    result = coord.run()
    # No quota: a legal incumbent may be tracked for bounds, but nothing is
    # officially scored and no audit row exists.
    assert result.quota_used == 0 and result.submissions == ()
    assert result.incumbent_selection is not None
    lo0, up0 = result.lower_bound, result.upper_bound
    assert 0.0 <= lo0 <= up0 <= 1.0
    coord.add_quota(1)
    r1 = coord.run()
    assert r1.quota_used == 1 and r1.lower_bound >= lo0 - 1e-15
    assert r1.upper_bound <= up0 + 1e-15
    coord.add_quota(1)
    r2 = coord.run()
    assert r2.lower_bound >= r1.lower_bound - 1e-15
    assert r2.upper_bound <= r1.upper_bound + 1e-15
    print('monotone bounds:', (lo0, up0), (r1.lower_bound, r1.upper_bound),
          (r2.lower_bound, r2.upper_bound))


def test_shuffle_equivalence():
    rows = summaries()
    payloads = [row.to_json() for row in rows]
    random.Random(7).shuffle(payloads)
    restored = [restore_json(p) for p in payloads]
    a = ReviewCoordinator(rows, quota=10).run()
    b = ReviewCoordinator(tuple(restored), quota=10).run()
    assert a.incumbent_selection == b.incumbent_selection
    assert isclose(a.incumbent_score, b.incumbent_score, abs_tol=1e-15)
    print('shuffle stable:', a.incumbent_selection)


def test_audit_records():
    rows = summaries()
    coord = ReviewCoordinator(rows, quota=3)
    result = coord.run()
    for record in result.submissions:
        check = Scorer(rows).record({sid: path for sid, path in record.selection})
        assert isclose(check.score, record.score, abs_tol=1e-15)
        assert check.predicted_total == record.predicted_total
    assert result.quota_used <= 3
    print('audit rows:', len(result.submissions))


def test_timeout_no_score():
    rows = summaries()
    coord = ReviewCoordinator(rows, quota=1)
    try:
        coord.run(timeout=-1.0)
    except ReviewTimeout as error:
        assert 'deadline' in str(error)
        lo, up = coord.current_bounds()
        assert lo <= up
        print('timeout handled, bounds:', lo, up)
        return
    raise AssertionError('expected ReviewTimeout')


def test_legal_choice_without_quota():
    rows = summaries()
    coord = ReviewCoordinator(rows, quota=0)
    coord.run()
    selection = coord.legal_selection()
    assert len(selection) == len(rows)
    for (sid, path), row in zip(selection, rows):
        assert any(choice.path == path for choice in row.choices)
    print('legal no-quota selection published')


def restore_json(payload):
    return restore_summary(payload)


if __name__ == '__main__':
    test_exact_optimum_small()
    test_bounds_and_monotone_quota()
    test_shuffle_equivalence()
    test_audit_records()
    test_timeout_no_score()
    test_legal_choice_without_quota()
    print('all review smoke checks passed')
