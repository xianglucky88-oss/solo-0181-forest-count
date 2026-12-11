"""Deadline behavior on large spaces and shard/order determinism."""
import random
from math import isclose

from forestcount import Grammar, Rule, parse, posterior
from forestcount.review import (ReviewCoordinator, ReviewTimeout, Scorer,
                                restore_summary, summarize)


def grammar():
    return Grammar('S', (Rule('left', 'S', ('A', 'X'), 0.6),
                         Rule('right', 'S', ('Y', 'A'), 0.4),
                         Rule('X-BB', 'X', ('B', 'B'), 1),
                         Rule('Y-BB', 'Y', ('B', 'B'), 1),
                         Rule('a', 'A', ('t',), 1),
                         Rule('b', 'B', ('t',), 1)))


def build_rows(count):
    rows = []
    for sid in range(count):
        forest = parse(grammar(), ('t', 't', 't'))
        rows.append(summarize(f'sentence-{sid:03d}', posterior(forest)))
    return rows


def test_deadline_returns_partial_on_large_space():
    # 2^18 combinations; an aggressive deadline interrupts the search, but the
    # first complete candidate is reached before the heap is exhausted.
    rows = build_rows(18)
    coord = ReviewCoordinator(tuple(rows), quota=4)
    result = coord.run(timeout=0.001)
    assert result.deadline_hit
    assert result.incumbent_selection is not None
    assert len(result.incumbent_selection) == 18
    assert result.lower_bound <= result.incumbent_score + 1e-12
    assert result.upper_bound >= result.incumbent_score - 1e-12
    print('large-space deadline returned partial:',
          result.lower_bound, result.upper_bound, result.quota_used)


def test_deadline_before_first_choice_raises():
    rows = build_rows(4)
    coord = ReviewCoordinator(tuple(rows), quota=1)
    try:
        coord.run(timeout=-10.0)
    except ReviewTimeout:
        lo, up = coord.current_bounds()
        assert lo <= up and up <= 1.0
        print('pre-first-choice timeout raised with bounds:', lo, up)
        return
    raise AssertionError('expected ReviewTimeout')


def test_shard_and_response_reorder_determinism():
    rows = build_rows(8)
    payloads = [row.to_json() for row in rows]

    baseline = ReviewCoordinator(tuple(rows), quota=4).run()

    rng = random.Random(2026)
    rng.shuffle(payloads)
    shuffled = [restore_summary(payload) for payload in payloads]
    shuffled_result = ReviewCoordinator(tuple(shuffled), quota=4).run()

    assert shuffled_result.incumbent_selection == baseline.incumbent_selection
    assert isclose(shuffled_result.incumbent_score,
                   baseline.incumbent_score, abs_tol=1e-15)
    assert isclose(shuffled_result.lower_bound, baseline.lower_bound, abs_tol=1e-15)
    assert isclose(shuffled_result.upper_bound, baseline.upper_bound, abs_tol=1e-15)

    # Reverse shard order must converge to the same finalized ownership.
    reversed_rows = tuple(reversed(rows))
    reversed_result = ReviewCoordinator(reversed_rows, quota=4).run()
    assert reversed_result.incumbent_selection == baseline.incumbent_selection
    print('shard/response reorder leaves finalized trees and scores unchanged')


def test_quota_audit_trail_consistency():
    rows = build_rows(6)
    coord = ReviewCoordinator(tuple(rows), quota=0)
    coord.run()
    coord.add_quota(2)
    first = coord.run()
    coord.add_quota(3)
    second = coord.run()

    ids = [row.submission_id for row in second.submissions]
    assert ids == list(range(1, len(ids) + 1))
    for row in second.submissions:
        scorer = Scorer(rows)
        record = scorer.record({sid: path for sid, path in row.selection})
        assert isclose(record.score, row.score, abs_tol=1e-15)
    assert second.quota_used <= 5
    # Earlier rows survive unchanged in the audit trail.
    assert tuple(first.submissions) == tuple(second.submissions[:len(first.submissions)])
    print('audit trail stable across quota additions:', len(second.submissions))


if __name__ == '__main__':
    test_deadline_returns_partial_on_large_space()
    test_deadline_before_first_choice_raises()
    test_shard_and_response_reorder_determinism()
    test_quota_audit_trail_consistency()
    print('all deadline and determinism checks passed')
