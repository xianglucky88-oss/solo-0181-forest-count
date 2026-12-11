"""Branch-and-bound review coordination with a bounded submission quota.

The coordinator only reads :class:`~forestcount.review.summary.SentenceSummary`
inference results; forests never leave their owning endpoints. It maintains a
persistent review record so that additional quota can be granted across calls
while guaranteeing that reported lower bounds never decrease and upper bounds
never increase.

Upper bounds are admissible consequences of per-sentence reward
distributions, so they cover the true batch optimum by construction:

* a precision-style bound  ``2 E[TP] / PP``;
* a recall-style bound  ``2 * sum E[TP_k / A_k]`` plus the empty-reference
  perfect-score mass, each term computed from a choice's joint distribution.
"""
import heapq
import time
from dataclasses import dataclass, field
from math import fsum, inf

from .scoring import Scorer
from .summary import DuplicateSummaryError, NoSummaryError

SCORE_TOLERANCE = 1e-12


class ReviewTimeout(TimeoutError):
    """Raised when a deadline expires before any scored choice is confirmed."""


@dataclass(frozen=True, slots=True)
class SubmissionRecord:
    """Audit row for one officially scored whole-batch candidate."""
    submission_id: int
    selection: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
    score: float
    predicted_total: int
    quota_remaining_after: int

    def to_json(self):
        return {'submission_id': self.submission_id,
                'selection': [[sentence_id, [list(event) for event in path]]
                               for sentence_id, path in self.selection],
                'score': self.score,
                'predicted_total': self.predicted_total,
                'quota_remaining_after': self.quota_remaining_after}


@dataclass(frozen=True, slots=True)
class ReviewResult:
    """Snapshot returned to the caller after a review round."""
    incumbent_selection: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] | None
    incumbent_score: float | None
    lower_bound: float
    upper_bound: float
    optimal: bool
    tie_resolved: bool
    quota_total: int
    quota_used: int
    submissions: tuple[SubmissionRecord, ...]
    deadline_hit: bool
    message: str

    def to_json(self):
        return {'incumbent_selection': None if self.incumbent_selection is None
                else [[sentence_id, [list(event) for event in path]]
                      for sentence_id, path in self.incumbent_selection],
                'incumbent_score': self.incumbent_score,
                'lower_bound': self.lower_bound,
                'upper_bound': self.upper_bound,
                'optimal': self.optimal,
                'tie_resolved': self.tie_resolved,
                'quota_total': self.quota_total,
                'quota_used': self.quota_used,
                'submissions': [row.to_json() for row in self.submissions],
                'deadline_hit': self.deadline_hit,
                'message': self.message}


@dataclass(slots=True)
class ReviewCoordinator:
    """Coordinate tree choices and hold the durable review record."""
    summaries: tuple
    quota: int = 0
    deadline_budget: float | None = None
    scorer: object = field(init=False)
    submissions: list = field(default_factory=list)
    incumbent_indices: tuple | None = field(default=None)
    incumbent_score: float | None = field(default=None)
    best_upper: float = field(default=1.0)
    reported_lower: float = field(default=0.0)
    reported_upper: float = field(default=1.0)
    proven_optimal: bool = field(default=False)
    tie_resolved: bool = field(default=False)
    total_combinations: int = field(default=0, init=False)
    # Per-choice precomputed additive pieces used by the admissible bounds.
    _expected_match: list = field(default_factory=list, init=False, repr=False)
    _recall_terms: list = field(default_factory=list, init=False, repr=False)
    _zero_mass: list = field(default_factory=list, init=False, repr=False)
    _predicted: list = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        self.summaries = tuple(sorted(self.summaries, key=lambda row: row.order_key()))
        ids = [row.sentence_id for row in self.summaries]
        if len(ids) != len(set(ids)):
            raise DuplicateSummaryError('duplicate sentence identity in batch')
        if any(not row.choices for row in self.summaries):
            raise NoSummaryError('every sentence must publish at least one legal tree')
        if self.quota < 0:
            raise ValueError('quota cannot be negative')
        self.scorer = Scorer(self.summaries)
        self.total_combinations = _product(len(row.choices) for row in self.summaries)
        self._precompute()
        self.best_upper = self._upper_bound(())
        self.reported_upper = self.best_upper

    def _precompute(self):
        for summary in self.summaries:
            match_row, recall_row, zero_row, pred_row = [], [], [], []
            for choice in summary.choices:
                match_row.append(choice.expected_match)
                recall_row.append(choice.expected_recall_term)
                zero_row.append(choice.zero_reference_mass)
                pred_row.append(choice.predicted_count)
            self._expected_match.append(match_row)
            self._recall_terms.append(recall_row)
            self._zero_mass.append(zero_row)
            self._predicted.append(pred_row)

    # ------------------------------------------------------------------ bounds
    def _upper_bound(self, prefix):
        """Admissible upper bound on completions consistent with ``prefix``."""
        fixed_match = fsum(self._expected_match[pos][index]
                           for pos, index in enumerate(prefix))
        fixed_recall = fsum(self._recall_terms[pos][index]
                            for pos, index in enumerate(prefix))
        fixed_zero = 1.0
        fixed_pred = 0
        for pos, index in enumerate(prefix):
            fixed_zero *= self._zero_mass[pos][index]
            fixed_pred += self._predicted[pos][index]

        free_match = 0.0
        free_recall = 0.0
        free_zero = 1.0
        free_pred_min = 0
        for pos in range(len(prefix), len(self.summaries)):
            free_match = fsum((free_match, max(self._expected_match[pos])))
            free_recall = fsum((free_recall, max(self._recall_terms[pos])))
            free_zero *= max(self._zero_mass[pos])
            free_pred_min += min(self._predicted[pos])

        expected_tp = fsum((fixed_match, free_match))
        predicted_min = fixed_pred + free_pred_min
        precision_bound = 1.0 if predicted_min == 0 else min(1.0, 2.0 * expected_tp / predicted_min)

        recall_bound = fsum((2.0 * fsum((fixed_recall, free_recall)),
                             fixed_zero * free_zero))
        recall_bound = min(1.0, recall_bound)
        return _clamp(min(precision_bound, recall_bound))

    # ------------------------------------------------------------- public API
    def add_quota(self, amount):
        if amount < 0:
            raise ValueError('quota addition cannot be negative')
        self.quota += amount

    @property
    def quota_used(self):
        return len(self.submissions)

    @property
    def quota_remaining(self):
        return self.quota - self.quota_used

    def current_bounds(self):
        lower, upper = self._monotone_bounds()
        return lower, upper

    def legal_selection(self):
        """Return a legal whole-batch selection even when no quota remains."""
        indices = self.incumbent_indices if self.incumbent_indices is not None \
            else tuple(0 for _ in self.summaries)
        return self._selection(indices)

    def run(self, additional_quota=0, deadline=None, timeout=None):
        """Run one review round and return a :class:`ReviewResult`."""
        if additional_quota:
            self.add_quota(additional_quota)
        deadline_at = _deadline_at(deadline, timeout, self.deadline_budget)
        deadline_hit = False

        # Fresh quota first confirms the current incumbent officially, so a
        # reported incumbent is always backed by an audited submission.
        if (self.incumbent_indices is not None and self.quota_remaining > 0
                and not any(self._same_selection(self._record_indices(row),
                                                 self.incumbent_indices)
                            for row in self.submissions)):
            self._submit(self.incumbent_indices, self.incumbent_score)

        try:
            self._search(deadline_at)
        except _Deadline:
            deadline_hit = True

        lower, upper = self._publish_bounds()
        message = self._message(deadline_hit)
        if self.incumbent_indices is None and deadline_hit:
            raise ReviewTimeout(message)
        return self._snapshot(lower, upper, deadline_hit, message)

    # ----------------------------------------------------------------- search
    def _search(self, deadline_at):
        root = _Node((), self._upper_bound(()), self._order_key(()))
        heap = [root]
        ticks = 0
        while heap:
            ticks += 1
            if deadline_at is not None and time.monotonic() >= deadline_at:
                raise _Deadline('deadline expired')

            node = heapq.heappop(heap)
            if self.incumbent_score is not None and \
                    node.upper <= self.incumbent_score - SCORE_TOLERANCE:
                continue

            if len(node.prefix) == len(self.summaries):
                self._consider_complete(node.prefix)
                if self._heap_all_dominated(heap) and self.quota_used > 0:
                    self.proven_optimal = True
                    self.tie_resolved = True
                    return
                continue

            position = len(node.prefix)
            for index in range(len(self.summaries[position].choices)):
                prefix = node.prefix + (index,)
                upper = self._upper_bound(prefix)
                if self.incumbent_score is not None and \
                        upper <= self.incumbent_score - SCORE_TOLERANCE:
                    continue
                heapq.heappush(heap, _Node(prefix, upper, self._order_key(prefix)))

        if self.incumbent_indices is not None and self.quota_used > 0:
            self.proven_optimal = True
            self.tie_resolved = True

    def _heap_all_dominated(self, heap):
        if self.incumbent_score is None:
            return False
        return all(node.upper <= self.incumbent_score - SCORE_TOLERANCE for node in heap)

    def _consider_complete(self, indices):
        score = self.scorer.score_indices(indices)
        if self.incumbent_score is None:
            self._submit(indices, score)
            return
        if score > self.incumbent_score + SCORE_TOLERANCE:
            self._submit(indices, score)
            return
        if abs(score - self.incumbent_score) <= SCORE_TOLERANCE:
            # Canonical sentence-order tie break; keep the earlier identity.
            if self._order_key(indices) < self._order_key(self.incumbent_indices):
                self._submit(indices, score)

    def _submit(self, indices, score):
        if self.quota_remaining <= 0:
            # Without official quota we still retain a legal incumbent for
            # bound reporting, but never create an audit row.
            if self.incumbent_indices is None:
                self.incumbent_indices = tuple(indices)
                self.incumbent_score = score
                self.best_upper = min(self.best_upper, self._upper_bound(indices))
            return
        record = self.scorer.record({summary.sentence_id: index
                                     for summary, index in
                                     zip(self.summaries, indices, strict=True)})
        row = SubmissionRecord(
            submission_id=len(self.submissions) + 1,
            selection=record.selection,
            score=record.score,
            predicted_total=record.predicted_total,
            quota_remaining_after=self.quota_remaining - 1,
        )
        self.submissions.append(row)
        self.incumbent_indices = tuple(indices)
        self.incumbent_score = score
        self.best_upper = min(self.best_upper, self._upper_bound(indices))

    def _order_key(self, indices):
        return tuple(tuple(self.summaries[pos].choices[index].path)
                     for pos, index in enumerate(indices))

    def _record_indices(self, record):
        return tuple(summary.choice_index(path)
                     for summary, (sentence_id, path) in
                     zip(self.summaries, record.selection, strict=True))

    def _same_selection(self, left, right):
        return all(self.summaries[pos].choices[i].path ==
                   self.summaries[pos].choices[j].path
                   for pos, (i, j) in enumerate(zip(left, right, strict=True)))

    def _selection(self, indices):
        return tuple((summary.sentence_id, summary.choices[index].path)
                     for summary, index in zip(self.summaries, indices, strict=True))

    # ------------------------------------------------------------- publishing
    def _monotone_bounds(self):
        lower = self.reported_lower
        if self.incumbent_score is not None:
            lower = max(lower, self.incumbent_score)
        upper = min(self.reported_upper, self.best_upper)
        lower = min(lower, upper)
        return lower, upper

    def _publish_bounds(self):
        lower, upper = self._monotone_bounds()
        self.reported_lower = lower
        self.reported_upper = upper
        return lower, upper

    def _message(self, deadline_hit):
        if self.incumbent_indices is None:
            return ('deadline expired before the first scored choice was '
                    'confirmed; credible bounds only')
        if self.proven_optimal and self.tie_resolved:
            return 'batch optimum proven and ties resolved by canonical order'
        if deadline_hit:
            return 'deadline expired; returning confirmed incumbent and credible bounds'
        if self.quota_remaining == 0:
            return 'quota exhausted; returning legal choice and credible bounds'
        return 'search in progress; credible bounds reported'

    def _snapshot(self, lower, upper, deadline_hit, message):
        return ReviewResult(
            incumbent_selection=None if self.incumbent_indices is None
            else self._selection(self.incumbent_indices),
            incumbent_score=self.incumbent_score,
            lower_bound=lower,
            upper_bound=upper,
            optimal=self.proven_optimal,
            tie_resolved=self.tie_resolved,
            quota_total=self.quota,
            quota_used=self.quota_used,
            submissions=tuple(self.submissions),
            deadline_hit=deadline_hit,
            message=message,
        )


@dataclass(frozen=True, slots=True)
class _Node:
    prefix: tuple
    upper: float
    order: tuple

    def __lt__(self, other):
        if abs(self.upper - other.upper) > SCORE_TOLERANCE:
            return self.upper > other.upper
        return self.order < other.order


class _Deadline(Exception):
    pass


def _clamp(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _product(values):
    total = 1
    for value in values:
        total *= value
    return total


def _deadline_at(deadline, timeout, default):
    if deadline is not None:
        return float(deadline)
    if timeout is not None:
        return time.monotonic() + float(timeout)
    if default is not None:
        return time.monotonic() + float(default)
    return None
