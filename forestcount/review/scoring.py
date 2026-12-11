"""Exact expected micro-averaged F1 scoring over endpoint summaries.

Reference draws are independent across sentences and follow each sentence
forest posterior. Each summary choice publishes the joint distribution of its
reference bracket count and its match count. The review endpoint convolves the
per-sentence independent distributions into a whole-batch
``(reference_total, match_total)`` distribution and evaluates the expectation
exactly, including the both-empty perfect-score convention from the original
scorer.
"""
from dataclasses import dataclass
from math import fsum

from .summary import DuplicateSummaryError, SentenceSummary as SentenceSummaryLike


@dataclass(frozen=True, slots=True)
class ScoredChoice:
    """One whole-batch selection and its exact expected micro F1."""
    selection: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
    score: float
    predicted_total: int
    joint: dict
    empty_mass: float

    def to_json(self):
        return {'selection': [[sentence_id, [list(event) for event in path]]
                               for sentence_id, path in self.selection],
                'score': self.score,
                'predicted_total': self.predicted_total,
                'joint': [[a, m, probability]
                          for (a, m), probability in sorted(self.joint.items())],
                'empty_mass': self.empty_mass}


@dataclass(frozen=True, slots=True)
class Scorer:
    """Stateless review-end scorer built only from endpoint summaries."""
    summaries: tuple[SentenceSummaryLike, ...]

    def __post_init__(self):
        ordered = tuple(sorted(self.summaries, key=lambda row: row.order_key()))
        object.__setattr__(self, 'summaries', ordered)
        ids = [row.sentence_id for row in ordered]
        if len(set(ids)) != len(ids):
            raise DuplicateSummaryError('duplicate sentence identity in batch')

    def _resolve(self, assignment):
        resolved = []
        for summary in self.summaries:
            value = assignment[summary.sentence_id]
            if isinstance(value, int):
                index = value
            else:
                index = summary.choice_index(tuple(value))
            if not 0 <= index < len(summary.choices):
                raise KeyError(f'illegal choice for sentence {summary.sentence_id}')
            resolved.append(index)
        return tuple(resolved)

    def predicted_total(self, indices):
        return sum(summary.choices[index].predicted_count
                   for summary, index in zip(self.summaries, indices, strict=True))

    def joint_distribution(self, indices):
        """Whole-batch ``(reference_total, match_total)`` probability map."""
        joint = {(0, 0): 1.0}
        for summary, index in zip(self.summaries, indices, strict=True):
            distribution = summary.choices[index].distribution
            convolved = {}
            for (a1, m1), p1 in joint.items():
                for (a2, m2), p2 in distribution.items():
                    key = (a1 + a2, m1 + m2)
                    convolved[key] = convolved.get(key, 0.0) + p1 * p2
            joint = {key: value for key, value in convolved.items() if value > 0.0}
        return joint

    def score_indices(self, indices):
        predicted = self.predicted_total(indices)
        joint = self.joint_distribution(indices)
        return expected_micro_f1(predicted, joint)

    def score(self, assignment):
        return self.score_indices(self._resolve(assignment))

    def totals(self, assignment):
        indices = self._resolve(assignment)
        predicted = self.predicted_total(indices)
        joint = self.joint_distribution(indices)
        reference = fsum(count * probability
                         for (count, _), probability in joint.items())
        matches = fsum(matches * probability
                       for (_, matches), probability in joint.items())
        return predicted, matches, reference

    def record(self, assignment):
        indices = self._resolve(assignment)
        predicted = self.predicted_total(indices)
        joint = self.joint_distribution(indices)
        score = expected_micro_f1(predicted, joint)
        selection = tuple((summary.sentence_id, summary.choices[index].path)
                          for summary, index in zip(self.summaries, indices, strict=True))
        empty_mass = fsum(probability for (count, _), probability in joint.items()
                          if count == 0)
        return ScoredChoice(selection, score, predicted, joint, empty_mass)


def expected_micro_f1(predicted_total, joint):
    """Exact expectation over the joint reference/match distribution.

    When both sides are empty the original scorer returns one; otherwise the
    harmonic mean uses the deterministic predicted total and this draw's
    reference and matched bracket totals.
    """
    if predicted_total == 0:
        empty_mass = fsum(probability for (count, _), probability in joint.items()
                          if count == 0)
        nonempty = [(key, probability) for key, probability in joint.items()
                    if key[0] > 0]
        if not nonempty:
            return 1.0
        scored = fsum(probability * _harmonic(predicted_total, count, matches)
                      for (count, matches), probability in nonempty)
        # Empty reference with empty prediction contributes the perfect score.
        return empty_mass * 1.0 + scored
    return fsum(probability * _harmonic(predicted_total, count, matches)
                for (count, matches), probability in joint.items())


def _harmonic(predicted, reference, matches):
    denominator = predicted + reference
    if denominator == 0:
        return 1.0
    return 2.0 * matches / denominator


def micro_f1(predicted_total, expected_match_total, expected_reference_total):
    """Linear approximation retained only for diagnostic comparisons."""
    if predicted_total == 0 and expected_reference_total == 0.0:
        return 1.0
    denominator = predicted_total + expected_reference_total
    if denominator == 0.0:
        return 1.0
    return 2.0 * expected_match_total / denominator


def exact_batch_score(scorer, assignment):
    """Convenience wrapper returning the exact score of one whole-batch choice."""
    return scorer.score(assignment)


def oracle_best(scorer):
    """Exhaustive optimum; only feasible when the combination space is small."""
    best_indices = None
    best_score = -1.0
    for indices in _all_assignments(scorer.summaries):
        score = scorer.score_indices(indices)
        if score > best_score + 1e-15:
            best_score = score
            best_indices = indices
    assignment = {summary.sentence_id: index
                  for summary, index in zip(scorer.summaries, best_indices, strict=True)}
    return scorer.record(assignment)


def _all_assignments(summaries):
    def expand(position, prefix):
        if position == len(summaries):
            yield tuple(prefix)
            return
        for index in range(len(summaries[position].choices)):
            prefix.append(index)
            yield from expand(position + 1, prefix)
            prefix.pop()

    yield from expand(0, [])
