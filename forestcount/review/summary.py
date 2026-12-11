"""Per-sentence inference summaries that can leave an endpoint.

A :class:`SentenceSummary` contains no forest: only the legal tree identities,
their bracket counts and posterior reward distributions. The review endpoint
can therefore score whole-batch choices exactly while the original sentence
and its complete forest remain on their owning endpoint.
"""
from dataclasses import dataclass
from math import fsum

from .brackets import candidate_count
from .derivations import count_derivations, log_tree_posterior
from .distributions import (distribution_from_json, distribution_to_json,
                            expected_recall_ratio, expected_reference,
                            reward_distribution, zero_mass)
from .identity import canonical_trees, tree_path


class NoSummaryError(ValueError):
    pass


class DuplicateSummaryError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ChoiceMoments:
    """Posterior reward distribution for one legal tree of one sentence."""
    path: tuple[tuple[str, int], ...]
    log_probability: float
    predicted_count: int
    distribution: dict  # {(reference_count, match_count): probability}

    @property
    def expected_match(self):
        from .distributions import expected_match
        return expected_match(self.distribution)

    @property
    def expected_recall_term(self):
        """E[m/a] with zero-reference draws excluded."""
        return expected_recall_ratio(self.distribution)

    @property
    def zero_reference_mass(self):
        return zero_mass(self.distribution)

    def to_json(self):
        return {'path': [[rule, split] for rule, split in self.path],
                'log_probability': self.log_probability,
                'predicted_count': self.predicted_count,
                'distribution': distribution_to_json(self.distribution)}

    @classmethod
    def from_json(cls, payload):
        return cls(tuple((rule, int(split)) for rule, split in payload['path']),
                   float(payload['log_probability']),
                   int(payload['predicted_count']),
                   distribution_from_json(payload['distribution']))


@dataclass(frozen=True, slots=True)
class SentenceSummary:
    sentence_id: str
    token_count: int
    labels: tuple[str, ...] | None
    choices: tuple[ChoiceMoments, ...]
    reference_distribution: dict  # {reference_count: probability}, choice independent
    expected_reference: float
    posterior_log_mass: float
    derivation_count: int

    def __post_init__(self):
        if not self.choices:
            raise NoSummaryError(f'no legal tree for sentence {self.sentence_id}')
        paths = [choice.path for choice in self.choices]
        if len(set(paths)) != len(paths):
            raise DuplicateSummaryError(f'duplicate tree identity for {self.sentence_id}')
        if not all(0.0 <= probability <= 1.0
                   for choice in self.choices
                   for probability in choice.distribution.values()):
            raise ValueError('reward distribution outside [0, 1]')

    def choice_index(self, path):
        for index, choice in enumerate(self.choices):
            if choice.path == tuple(path):
                return index
        raise KeyError(f'unknown tree for sentence {self.sentence_id}')

    def order_key(self):
        """Stable sentence identity ordering independent of arrival order."""
        return self.sentence_id

    def to_json(self):
        return {'sentence_id': self.sentence_id,
                'token_count': self.token_count,
                'labels': None if self.labels is None else list(self.labels),
                'choices': [choice.to_json() for choice in self.choices],
                'reference_distribution': [[count, probability]
                                           for count, probability in
                                           sorted(self.reference_distribution.items())],
                'expected_reference': self.expected_reference,
                'posterior_log_mass': self.posterior_log_mass,
                'derivation_count': self.derivation_count}

    @classmethod
    def from_json(cls, payload):
        labels = None if payload['labels'] is None else tuple(payload['labels'])
        reference_distribution = {int(count): float(probability)
                                  for count, probability in payload['reference_distribution']}
        return cls(payload['sentence_id'], int(payload['token_count']), labels,
                   tuple(ChoiceMoments.from_json(row) for row in payload['choices']),
                   reference_distribution,
                   float(payload['expected_reference']),
                   float(payload['posterior_log_mass']),
                   int(payload['derivation_count']))


def summarize(sentence_id, post, labels=None, limit=None):
    """Build the endpoint summary for one posterior forest.

    ``labels`` restricts scoring to the given constituent labels; ``None``
    scores every labelled non-lexical span. Tree identities are published in
    the canonical review tie order.
    """
    forest = post.forest
    trees = canonical_trees(forest, post, limit=limit)
    choices = []
    reference_distribution = None
    for tree in trees:
        distribution = reward_distribution(forest, post, tree, labels)
        if reference_distribution is None:
            reference_distribution = _marginal_reference(distribution)
        choices.append(ChoiceMoments(
            path=tree_path(tree),
            log_probability=log_tree_posterior(tree, post),
            predicted_count=candidate_count(tree, labels),
            distribution=dict(distribution),
        ))
    return SentenceSummary(
        sentence_id=sentence_id,
        token_count=len(forest.tokens),
        labels=None if labels is None else tuple(labels),
        choices=tuple(choices),
        reference_distribution=dict(reference_distribution),
        expected_reference=fsum(count * probability
                                for count, probability in reference_distribution.items()),
        posterior_log_mass=post.log_mass,
        derivation_count=count_derivations(forest, post.root),
    )


def _marginal_reference(reward_distribution):
    marginal = {}
    for (count, _matches), probability in reward_distribution.items():
        marginal[count] = marginal.get(count, 0.0) + probability
    return dict(sorted(marginal.items()))


def restore_summary(payload):
    """Rebuild a summary from a plain JSON payload (arrival-order independent)."""
    return SentenceSummary.from_json(payload)


def choice_moments(summary, path):
    """Look up the moments of one canonical tree identity on a summary."""
    return summary.choices[summary.choice_index(path)]
