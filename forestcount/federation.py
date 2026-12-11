"""Federated review across endpoints with span-identity-only aggregation.

Each endpoint keeps its own token stream and its own raw annotations private.
What leaves an endpoint is either

* an opaque annotation :class:`~forestcount.annotations.FactorTable` -- per
  label-position indicator bits keyed by sentence and span identity, never a
  label name or a token; or
* a numeric :class:`~forestcount.ureview.ReviewResult` envelope for a sentence
  it was asked to solve, again keyed only by sentence identity.

The aggregator merges annotation factors (an associative, commutative union),
decides which endpoint solves each sentence, and combines the returned
envelopes.  Because every merge is order-independent and the inside/adjoint
math is deterministic, changing annotation sharding, sentence assignment or
reply order reproduces the centralized joint mass and per-rule expectations
exactly, and the original endpoint attribution is preserved alongside it.
"""
from dataclasses import dataclass
from math import fsum, log
from types import MappingProxyType

from .annotations import FactorTable, publish
from .ureview import (CERTIFIED_NONZERO, DECIDED_ZERO, UNCONFIRMED, ReviewResult,
                      review_sentence)


@dataclass(frozen=True, slots=True)
class Endpoint:
    """One review endpoint: the sentences and annotations it can read."""

    name: str
    tokens: object                       # sentence -> token tuple
    shards: tuple = ()

    def __post_init__(self):
        if not self.name:
            raise ValueError("endpoint needs a name")
        object.__setattr__(self, "tokens", MappingProxyType(dict(self.tokens)))


@dataclass(frozen=True, slots=True)
class FederatedReport:
    sentence_results: object
    total_mass: object
    total_log_mass: float
    expected: object
    statuses: object
    attribution: object
    trusted: bool

    @property
    def all_certified(self):
        return self.trusted


def _label_order(grammar):
    return {symbol: pos for pos, symbol in enumerate(sorted(
        {rule.parent for rule in grammar.rules}))}


def _merge_tables(tables):
    """Associative/commutative merge of aggregator-visible factor tables.

    Each span holds a set of requirement slots (a slot is a tuple of allowed
    label positions).  Merging unions the slot sets, so sharding, endpoint
    reassignment and reply order cannot change the published requirements.
    """
    merged = {}
    for table in tables:
        for sentence, spans in table.factors.items():
            sentence_bucket = merged.setdefault(sentence, {})
            for span, slots in spans.items():
                sentence_bucket.setdefault(span, set()).update(slots)
    frozen = {
        sentence: MappingProxyType({
            span: tuple(sorted(slot_set)) for span, slot_set in span_slots.items()
        })
        for sentence, span_slots in merged.items()
    }
    return FactorTable(tables[0].label_order, MappingProxyType(frozen))


def _zero_expected(grammar):
    return {rule.key: 0.0 for rule in grammar.rules}


def federated_review(grammar, endpoints, *, assignment=None, reply_order=None,
                     timeout=None, time_fn=None):
    """Run the federated protocol and aggregate the returned envelopes.

    ``assignment`` optionally maps each sentence to the endpoint that solves
    it (it must be an endpoint holding that sentence's tokens).  When omitted,
    sentences are assigned deterministically to their first holding endpoint.
    ``reply_order`` is an optional permutation of sentence keys controlling the
    envelope arrival order; the aggregated numbers must not depend on it.
    """
    from time import monotonic
    time_fn = time_fn or monotonic
    label_order = _label_order(grammar)
    holder = {}
    for endpoint in endpoints:
        for sentence in endpoint.tokens:
            holder.setdefault(sentence, []).append(endpoint.name)
    if assignment is None:
        assignment = {sentence: names[0] for sentence, names in holder.items()}
    else:
        assignment = dict(assignment)
        for sentence, endpoint_name in assignment.items():
            if endpoint_name not in holder.get(sentence, ()):
                raise ValueError("assigned endpoint does not hold the sentence")
    endpoint_by_name = {endpoint.name: endpoint for endpoint in endpoints}

    # Aggregator-side factor union: only span identity and indicator bits move.
    tables = [publish(endpoint.shards, label_order)[0] for endpoint in endpoints]
    factor_table = _merge_tables(tables)

    sentence_keys = list(holder)
    if reply_order is None:
        reply_order = tuple(sentence_keys)
    elif sorted(reply_order) != sorted(sentence_keys):
        raise ValueError("reply order must permute every sentence once")

    results = {}
    attribution = {}
    for sentence in reply_order:
        endpoint = endpoint_by_name[assignment[sentence]]
        tokens = endpoint.tokens[sentence]
        requirements = factor_table.requirements_for(sentence, len(tokens))
        result = review_sentence(grammar, sentence, tokens, requirements,
                                 timeout=timeout, time_fn=time_fn)
        results[sentence] = result
        attribution[sentence] = assignment[sentence]

    return _aggregate(grammar, results, attribution, factor_table)


def centralized_review(grammar, sentences, *, timeout=None, time_fn=None):
    """The same computation with every annotation held in one place.

    ``sentences`` maps a sentence to ``(tokens, shards)``.  This is the
    reference joint distribution the federated protocol must reproduce.
    """
    from time import monotonic
    time_fn = time_fn or monotonic
    label_order = _label_order(grammar)
    all_shards = tuple(shard for _tokens, shards in sentences.values() for shard in shards)
    factor_table, _owners = publish(all_shards, label_order)
    results = {}
    for sentence, (tokens, _shards) in sentences.items():
        requirements = factor_table.requirements_for(sentence, len(tokens))
        results[sentence] = review_sentence(grammar, sentence, tokens, requirements,
                                            timeout=timeout, time_fn=time_fn)
    attribution = {sentence: "central" for sentence in sentences}
    return _aggregate(grammar, results, attribution, factor_table)


def _aggregate(grammar, results, attribution, factor_table):
    expected = _zero_expected(grammar)
    masses = []
    statuses = {}
    trusted = True
    for sentence, result in results.items():
        statuses[sentence] = result.status
        masses.append(result.mass)
        if result.status == UNCONFIRMED:
            trusted = False
        for key, value in result.expected.items():
            expected[key] += value
    total_mass = fsum(masses)
    # Sentence masses are independent; the joint mass over the whole corpus is
    # their product, reported in log coordinates for stability.
    total_log = fsum(log(m) for m in masses if m > 0.0)
    ordered_results = MappingProxyType(dict(sorted(results.items())))
    return FederatedReport(
        ordered_results, total_mass, total_log,
        MappingProxyType(expected), MappingProxyType(statuses),
        MappingProxyType(attribution), trusted,
    )
