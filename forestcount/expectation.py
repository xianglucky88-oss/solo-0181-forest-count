"""Compute expected rule counts respecting the observation masks."""
from collections import defaultdict
from math import fsum
from .chart import parse
from .corpus import validate_corpus
from .counts import rule_counts
from .posterior import posterior
from .root import Unparseable
from .stats import Statistics

def expectation(grammar, corpus):
    expected = defaultdict(list)
    masses, weights, rejected = [], [], []
    for sentence in validate_corpus(corpus):
        forest = parse(grammar, sentence.tokens, sentence.constraints)
        try:
            evidence = posterior(forest)
        except Unparseable:
            rejected.append(sentence.key)
            continue
        masses.append(sentence.weight * evidence.log_mass)
        weights.append(sentence.weight)
        for key, count in rule_counts(evidence).items():
            expected[key].append(sentence.weight * count)
    return Statistics(fsum(masses), tuple((r.key, fsum(expected[r.key])) for r in grammar.rules),
                      tuple(rejected), fsum(weights))
