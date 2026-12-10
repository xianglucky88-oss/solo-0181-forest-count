"""Publish a new grammar with independent parent normalization."""
from collections import defaultdict
from dataclasses import replace
from math import fsum, isfinite
from .grammar import Grammar

def reestimate(grammar, statistics, pseudocount=0.0):
    if not isfinite(pseudocount) or pseudocount < 0:
        raise ValueError('invalid pseudocount')
    counts = dict(statistics.expected)
    if statistics.unreachable or counts.keys() != grammar.by_key.keys():
        raise ValueError('incomplete or incompatible statistics')
    weights = {key: count + pseudocount for key, count in counts.items()}
    if any(not isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError('invalid rule count')
    groups = defaultdict(list)
    for rule in grammar.rules:
        groups[rule.parent].append(weights[rule.key])
    totals = {sym: fsum(group) for sym, group in groups.items()}
    return Grammar(grammar.start, tuple(replace(r, probability=weights[r.key] / totals[r.parent])
                                        if totals[r.parent] else r for r in grammar.rules))
