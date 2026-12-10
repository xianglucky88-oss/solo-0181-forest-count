"""Measure ambiguity of entire trees rather than local chart cells."""
from math import fsum, log
from .counts import rule_counts

def tree_entropy(result):
    counts = rule_counts(result)
    expected_log_weight = fsum(counts[r.key] * log(r.probability)
                               for r in result.forest.grammar.rules if r.probability)
    return max(0.0, result.log_mass - expected_log_weight)
