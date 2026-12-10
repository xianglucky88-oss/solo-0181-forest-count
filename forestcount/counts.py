"""Project expected edge counts to persistent rule identities."""
from collections import defaultdict
from math import fsum
from .marginals import alternatives

def rule_counts(result):
    values = defaultdict(list)
    for _, edge, probability in alternatives(result):
        values[edge.key].append(probability)
    return {key: fsum(values[key]) for key in result.forest.grammar.by_key}
