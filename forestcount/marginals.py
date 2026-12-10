"""Constituent and alternative posteriors in original token coordinates."""
from math import exp

def constituents(result):
    return {node: exp(min(0.0, outside + result.interior[node] - result.log_mass))
            for node, outside in result.exterior.items()}

def alternatives(result):
    for (i, j, sym), exterior in result.exterior.items():
        for edge in result.forest.chart[i, j][sym]:
            weight = exterior + edge.weight + sum(result.interior[c] for c in edge.children)
            yield (i, j, sym), edge, exp(min(0.0, weight - result.log_mass))
