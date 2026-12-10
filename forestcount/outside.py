"""Accumulate all parent contexts of a reachable chart node."""
from .cells import spans
from .logmass import ZERO, add

def outside(forest, root, interior):
    context = {root: 0.0}
    for i, j in spans(len(forest.tokens), reverse=True):
        for label, edges in forest.chart.get((i, j), {}).items():
            parent = (i, j, label)
            if parent not in context:
                continue
            for edge in edges:
                if edge.children:
                    left, right = edge.children
                    score = context[parent] + edge.weight
                    context[left] = add(context.get(left, ZERO), score + interior[right])
                    context[right] = add(context.get(right, ZERO), score + interior[left])
    return context
