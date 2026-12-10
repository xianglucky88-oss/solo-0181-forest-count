"""Resolve the root of a forest and distinguish unreachable roots."""
class Unparseable(ValueError):
    pass

def root_node(forest, start=None):
    root = (0, len(forest.tokens), forest.grammar.start if start is None else start)
    if root[2] not in forest.chart.get(root[:2], ()):
        raise Unparseable(f'no full parse for {root[2]}')
    return root
