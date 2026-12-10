"""A reconstructed tree preserves label, span, production and terminal."""
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Tree:
    span: tuple[int, int]
    symbol: str
    rule: str
    children: tuple['Tree', ...] = ()
    terminal: str | None = None

def make_tree(forest, node, edge, children=()):
    i, j, label = node
    return Tree((i, j), label, edge.key, children, None if children else forest.tokens[i])
