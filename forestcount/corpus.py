"""Weighted independent observations with per-sentence hard supervision."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Sentence:
    key: str
    tokens: tuple[str, ...]
    weight: float = 1.0
    constraints: object = None

    def __post_init__(self):
        if not self.key or not isfinite(self.weight) or self.weight <= 0:
            raise ValueError('invalid sentence key or weight')
        object.__setattr__(self, 'tokens', tuple(self.tokens))

def validate_corpus(items):
    items = tuple(items)
    if not items or len({x.key for x in items}) != len(items):
        raise ValueError('corpus requires distinct sentence keys')
    return items
