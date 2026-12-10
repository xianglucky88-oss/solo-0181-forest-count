"""Rule identities persist across probability updates."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Rule:
    key: str
    parent: str
    children: tuple[str, ...]
    probability: float

    def __post_init__(self):
        children = tuple(self.children)
        if not self.key or not self.parent or len(children) not in (1, 2) or not all(children):
            raise ValueError('expected an identified terminal or binary rule')
        if not isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError('invalid rule probability')
        object.__setattr__(self, 'children', children)
