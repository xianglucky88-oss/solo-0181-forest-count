"""User constraints on exact span labels and mandatory brackets."""
from dataclasses import dataclass
from types import MappingProxyType

@dataclass(frozen=True)
class Constraints:
    allowed: object = None
    required: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        table = {} if self.allowed is None else {tuple(span): frozenset(labels) for span, labels in self.allowed.items()}
        object.__setattr__(self, 'allowed', MappingProxyType(table))
        object.__setattr__(self, 'required', tuple(tuple(bracket) for bracket in self.required))

    def validate(self, length):
        if any(len(s) != 2 or not all(type(i) is int for i in s) or not 0 <= s[0] < s[1] <= length
               for s in (*self.allowed, *self.required)):
            raise ValueError('constraint span outside sentence')
        for i, j in self.required:
            if any(i < a < j < b or a < i < b < j for a, b in self.required):
                raise ValueError('required brackets cross')

    def span(self, i, j):
        return all(not (i < a < j < b or a < i < b < j) for a, b in self.required)

    def label(self, i, j, symbol):
        allowed = self.allowed.get((i, j))
        return allowed is None or symbol in allowed

    def split(self, i, k, j):
        return all(not (i <= a < k < b <= j and (a, b) != (i, j)) for a, b in self.required)
