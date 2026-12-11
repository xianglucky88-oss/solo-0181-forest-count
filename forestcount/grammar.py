"""A normalized binary/lexical grammar with immutably attached indexes."""
from collections import defaultdict
from math import fsum, isclose
from types import MappingProxyType
from dataclasses import dataclass, field
from .indexed import index_rules
from .rules import Rule

@dataclass(frozen=True, slots=True)
class Grammar:
    start: str
    rules: tuple[Rule, ...]
    indexed: object = field(init=False, repr=False, compare=False)
    by_key: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        rules = tuple(self.rules)
        keys = {r.key: r for r in rules}
        parents = defaultdict(list)
        for rule in rules:
            parents[rule.parent].append(rule.probability)
        if len(keys) != len(rules) or self.start not in parents:
            raise ValueError('duplicate rule key or undefined start')
        if any(child not in parents for r in rules if len(r.children) == 2 for child in r.children):
            raise ValueError('undefined nonterminal')
        # One-child rules need no extra check: a child in `parents` is a unary
        # nonterminal production, any other child is a lexical terminal token.
        if any(not isclose(fsum(weights), 1, rel_tol=1e-12, abs_tol=0) for weights in parents.values()):
            raise ValueError('all rules from a parent must sum to one')
        object.__setattr__(self, 'rules', rules)
        object.__setattr__(self, 'indexed', index_rules(rules))
        object.__setattr__(self, 'by_key', MappingProxyType(keys))
