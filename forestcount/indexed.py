"""Index positive-mass rules by terminal or viable child pair."""
from collections import defaultdict
from math import log
from types import MappingProxyType
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class RuleIndex:
    lexical: object
    binary: object

def index_rules(rules):
    nonterminals = frozenset(rule.parent for rule in rules)
    lexical = defaultdict(list)
    binary = defaultdict(list)
    for rule in sorted(rules, key=lambda item: item.key):
        if rule.probability:
            if len(rule.children) == 1:
                # A one-child rule whose child is itself a nonterminal is a
                # unary nonterminal production, handled by the unary closure,
                # not the lexical index keyed by terminal tokens.
                if rule.children[0] in nonterminals:
                    continue
                target, key = lexical, rule.children[0]
            else:
                target, key = binary, rule.children
            target[key].append((rule, log(rule.probability)))
    return RuleIndex(*(MappingProxyType({k: tuple(v) for k, v in t.items()}) for t in (lexical, binary)))
