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
    lexical = defaultdict(list)
    binary = defaultdict(list)
    for rule in sorted(rules, key=lambda item: item.key):
        if rule.probability:
            target, key = (lexical, rule.children[0]) if len(rule.children) == 1 else (binary, rule.children)
            target[key].append((rule, log(rule.probability)))
    return RuleIndex(*(MappingProxyType({k: tuple(v) for k, v in t.items()}) for t in (lexical, binary)))
