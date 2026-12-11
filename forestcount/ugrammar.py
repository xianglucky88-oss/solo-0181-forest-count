"""Fixed-syntax unary nonterminal productions and their normalized indexes.

The library already represents a lexical production as a one-child
:class:`~forestcount.rules.Rule` whose child is a terminal token.  A *unary
nonterminal* rule keeps the same fixed ``Rule`` syntax but its single child is
itself a nonterminal, so the two kinds are distinguished by whether the child
is declared as the parent of some rule (i.e. belongs to the nonterminal
vocabulary).  Unary rules share the parent normalization with every other rule
of the same left-hand side; :class:`~forestcount.grammar.Grammar` already
enforces that the weights leaving each parent sum to one.
"""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class UnaryIndex:
    """Positive-mass unary nonterminal rules indexed for closure solving.

    ``outgoing[parent]`` lists ``(child, probability, rule_key)`` triples and
    ``incoming[child]`` lists the same triples keyed by child symbol.  Rules
    are kept in rule-key order so every consumer walks them deterministically,
    which is what keeps centralized and federated results bit-identical.
    """

    unary: object
    outgoing: object
    incoming: object
    nonterminals: frozenset[str]


def is_lexical(rule, nonterminals):
    """A one-child rule is lexical unless its child is a nonterminal."""
    return len(rule.children) == 1 and rule.children[0] not in nonterminals


def is_unary_nonterminal(rule, nonterminals):
    return len(rule.children) == 1 and rule.children[0] in nonterminals


def unary_index(grammar):
    nonterminals = frozenset(rule.parent for rule in grammar.rules)
    unary = tuple(
        rule
        for rule in sorted(grammar.rules, key=lambda item: item.key)
        if is_unary_nonterminal(rule, nonterminals)
    )
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for rule in unary:
        if rule.probability <= 0:
            continue
        child = rule.children[0]
        triple = (rule.parent, rule.probability, rule.key)
        # outgoing[parent] lists the rules leaving a symbol; incoming[child]
        # lists the unary parents that can produce a given child symbol.
        outgoing[rule.parent].append((child, rule.probability, rule.key))
        incoming[child].append(triple)
    freeze = lambda table: MappingProxyType(
        {symbol: tuple(rows) for symbol, rows in table.items()}
    )
    return UnaryIndex(unary, freeze(outgoing), freeze(incoming), nonterminals)


def rule_kind(grammar, rule):
    """Return ``'lexical'``, ``'unary'`` or ``'binary'`` for a grammar rule."""
    nonterminals = frozenset(item.parent for item in grammar.rules)
    if len(rule.children) == 2:
        return "binary"
    return "unary" if is_unary_nonterminal(rule, nonterminals) else "lexical"
