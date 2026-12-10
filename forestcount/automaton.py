"""Deterministic bottom-up annotations keyed by production identity."""
from dataclasses import dataclass, field
from itertools import product
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Transition:
    rule: str
    children: tuple[int, ...]
    target: int

    def __post_init__(self):
        object.__setattr__(self, 'children', tuple(self.children))
        if not self.rule or len(self.children) not in (0, 2):
            raise ValueError('tree transition must refer to a lexical or binary production')


@dataclass(frozen=True, slots=True)
class TreeAutomaton:
    states: int
    transitions: tuple[Transition, ...]
    accepting: frozenset[int]
    table: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.states) is not int or not 1 <= self.states <= 128:
            raise ValueError('invalid tree automaton state count')
        transitions = tuple(self.transitions)
        accepting = frozenset(self.accepting)
        if any(not self._known(state) for state in accepting):
            raise ValueError('unknown accepting state')
        table = {}
        for transition in transitions:
            if any(not self._known(state) for state in (*transition.children, transition.target)):
                raise ValueError('unknown transition state')
            key = transition.rule, transition.children
            if key in table:
                raise ValueError('tree automaton must be deterministic')
            table[key] = transition.target
        object.__setattr__(self, 'table', MappingProxyType(table))
        object.__setattr__(self, 'transitions', transitions)
        object.__setattr__(self, 'accepting', accepting)

    def _known(self, state):
        return type(state) is int and 0 <= state < self.states

    def validate_grammar(self, grammar):
        for transition in self.transitions:
            production = grammar.by_key.get(transition.rule)
            if production is None or (len(production.children) == 2) != bool(transition.children):
                raise ValueError('transition arity or rule does not match the grammar')

    def classify(self, tree):
        children = tuple(self.classify(child) for child in tree.children)
        return self.table.get((tree.rule, children))


def occurrence_automaton(grammar, marked_rules, maximum, accepted=None, *, transition_limit=300_000):
    marked = frozenset(marked_rules)
    if not marked <= grammar.by_key.keys() or type(maximum) is not int or not 0 <= maximum <= 126:
        raise ValueError('invalid occurrence constraint')
    if type(transition_limit) is not int or transition_limit < 1:
        raise ValueError('invalid occurrence transition budget')
    overflow = maximum + 1
    states = range(overflow + 1)
    required = sum(1 if len(r.children) == 1 else len(states) ** 2 for r in grammar.rules)
    if required > transition_limit:
        raise ValueError('occurrence transition budget exceeded')
    transitions = []
    for rule in grammar.rules:
        increment = int(rule.key in marked)
        children = ((),) if len(rule.children) == 1 else product(states, repeat=2)
        for pair in children:
            transitions.append(Transition(rule.key, pair, min(overflow, sum(pair) + increment)))
    return TreeAutomaton(len(states), transitions,
                         frozenset(range(maximum + 1) if accepted is None else accepted))
