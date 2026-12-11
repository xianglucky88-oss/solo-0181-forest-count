"""Brute-force enumeration oracle for finite derivations with unary rules.

The linear closure solver is trusted only if it agrees with an independent
reference that enumerates concrete finite derivation trees up to a unary-depth
cap and filters them by the same existential span annotations.  Generation is
memoized by ``(span, root symbol, remaining unary depth)``.
"""
from functools import lru_cache
from math import fsum


class _OTree:
    __slots__ = ("symbol", "span", "rule", "children", "weight")

    def __init__(self, symbol, span, rule, children, weight):
        self.symbol = symbol
        self.span = span
        self.rule = rule
        self.children = children
        self.weight = weight


class Oracle:
    def __init__(self, grammar, tokens, factor_masks, *, unary_cap=14):
        self.grammar = grammar
        self.tokens = tuple(tokens)
        self.factor_masks = factor_masks
        self.unary_cap = unary_cap
        self.by_parent = {}
        for rule in grammar.rules:
            self.by_parent.setdefault(rule.parent, []).append(rule)
        self.nonterminals = frozenset(rule.parent for rule in grammar.rules)
        self.label_order = {s: i for i, s in enumerate(sorted(self.nonterminals))}

    @lru_cache(maxsize=None)
    def trees(self, symbol, i, j, depth):
        """Finite trees rooted at ``symbol`` covering [i, j), unary depth left."""
        out = []
        # Base productions: lexical (width one) or binary (two closed children).
        if j == i + 1:
            for rule in self.by_parent.get(symbol, ()):
                if (len(rule.children) == 1
                        and rule.children[0] not in self.nonterminals
                        and rule.children[0] == self.tokens[i]
                        and rule.probability > 0):
                    out.append(_OTree(symbol, (i, j), rule, (), rule.probability))
        for k in range(i + 1, j):
            for rule in self.by_parent.get(symbol, ()):
                if len(rule.children) != 2 or rule.probability <= 0:
                    continue
                for left in self.trees(rule.children[0], i, k, self.unary_cap):
                    for right in self.trees(rule.children[1], k, j, self.unary_cap):
                        out.append(_OTree(symbol, (i, j), rule, (left, right),
                                          rule.probability * left.weight * right.weight))
        # One unary nonterminal edge on top of an identical-span child tree.
        if depth > 0:
            for rule in self.by_parent.get(symbol, ()):
                if (len(rule.children) == 1 and rule.children[0] in self.nonterminals
                        and rule.probability > 0):
                    for child in self.trees(rule.children[0], i, j, depth - 1):
                        out.append(_OTree(symbol, (i, j), rule, (child,),
                                          rule.probability * child.weight))
        return tuple(out)

    def _tree_satisfies(self, tree):
        nodes_by_span = {}

        def walk(node):
            nodes_by_span.setdefault(node.span, set()).add(node.symbol)
            for child in node.children:
                walk(child)

        walk(tree)
        # requirements: span -> tuple of slots; each slot is a tuple of allowed
        # label positions. Every slot must be witnessed by at least one node.
        for span, slots in self.factor_masks.items():
            label_positions = {
                self.label_order[label] for label in nodes_by_span.get(span, set())
            }
            for slot in slots:
                if not (label_positions & set(slot)):
                    return False
        return True

    def enumerate_root(self, root=None):
        root = self.grammar.start if root is None else root
        length = len(self.tokens)
        trees = self.trees(root, 0, length, self.unary_cap)
        valid = tuple(t for t in trees if self._tree_satisfies(t))
        mass = fsum(t.weight for t in valid)
        counts = {rule.key: 0.0 for rule in self.grammar.rules}

        def occurrences(node, key):
            """Structural count of a rule key in one concrete tree."""
            return (1 if node.rule.key == key else 0) + sum(
                occurrences(child, key) for child in node.children)

        # Mass-weighted usage: each whole-tree probability times the number of
        # times the rule occurs in that tree.  Using node subtree weights here
        # would double-count the memoized/shared subtrees.
        for tree in valid:
            for key in counts:
                counts[key] += tree.weight * occurrences(tree, key)
        # Conditional expected usage: mass-weighted counts divided by the total
        # valid mass, matching the solver's posterior-normalized readings.
        if mass > 0:
            counts = {key: value / mass for key, value in counts.items()}
        return mass, counts, len(trees), len(valid)
