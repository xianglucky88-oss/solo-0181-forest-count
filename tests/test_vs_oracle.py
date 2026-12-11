"""Cross-validate the certified solver against the brute-force oracle."""
import sys
from itertools import combinations
from math import isclose

sys.path.insert(0, "/workspace")

from forestcount import (AnnotationShard, Grammar, Rule, SpanAnnotation, publish,
                         review_sentence)
from tests.oracle import Oracle


def grammar_loop():
    # A unary loop A -> A with a positive-weight exit A -> B; B terminates.
    return Grammar("S", (
        Rule("lex-A", "A", ("t",), 0.4),
        Rule("u-AA", "A", ("A",), 0.4),
        Rule("u-AB", "A", ("B",), 0.2),
        Rule("lex-B", "B", ("t",), 1.0),
        Rule("u-SA", "S", ("A",), 0.4),
        Rule("u-SB", "S", ("B",), 0.3),
        Rule("bin-S", "S", ("S", "S"), 0.3),
    ))


def grammar_chain():
    # Pure unary chain S -> X -> Y -> terminal, plus binary branching.
    return Grammar("S", (
        Rule("lex-Y", "Y", ("w",), 1.0),
        Rule("u-XY", "X", ("Y",), 0.6),
        Rule("u-XX", "X", ("X",), 0.4),
        Rule("u-SX", "S", ("X",), 0.7),
        Rule("bin-S", "S", ("S", "X"), 0.3),
    ))


def masks_for(grammar, tokens, annotations):
    label_order = {s: i for i, s in enumerate(sorted({r.parent for r in grammar.rules}))}
    table, _ = publish((AnnotationShard("e", tuple(annotations)),), label_order)
    return table.requirements_for("s", len(tokens))


def check(grammar, tokens, annotations, label, *, cap=28, tol=1e-7):
    factor_masks = masks_for(grammar, tokens, annotations)
    result = review_sentence(grammar, "s", tokens, factor_masks)
    oracle = Oracle(grammar, tokens, factor_masks, unary_cap=cap)
    o_mass, o_counts, n_trees, n_valid = oracle.enumerate_root()
    if o_mass == 0.0:
        assert result.mass == 0.0, (label, result.mass)
        print(f"  {label}: both zero ({n_valid}/{n_trees} trees valid)")
        return
    assert result.mass > 0, (label, result.status)
    rel = abs(result.mass - o_mass) / o_mass
    assert rel <= tol, (label, "mass", result.mass, o_mass, rel)
    for key, expected in o_counts.items():
        got = result.expected[key]
        denom = max(1.0, abs(expected))
        assert abs(got - expected) / denom <= tol, (label, key, got, expected)
    print(f"  {label}: mass={result.mass:.8f} rel={rel:.2e} valid={n_valid}")


def main():
    g = grammar_loop()
    spans1 = [(0, 1)]
    labels1 = ["A", "B", "S"]
    print("grammar_loop, one token:")
    check(g, ("t",), [], "no-annotation")
    for span in spans1:
        for size in (1, 2, 3):
            for combo in combinations(labels1, size):
                ann = [SpanAnnotation("s", span, frozenset(combo))]
                check(g, ("t",), ann, f"span{span} labels{combo}")
    print("grammar_loop, three tokens (binary + unary):")
    ann_sets = [
        [],
        [SpanAnnotation("s", (0, 2), frozenset(("S",)))],
        [SpanAnnotation("s", (2, 3), frozenset(("B",)))],
        [SpanAnnotation("s", (0, 2), frozenset(("A", "S"))),
         SpanAnnotation("s", (2, 3), frozenset(("B",)))],
        [SpanAnnotation("s", (1, 3), frozenset(("A",)))],
        [SpanAnnotation("s", (0, 3), frozenset(("S",)))],
    ]
    for ann in ann_sets:
        check(g, ("t", "t", "t"), ann, f"anns={[ (a.span, tuple(sorted(a.labels))) for a in ann ]}")

    print("grammar_chain:")
    gc = grammar_chain()
    check(gc, ("w",), [], "chain no-annotation", cap=32)
    check(gc, ("w",), [SpanAnnotation("s", (0, 1), frozenset(("X",)))], "chain require X", cap=32)
    check(gc, ("w",), [SpanAnnotation("s", (0, 1), frozenset(("Y",)))], "chain require Y", cap=32)
    check(gc, ("w", "w"), [SpanAnnotation("s", (1, 2), frozenset(("X", "Y")))],
          "chain two tokens", cap=26)
    print("ALL CROSS-VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()
