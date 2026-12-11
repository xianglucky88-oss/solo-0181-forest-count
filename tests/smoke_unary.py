"""Hand-checkable smoke tests for the unary closure and federated review.

Run with: python3 -I tests/smoke_unary.py
"""
import sys
from math import isclose, log

sys.path.insert(0, "/workspace")

from forestcount import (AnnotationShard, CERTIFIED_NONZERO, DECIDED_ZERO, Endpoint,
                         Grammar, Rule, SpanAnnotation, UNCONFIRMED, centralized_review,
                         federated_review, review_sentence, unary_index, publish)


def build_grammar():
    # A and B are nonterminals reached by unary parents; 't' is a terminal.
    return Grammar("S", (
        Rule("lex-A", "A", ("t",), 0.4),
        Rule("u-AA", "A", ("A",), 0.4),
        Rule("u-AB", "A", ("B",), 0.2),
        Rule("lex-B", "B", ("t",), 1.0),
        Rule("u-SA", "S", ("A",), 0.4),
        Rule("u-SB", "S", ("B",), 0.3),
        Rule("bin-S", "S", ("S", "S"), 0.3),
    ))


def close(a, b, tol=1e-12):
    return isclose(a, b, rel_tol=tol, abs_tol=1e-300)


def test_no_annotation_single_token():
    grammar = build_grammar()
    # Single token: A mass = (1/0.5 chain) ... check feasibility and mass.
    masks = {}
    result = review_sentence(grammar, "s1", ("t",), masks)
    assert result.status == CERTIFIED_NONZERO, result.status
    # A = 0.4 + 0.4 A + 0.2 B ; B = 1.0  => 0.6 A = 0.6 => A = 1.0
    # S = 0.4 A + 0.3 B = 0.4 + 0.3 = 0.7
    assert close(result.mass, 0.7), result.mass
    print("single-token mass", result.mass, "expected", result.expected)
    print("PASS test_no_annotation_single_token")


def test_decided_zero():
    grammar = build_grammar()
    # Require label Z (not in grammar) on the whole span -> impossible.
    label_order = {s: i for i, s in enumerate(sorted({r.parent for r in grammar.rules}))}
    shard = AnnotationShard("e1", (SpanAnnotation("s1", (0, 1), frozenset({"Z"})),))
    table, _ = publish((shard,), label_order)
    masks = table.requirements_for("s1", 1)
    result = review_sentence(grammar, "s1", ("t",), masks)
    assert result.status == DECIDED_ZERO, result.status
    assert result.mass == 0.0 and all(v == 0.0 for v in result.expected.values())
    print("PASS test_decided_zero")


def test_federation_equals_centralized():
    grammar = build_grammar()
    label_order = {s: i for i, s in enumerate(sorted({r.parent for r in grammar.rules}))}
    tokens = ("t", "t", "t")
    shards_e1 = (AnnotationShard("e1", (SpanAnnotation("s1", (0, 2), frozenset({"A", "S"})),)),)
    shards_e2 = (AnnotationShard("e2", (SpanAnnotation("s1", (2, 3), frozenset({"B"})),)),)
    sentences = {"s1": (tokens, shards_e1 + shards_e2)}
    central = centralized_review(grammar, sentences)
    endpoints = (
        Endpoint("e1", {"s1": tokens}, shards=shards_e1),
        Endpoint("e2", {"s1": tokens}, shards=shards_e2),
    )
    fed_a = federated_review(grammar, endpoints, reply_order=("s1",))
    # Re-shard: move both annotations to one endpoint.
    endpoints_re = (
        Endpoint("e1", {"s1": tokens}, shards=shards_e1 + shards_e2),
        Endpoint("e2", {"s1": tokens}, shards=()),
    )
    fed_b = federated_review(grammar, endpoints_re)
    assert central.trusted and fed_a.trusted and fed_b.trusted
    assert close(central.sentence_results["s1"].mass, fed_a.sentence_results["s1"].mass)
    assert close(central.sentence_results["s1"].mass, fed_b.sentence_results["s1"].mass)
    for key in central.expected:
        assert close(central.expected[key], fed_a.expected[key], 1e-10), key
        assert close(central.expected[key], fed_b.expected[key], 1e-10), key
    assert fed_a.attribution["s1"] == "e1"
    print("mass", central.sentence_results["s1"].mass)
    print("PASS test_federation_equals_centralized")


def test_repeated_unary_counts_all_occurrences():
    grammar = build_grammar()
    result = review_sentence(grammar, "s1", ("t", "t"), {})
    assert result.status == CERTIFIED_NONZERO
    # Every rule key must be present and counts are finite, nonnegative.
    for rule in grammar.rules:
        value = result.expected[rule.key]
        assert value >= 0.0, rule.key
    # u-AA loops, so its expected usage can exceed one per derivation.
    print("expectations", {k: round(v, 6) for k, v in result.expected.items()})
    print("PASS test_repeated_unary_counts_all_occurrences")


if __name__ == "__main__":
    test_no_annotation_single_token()
    test_decided_zero()
    test_federation_equals_centralized()
    test_repeated_unary_counts_all_occurrences()
    print("ALL SMOKE TESTS PASSED")
