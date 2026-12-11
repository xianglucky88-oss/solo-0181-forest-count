"""Federation invariance, near-closed loops, subnormal reads and deadlines."""
import sys
from math import isclose, nextafter, ulp

sys.path.insert(0, "/workspace")

from forestcount import (AnnotationShard, CERTIFIED_NONZERO, DECIDED_ZERO, Endpoint,
                         Grammar, Rule, SpanAnnotation, UNCONFIRMED, centralized_review,
                         federated_review, review_sentence, unary_components,
                         unary_index, Clock)
from forestcount.uinside import build_base_forest, solve_probability


def grammar_loop():
    return Grammar("S", (
        Rule("lex-A", "A", ("t",), 0.4),
        Rule("u-AA", "A", ("A",), 0.4),
        Rule("u-AB", "A", ("B",), 0.2),
        Rule("lex-B", "B", ("t",), 1.0),
        Rule("u-SA", "S", ("A",), 0.4),
        Rule("u-SB", "S", ("B",), 0.3),
        Rule("bin-S", "S", ("S", "S"), 0.3),
    ))


def test_federation_invariance():
    grammar = grammar_loop()
    tokens = ("t", "t", "t")
    shard1 = (AnnotationShard("e1", (SpanAnnotation("s1", (0, 2), frozenset(("A", "S"))),)),)
    shard2 = (AnnotationShard("e2", (SpanAnnotation("s1", (2, 3), frozenset(("B",))),
                                     SpanAnnotation("s1", (0, 1), frozenset(("B",))))),)
    central = centralized_review(grammar, {"s1": (tokens, shard1 + shard2)})
    # Three federation layouts: split, regrouped, and a different reply order.
    layouts = [
        (Endpoint("e1", {"s1": tokens}, shards=shard1),
         Endpoint("e2", {"s1": tokens}, shards=shard2)),
        (Endpoint("e1", {"s1": tokens}, shards=shard1 + shard2),
         Endpoint("e2", {"s1": tokens}, shards=())),
        (Endpoint("alpha", {"s1": tokens}, shards=()),
         Endpoint("beta", {"s1": tokens}, shards=shard2 + shard1)),
    ]
    reference = central.sentence_results["s1"]
    for layout in layouts:
        for reply in (("s1",),):
            report = federated_review(grammar, layout, reply_order=reply)
            got = report.sentence_results["s1"]
            assert got.status == reference.status
            assert got.mass == reference.mass
            for key in central.expected:
                assert report.expected[key] == central.expected[key], key
            assert report.total_log_mass == central.total_log_mass
    # Attribution is preserved even when numbers coincide.
    report = federated_review(grammar, layouts[0], assignment={"s1": "e2"})
    assert report.attribution["s1"] == "e2"
    print("PASS test_federation_invariance")


def test_near_closed_loop_certified():
    # Self-loop weight approaches 1 but keeps a small positive exit mass.
    grammar = Grammar("S", (
        Rule("lex-A", "A", ("t",), 1e-9),
        Rule("u-AA", "A", ("A",), 1.0 - 1e-9),
        Rule("u-SA", "S", ("A",), 1.0),
    ))
    result = review_sentence(grammar, "s", ("t",), {})
    # A = 1e-9 + (1-1e-9) A  =>  A = 1 exactly; S = A = 1.
    assert result.status == CERTIFIED_NONZERO, result.status
    assert isclose(result.mass, 1.0, rel_tol=1e-12), result.mass
    assert result.residual <= 1e-12
    print("PASS test_near_closed_loop_certified")


def test_closed_component_zero():
    # C -> C loops with no positive-weight exit to a productive symbol.
    grammar = Grammar("S", (
        Rule("lex-S", "S", ("t",), 0.5),
        Rule("u-SC", "S", ("C",), 0.5),
        Rule("u-CC", "C", ("C",), 1.0),
    ))
    uindex = unary_index(grammar)
    productive = frozenset({"S"})
    components, closed, membership = unary_components(uindex, productive)
    assert membership["C"] in closed
    result = review_sentence(grammar, "s", ("t",), {})
    # The trapped C branch contributes no terminating mass; only lex-S survives.
    assert result.status == CERTIFIED_NONZERO
    assert isclose(result.mass, 0.5), result.mass
    assert result.expected["u-CC"] == 0.0
    print("PASS test_closed_component_zero")


def test_fully_trapped_is_decided_zero():
    # Every root path enters a closed component with no exit.
    grammar = Grammar("S", (
        Rule("u-SC", "S", ("C",), 1.0),
        Rule("u-CC", "C", ("C",), 0.7),
        Rule("u-CS", "C", ("S",), 0.3),
        Rule("lex-X", "X", ("t",), 1.0),
    ))
    result = review_sentence(grammar, "s", ("t",), {})
    assert result.status == DECIDED_ZERO, result.status
    assert result.mass == 0.0
    assert all(value == 0.0 for value in result.expected.values())
    print("PASS test_fully_trapped_is_decided_zero")


def test_subnormal_single_ulp():
    # A normalized grammar whose length-three binary derivations multiply two
    # normal probabilities w into a strictly subnormal root mass.  Two binary
    # trees survive, each contributing w*w, so the root mass is exactly 2*w*w.
    # This exercises a genuine end-to-end subnormal reading under one ULP.
    w = 2e-160
    grammar = Grammar("S", (
        Rule("lex-B", "B", ("t",), 1.0),
        Rule("bin-BS", "S", ("B", "S"), w),
        Rule("bin-BB", "S", ("B", "B"), w),
        Rule("u-SB", "S", ("B",), 1.0 - 2.0 * w),
    ))
    result = review_sentence(grammar, "s", ("t", "t", "t"), {})
    expected = 2.0 * w * w
    assert result.status == CERTIFIED_NONZERO
    assert 0.0 < expected < 2.2250738585072014e-308
    assert abs(result.mass - expected) <= ulp(expected), (result.mass, expected)
    # Near-closed loop with a subnormal exit still distinguishable in float64.
    tiny = 5e-320
    loop_grammar = Grammar("S", (
        Rule("lex-S", "S", ("t",), 1.0 - tiny),
        Rule("u-SS", "S", ("S",), tiny),
    ))
    loop_result = review_sentence(loop_grammar, "s", ("t",), {})
    assert loop_result.status == CERTIFIED_NONZERO
    # S = (1-tiny) + tiny * S  =>  S = 1 exactly.
    assert isclose(loop_result.mass, 1.0, rel_tol=1e-12), loop_result.mass
    print("PASS test_subnormal_single_ulp")


class VirtualClock:
    def __init__(self, expire_after):
        self.ticks = 0
        self.expire_after = expire_after

    def __call__(self):
        return float(self.ticks)

    def bump(self):
        self.ticks += 1


def test_deadline_three_states():
    grammar = grammar_loop()
    # Zero status is independent of any clock.
    bad = AnnotationShard("e", (SpanAnnotation("s", (0, 1), frozenset(("Z",))),))
    from forestcount.annotations import publish
    label_order = {s: i for i, s in enumerate(sorted({r.parent for r in grammar.rules}))}
    table, _ = publish((bad,), label_order)
    zero_result = review_sentence(grammar, "s", ("t",),
                                  table.requirements_for("s", 1), timeout=1e-12)
    assert zero_result.status == DECIDED_ZERO
    # A generous deadline still certifies a normal nonzero reading.
    good = review_sentence(grammar, "s", ("t", "t", "t"), {}, timeout=60.0)
    assert good.status == CERTIFIED_NONZERO and good.timed_out is False
    # An already-expired deadline on a heavy sentence yields unconfirmed.  The
    # injected clock reports a time at or beyond its deadline on every check.
    clock = Clock(deadline=0.0, time_fn=lambda: 1.0, check_every=1)
    heavy = review_sentence(grammar, "s", ("t",) * 40, {}, timeout=None, clock=clock)
    assert heavy.status == UNCONFIRMED and heavy.timed_out is True
    assert heavy.trusted is False
    print("PASS test_deadline_three_states")


def main():
    test_federation_invariance()
    test_near_closed_loop_certified()
    test_closed_component_zero()
    test_fully_trapped_is_decided_zero()
    test_subnormal_single_ulp()
    test_deadline_three_states()
    print("ALL PROPERTY TESTS PASSED")


if __name__ == "__main__":
    main()
