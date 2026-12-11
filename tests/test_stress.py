"""Randomized stress test: solver vs oracle and federation vs centralized."""
import random
import sys

sys.path.insert(0, "/workspace")

from forestcount import (AnnotationShard, Endpoint, Grammar, Rule, SpanAnnotation,
                         centralized_review, federated_review, review_sentence)
from tests.oracle import Oracle


def random_grammar(rng):
    """Build a small normalized grammar with lexical, binary and unary rules."""
    from math import fsum
    symbols = ["S", "A", "B", "C"]

    def pin(weights):
        """Force a weight tuple to sum exactly to one within float64."""
        weights = list(weights)
        weights[-1] = 1.0 - fsum(weights[:-1])
        return weights

    def positive(weights):
        return all(value > 0.0 for value in weights) and fsum(weights) > 0.0

    # Collect raw positive weights per parent first, then normalize each parent
    # exactly once so stacked unary/binary extensions cannot overshoot one.
    raw = {symbol: {"lex": 1.0, "unary": [], "binary": []} for symbol in symbols}
    unary_targets = {"S": ["A", "B"], "A": ["A", "C"], "B": ["C"], "C": ["S"]}
    for parent in symbols:
        children = unary_targets[parent]
        if children and rng.random() < 0.7:
            # Fixed small share guarantees the lexical branch stays dominant.
            share = 0.3
            raw[parent]["lex"] = 1.0 - share
            raw[parent]["unary"] = [(child, share / len(children)) for child in children]
    if rng.random() < 0.8:
        share = 0.2
        pairs = [("S", "S"), ("S", "A"), ("B", "S")]
        raw["S"]["binary"] = [(pair, share / len(pairs)) for pair in pairs]
        raw["S"]["lex"] *= (1.0 - share)

    rules = []
    for parent in symbols:
        entries = ([("lex", None, raw[parent]["lex"])]
                   + [(f"u-{child}", (child,), weight)
                      for child, weight in raw[parent]["unary"]]
                   + [(f"bin-{left}{right}", (left, right), weight)
                      for (left, right), weight in raw[parent]["binary"]])
        weights = pin([weight for _name, _children, weight in entries])
        assert positive(weights), (parent, weights)
        for (name, children, _weight), weight in zip(entries, weights):
            if children is None:
                rules.append(Rule(f"lex-{parent}", parent, ("t",), weight))
            elif len(children) == 1:
                rules.append(Rule(f"{name}-{rng.randrange(10**6)}", parent, children, weight))
            else:
                rules.append(Rule(f"{name}-{rng.randrange(10**6)}", parent, children, weight))
    return Grammar("S", tuple(rules))


def main(seed=0, trials=25):
    rng = random.Random(seed)
    failures = 0
    for trial in range(trials):
        grammar = random_grammar(rng)
        length = rng.randint(1, 3)
        tokens = ("t",) * length
        labels = [r.parent for r in grammar.rules]
        annotations = []
        for _ in range(rng.randint(0, 2)):
            i = rng.randrange(length)
            j = rng.randrange(i + 1, length + 1)
            chosen = rng.sample(labels, rng.randint(1, min(2, len(labels))))
            annotations.append(SpanAnnotation("s", (i, j), frozenset(chosen)))
        label_order = {s: i for i, s in enumerate(sorted(set(labels)))}
        table, _ = __import__("forestcount", fromlist=["publish"]).publish(
            (AnnotationShard("e", tuple(annotations)),), label_order)
        requirements = table.requirements_for("s", length)
        result = review_sentence(grammar, "s", tokens, requirements)
        # The brute-force oracle truncates unary chains and enumerates concrete
        # trees, so it is only run on short sentences and once it has converged
        # across two depths. Longer sentences still get federation checks below.
        converged = False
        o_mass, o_counts = 0.0, {}
        # Count concrete trees first and skip the oracle whenever a grammar
        # explodes combinatorially; federation invariance still gets checked.
        if length <= 2:
            probe = Oracle(grammar, tokens, requirements, unary_cap=9)
            if len(probe.trees(grammar.start, 0, length, 9)) <= 20_000:
                shallow = Oracle(grammar, tokens, requirements, unary_cap=5)
                deep = probe
                s_mass, _, _, _ = shallow.enumerate_root()
                o_mass, o_counts, _n_trees, _n_valid = deep.enumerate_root()
                converged = (o_mass == 0.0 and s_mass == 0.0) or (
                    o_mass > 0.0 and abs(o_mass - s_mass) / o_mass <= 1e-7)
        if converged:
            if o_mass == 0.0:
                if result.mass != 0.0:
                    failures += 1
                    print(f"trial {trial}: oracle zero but solver {result.mass}")
            elif result.mass <= 0.0:
                failures += 1
                print(f"trial {trial}: solver {result.status} but oracle mass {o_mass}")
            else:
                rel = abs(result.mass - o_mass) / o_mass
                if rel > 1e-6:
                    failures += 1
                    print(f"trial {trial}: mass rel {rel} solver {result.mass} oracle {o_mass}")
                for key, expected in o_counts.items():
                    got = result.expected[key]
                    if abs(got - expected) / max(1.0, abs(expected)) > 1e-6:
                        failures += 1
                        print(f"trial {trial}: count {key} solver {got} oracle {expected}")
        # Federation must equal the centralized joint result.
        shards = tuple(
            AnnotationShard(f"e{k % 3}", (annotation,))
            for k, annotation in enumerate(annotations)
        )
        central = centralized_review(grammar, {"s": (tokens, shards)})
        endpoints = tuple(
            Endpoint(f"e{k}", {"s": tokens},
                     shards=tuple(s for s in shards if s.endpoint == f"e{k}"))
            for k in range(3)
        )
        fed = federated_review(grammar, endpoints, reply_order=("s",))
        if fed.sentence_results["s"].mass != central.sentence_results["s"].mass:
            failures += 1
            print(f"trial {trial}: federation mass mismatch")
        for key in central.expected:
            if fed.expected[key] != central.expected[key]:
                failures += 1
                print(f"trial {trial}: federation count mismatch on {key}")
    print(f"stress trials={trials} failures={failures}")
    assert failures == 0
    print("STRESS TEST PASSED")


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
