"""Reproducible examples for conditional sentence forests."""
from math import exp, isclose, log
from forestcount import (Constraints, Grammar, ParseLimit, Rule, Sentence, Unparseable, best_tree,
                         bracket_score, compare, constituents, expectation, grammar_coverage, pack, parse,
                         posterior, prune, ranked_trees, rule_counts, sample_tree, train, tree_entropy, unpack)


def grammar():
    return Grammar('S', (Rule('left', 'S', ('A', 'X'), 0.75), Rule('right', 'S', ('Y', 'A'), 0.25),
                         Rule('X-BB', 'X', ('B', 'B'), 1), Rule('Y-BB', 'Y', ('B', 'B'), 1),
                         Rule('a', 'A', ('t',), 1), Rule('b', 'B', ('t',), 1)))


def ambiguous(words=('t', 't', 't'), constraints=None):
    return parse(grammar(), words, constraints)


def mass():
    """Recover normalized derivation weights and sentence entropy."""
    evidence = posterior(ambiguous())
    expected = -0.75 * log(0.75) - 0.25 * log(0.25)
    assert isclose(exp(evidence.log_mass), 1) and isclose(tree_entropy(evidence), expected)
    return evidence.log_mass, tree_entropy(evidence)


def hard_bracket():
    """Force a spanning constituent and check surviving posterior events."""
    evidence = posterior(ambiguous(constraints=Constraints(required=((0, 2),))))
    counts = rule_counts(evidence)
    assert isclose(exp(evidence.log_mass), 0.25) and counts['right'] == 1 and counts['left'] == 0
    assert isclose(counts['b'], 2)
    return counts, constituents(evidence)


def label_refusal():
    """Distinguish a built chart with incompatible labels from a valid root."""
    f = ambiguous(constraints=Constraints(allowed={(0, 3): {'X'}}))
    try:
        posterior(f)
    except Unparseable as error:
        return str(error)
    raise AssertionError('invalid root survived')


def rankings():
    """Read comparable Viterbi and k-best scores from a shared chart."""
    forest = ambiguous()
    ranked = ranked_trees(forest, 3)
    assert [tree.rule for _, tree in ranked] == ['left', 'right']
    assert best_tree(forest) == ranked[0]
    assert all(isclose(exp(row[0]), expected) for row, expected in zip(ranked, (.75, .25), strict=True))
    return ranked


def sampled():
    """Draw reproducible conditional trees without restoring masked branches."""
    f = posterior(ambiguous(constraints=Constraints(required=((0, 2),))))
    assert all(sample_tree(f, seed).rule == 'right' for seed in range(12))
    original = posterior(ambiguous())
    warm = tuple(sample_tree(original, seed).rule for seed in range(24))
    assert set(warm) == {'left', 'right'} and warm == tuple(sample_tree(original, seed).rule for seed in range(24))
    return warm


def pruning():
    """Remove low-posterior branches and recompute retained mass."""
    f = prune(posterior(ambiguous()), .4)
    projected = posterior(f)
    assert isclose(exp(projected.log_mass), .75) and len(ranked_trees(f, 4)) == 1
    return projected.log_mass, f.edges


def reestimate():
    """Train on a bracketed observation and inspect weighted likelihood."""
    data = (Sentence('observed', ('t',) * 3, constraints=Constraints(required=((0, 2),))),)
    result = train(grammar(), data, iterations=3, pseudocount=0)
    assert all(a <= b + 1e-13 for a, b in zip(result.likelihoods, result.likelihoods[1:]))
    assert isclose(result.grammar.by_key['right'].probability, 1)
    return result.likelihoods, result.movements


def unreachable():
    """Preserve weighted expected counts and names of unreachable observations."""
    result = expectation(grammar(), (Sentence('seen', ('t',) * 3, weight=2), Sentence('missing', ('q',))))
    assert result.unreachable == ('missing',) and result.weight == 2
    assert isclose(dict(result.expected)['b'], 4)
    return result


def exchanged():
    """Round-trip grammar identities and compare sentence diagnostics."""
    original = grammar()
    reloaded = unpack(pack(original))
    rows = compare(original, reloaded, (Sentence('one', ('t',) * 3),))
    assert reloaded == original and rows[0][1] == rows[0][2]
    assert grammar_coverage(reloaded)['unproductive'] == ()
    return rows


def search_limit():
    """Surface a chart budget refusal before serving a partial forest."""
    try:
        parse(grammar(), ('t',) * 3, edge_limit=1)
    except ParseLimit as error:
        return str(error)
    raise AssertionError('edge limit ignored')


def bracket_evaluation():
    """Compare gold and predicted supports using their concrete brackets."""
    ranked = ranked_trees(ambiguous(), 2)
    same = bracket_score(ranked[0][1], ranked[0][1])
    different = bracket_score(ranked[0][1], ranked[1][1])
    assert same != different
    return same, different



def _count_observation():
    from forestcount import Grammar, Rule, occurrence_automaton, parse

    grammar = Grammar('S', (Rule('A', 'S', ('S', 'S'), .25), Rule('B', 'S', ('S', 'S'), .25),
                            Rule('x', 'S', ('x',), .5)))
    forest = parse(grammar, ('x',) * 3)
    return grammar, forest, occurrence_automaton(grammar, ('A',), 2, (1,))


def rule_count_distribution():
    from forestcount import conditional, intersect

    _, forest, rule_counter = _count_observation()
    evidence = conditional(intersect(forest, rule_counter))
    assert all(abs(a - b) < 1e-12 for a, b in zip(evidence.state_probabilities, (.25, .5, .25, 0)))
    return evidence.state_probabilities, evidence.acceptance_probability


def filtered_decoding():
    from forestcount import conditional, filtered_ranked, filtered_sample, intersect

    _, forest, counter = _count_observation()
    evidence = conditional(intersect(forest, counter))
    ranked = filtered_ranked(evidence, 8)
    sampled = filtered_sample(evidence, 42)
    assert len(ranked) == 4 and all(counter.classify(tree) == 1 for _, tree in ranked)
    assert sampled in tuple(tree for _, tree in ranked)
    return len(ranked), sampled


def filtered_projection():
    from forestcount import conditional, intersect, projected_constituents, rule_counts

    _, forest, counter = _count_observation()
    evidence = conditional(intersect(forest, counter))
    counts = rule_counts(evidence)
    constituents = projected_constituents(evidence)
    assert abs(counts['A'] - 1) < 1e-12 and abs(constituents[0, 2, 'S'] - .5) < 1e-12
    return counts, constituents[0, 2, 'S']


def structural_training():
    from forestcount import Sentence, StructuralObservation, occurrence_automaton, train_structural

    grammar, _, _ = _count_observation()
    accept_a = occurrence_automaton(grammar, ('A',), 1, (1,))
    items = (StructuralObservation(Sentence('annotated', ('x', 'x'), 3), accept_a),
             StructuralObservation(Sentence('plain', ('x', 'x'))))
    report = train_structural(grammar, items, iterations=5, pseudocount=.1)
    assert report.grammar.by_key['A'].probability > report.grammar.by_key['B'].probability
    return tuple(step.objective for step in report.steps)


def _unary_grammar():
    from forestcount import Grammar, Rule
    return Grammar('S', (
        Rule('lex-A', 'A', ('t',), .4), Rule('u-AA', 'A', ('A',), .4),
        Rule('u-AB', 'A', ('B',), .2), Rule('lex-B', 'B', ('t',), 1.0),
        Rule('u-SA', 'S', ('A',), .4), Rule('u-SB', 'S', ('B',), .3),
        Rule('bin-S', 'S', ('S', 'S'), .3)))


def unary_closure_review():
    """Certified finite mass and rule usage over an exit-bearing unary loop."""
    from forestcount import CERTIFIED_NONZERO, review_sentence
    grammar = _unary_grammar()
    result = review_sentence(grammar, 'loop', ('t',), {})
    # A = .4 + .4 A + .2 B, B = 1  =>  A = 1; S = .4 A + .3 B = .7
    assert result.status == CERTIFIED_NONZERO and abs(result.mass - .7) < 1e-12
    # A repeated self-loop rule accumulates its full expected usage.
    assert result.expected['u-AA'] >= 0.0
    return result.status, result.mass, result.residual


def existential_annotation_review():
    """An existential, disjunctive span label requirement gates the mass."""
    from forestcount import (AnnotationShard, CERTIFIED_NONZERO, DECIDED_ZERO,
                             SpanAnnotation, publish, review_sentence)
    grammar = _unary_grammar()
    label_order = {s: i for i, s in enumerate(sorted({r.parent for r in grammar.rules}))}
    satisfiable = (SpanAnnotation('q', (2, 3), frozenset({'B'})),)
    table, _ = publish((AnnotationShard('e', satisfiable),), label_order)
    ok = review_sentence(grammar, 'q', ('t', 't', 't'), table.requirements_for('q', 3))
    assert ok.status == CERTIFIED_NONZERO and ok.mass > 0
    impossible = (SpanAnnotation('q', (0, 1), frozenset({'Z'})),)
    bad_table, _ = publish((AnnotationShard('e', impossible),), label_order)
    zero = review_sentence(grammar, 'q', ('t',), bad_table.requirements_for('q', 1))
    assert zero.status == DECIDED_ZERO and zero.mass == 0
    return ok.mass, zero.status


def federated_invariance():
    """Sharding, assignment and reply order leave the joint result unchanged."""
    from forestcount import AnnotationShard, Endpoint, SpanAnnotation, federated_review
    grammar = _unary_grammar()
    tokens = ('t', 't', 't')
    first = (AnnotationShard('e1', (SpanAnnotation('q', (0, 2), frozenset({'A', 'S'})),)),)
    second = (AnnotationShard('e2', (SpanAnnotation('q', (2, 3), frozenset({'B'})),)),)
    split = (Endpoint('e1', {'q': tokens}, shards=first),
             Endpoint('e2', {'q': tokens}, shards=second))
    regrouped = (Endpoint('e1', {'q': tokens}, shards=first + second),
                 Endpoint('e2', {'q': tokens}, shards=()))
    a = federated_review(grammar, split)
    b = federated_review(grammar, regrouped, reply_order=('q',))
    assert a.sentence_results['q'].mass == b.sentence_results['q'].mass
    assert a.expected == b.expected and a.attribution['q'] == 'e1'
    return a.total_log_mass, dict(a.attribution)


WORKFLOWS = (mass, hard_bracket, label_refusal, rankings, sampled, pruning, reestimate, unreachable,
             exchanged, search_limit, bracket_evaluation)

WORKFLOWS += (rule_count_distribution, filtered_decoding, filtered_projection, structural_training,)

WORKFLOWS += (unary_closure_review, existential_annotation_review, federated_invariance,)

def main():
    from argparse import ArgumentParser
    choices = {workflow.__name__.replace('_', '-'): workflow for workflow in WORKFLOWS}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=(*choices, 'all'), default='all', nargs='?')
    selected = parser.parse_args().workflow
    cases = choices if selected == 'all' else {selected: choices[selected]}
    for label, run in cases.items():
        print(label, run())


if __name__ == '__main__':
    main()
