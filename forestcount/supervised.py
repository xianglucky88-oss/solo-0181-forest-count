"""Train from sentence-level structural events alongside plain token observations."""
from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isfinite, log
from .chart import parse
from .conditioned import conditional
from .corpus import Sentence, validate_corpus
from .counts import rule_counts
from .intersection import intersect
from .m_step import reestimate
from .posterior import posterior
from .root import Unparseable
from .stats import Statistics


@dataclass(frozen=True, slots=True)
class StructuralObservation:
    sentence: Sentence
    automaton: object = None

    @property
    def key(self):
        return self.sentence.key


@dataclass(frozen=True, slots=True)
class SupervisedIteration:
    likelihood: float
    objective: float
    maximum_change: float
    accepted_probability: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class SupervisedTraining:
    grammar: object
    steps: tuple[SupervisedIteration, ...]


def structural_expectation(grammar, items, *, edge_limit=120_000, probe_limit=600_000):
    counts = defaultdict(list)
    likelihoods, weights, probabilities, rejected = [], [], [], []
    for item in validate_corpus(items):
        sentence = item.sentence
        forest = parse(grammar, sentence.tokens, sentence.constraints, edge_limit, probe_limit)
        try:
            if item.automaton is None:
                evidence = posterior(forest)
                probability = 1.0
            else:
                product = intersect(forest, item.automaton, edge_limit=edge_limit, probe_limit=probe_limit)
                evidence = conditional(product)
                probability = evidence.acceptance_probability
        except Unparseable:
            rejected.append(sentence.key)
            continue
        probabilities.append((sentence.key, probability))
        likelihoods.append(evidence.log_mass * sentence.weight)
        weights.append(sentence.weight)
        for key, count in rule_counts(evidence).items():
            counts[key].append(count * sentence.weight)
    stats = Statistics(fsum(likelihoods), tuple((r.key, fsum(counts[r.key])) for r in grammar.rules),
                       tuple(rejected), fsum(weights))
    return stats, tuple(probabilities)


def train_structural(grammar, items, *, iterations=8, pseudocount=0.0, tolerance=1e-9):
    if type(iterations) is not int or not 0 <= iterations <= 64:
        raise ValueError('invalid structural EM iteration limit')
    if not isfinite(pseudocount) or pseudocount < 0 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid smoothing or convergence tolerance')
    items = validate_corpus(items)
    reports = []
    movement = 0.0
    for step in range(iterations + 1):
        statistics, probabilities = structural_expectation(grammar, items)
        if statistics.unreachable:
            raise Unparseable(f'impossible structural observations: {statistics.unreachable}')
        prior = 0.0
        if pseudocount:
            prior = (pseudocount * fsum(log(rule.probability) for rule in grammar.rules)
                     if all(rule.probability for rule in grammar.rules) else float('-inf'))
        objective = statistics.weighted_log_mass + prior
        if reports and objective < reports[-1].objective - 1e-10 * max(1.0, abs(reports[-1].objective)):
            raise ArithmeticError('structural EM objective decreased')
        reports.append(SupervisedIteration(statistics.weighted_log_mass, objective, movement, probabilities))
        if step == iterations or (step and movement <= tolerance):
            break
        updated = reestimate(grammar, statistics, pseudocount)
        movement = max(abs(a.probability - b.probability) for a, b in zip(grammar.rules, updated.rules))
        grammar = updated
    return SupervisedTraining(grammar, tuple(reports))
