"""Trace complete EM steps without accepting impossible observations."""
from dataclasses import dataclass
from .corpus import validate_corpus
from .expectation import expectation
from .m_step import reestimate

@dataclass(frozen=True, slots=True)
class Training:
    grammar: object
    likelihoods: tuple[float, ...]
    movements: tuple[float, ...]

def train(grammar, corpus, iterations=3, pseudocount=0.0):
    if type(iterations) is not int or not 0 <= iterations <= 64:
        raise ValueError('invalid EM iteration limit')
    corpus = validate_corpus(corpus)
    stats = expectation(grammar, corpus)
    likelihoods, movements = [stats.weighted_log_mass], []
    if stats.unreachable:
        raise ValueError(f'unparseable training sentences: {stats.unreachable}')
    for _ in range(iterations):
        updated = reestimate(grammar, stats, pseudocount)
        stats = expectation(updated, corpus)
        if stats.unreachable:
            raise ArithmeticError('reestimated grammar lost observed support')
        movements.append(max(abs(a.probability - b.probability) for a, b in zip(grammar.rules, updated.rules)))
        likelihoods.append(stats.weighted_log_mass)
        grammar = updated
    return Training(grammar, tuple(likelihoods), tuple(movements))
