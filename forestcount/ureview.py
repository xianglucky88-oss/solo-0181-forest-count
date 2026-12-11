"""Sentence-level review driver with a three-state certified verdict.

The caller may attach a processing deadline (from submission to return).  A
review always ends in exactly one of three distinguished states:

* ``DECIDED_ZERO`` -- a boolean feasibility pass proved that no finite
  derivation satisfies the combined annotations, a structural conclusion that
  needs no floating point; the unconditional rule usage readings are zero;
* ``CERTIFIED_NONZERO`` -- the root mass is positive and every closure solve's
  residual was certified (or repaired by iterative refinement), so the mass
  and conditional expectations are trusted readings;
* ``UNCONFIRMED`` -- the deadline was reached, or a near-closed loop could not
  be certified inside the budget; provisional numbers are attached for
  diagnostics but are not presented as trusted.
"""
from dataclasses import dataclass
from math import log
from time import monotonic

from .linearsolve import Clock, Deadline
from .uinside import build_base_forest, feasibility, solve_probability
from .uoutside import unary_expectation

DECIDED_ZERO = "decided-zero"
CERTIFIED_NONZERO = "certified-nonzero"
UNCONFIRMED = "unconfirmed"


@dataclass(frozen=True, slots=True)
class ReviewResult:
    sentence: str
    status: str
    mass: float
    log_mass: float
    expected: object
    certified: bool
    residual: float
    reason: str | None
    elapsed: float
    timed_out: bool

    @property
    def trusted(self):
        return self.status == CERTIFIED_NONZERO


def _zero_readings(grammar):
    return {rule.key: 0.0 for rule in grammar.rules}


def review_sentence(grammar, sentence, tokens, requirements, *, timeout=None,
                    clock=None, time_fn=monotonic):
    """Run the full inside/adjoint review for one sentence.

    ``requirements`` is the merged requirement-slot mapping for this sentence
    (see :meth:`~forestcount.annotations.FactorTable.requirements_for`).
    ``timeout`` is the allowed wall-clock budget from submission to return.
    """
    started = time_fn()
    deadline = None if timeout is None else started + timeout
    clock = clock if clock is not None else Clock(deadline=deadline, time_fn=time_fn)
    try:
        forest = build_base_forest(grammar, tokens, requirements)
        # Structural feasibility is a pure boolean decision with no floating-point
        # budget, so a decided zero is returned unconditionally even if the
        # deadline has already passed.
        feasible = feasibility(forest)
        if not feasible.feasible:
            return ReviewResult(sentence, DECIDED_ZERO, 0.0, float("-inf"),
                                _zero_readings(grammar), True, 0.0, feasible.reason,
                                time_fn() - started, False)
        clock.check()
        closed, certified, residual = solve_probability(forest, clock)
        root_mass, expected = unary_expectation(forest, closed, clock)
    except Deadline:
        provisional = _provisional(forest if "forest" in locals() else None,
                                   closed if "closed" in locals() else None)
        return ReviewResult(sentence, UNCONFIRMED, provisional[0],
                            log(provisional[0]) if provisional[0] > 0 else float("-inf"),
                            _zero_readings(grammar) if provisional[1] is None else provisional[1],
                            False, residual if "residual" in locals() else 0.0,
                            "processing time limit reached", time_fn() - started, True)
    if not certified or root_mass <= 0.0:
        return ReviewResult(sentence, UNCONFIRMED, root_mass,
                            log(root_mass) if root_mass > 0 else float("-inf"),
                            expected if root_mass > 0 else _zero_readings(grammar),
                            False, residual,
                            "near-closed unary loop could not be certified",
                            time_fn() - started, False)
    return ReviewResult(sentence, CERTIFIED_NONZERO, root_mass, log(root_mass),
                        expected, True, residual, None, time_fn() - started, False)


def _provisional(forest, closed):
    if not closed:
        return 0.0, None
    root_label = forest.grammar.start
    mass = closed.get((0, len(forest.tokens), root_label), 0.0)
    return mass, None
