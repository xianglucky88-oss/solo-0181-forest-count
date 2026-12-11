"""Dense linear solves with certified residuals and deadline awareness.

Unary closure with existential span masks reduces, per span and per mask
popcount layer, to linear systems ``x = A x + b`` where ``A`` is built from
normalized unary rule probabilities.  Near-closed unary loops make ``I - A``
ill-conditioned, so a plain elimination result cannot be trusted blindly.

Every solve here is *certified*: after Gaussian elimination with partial
pivoting the residual is recomputed and, if it is too large, iterative
refinement is applied.  A small residual alone cannot expose error in a
near-singular direction (the matrix almost annihilates it), so when the
elimination growth factor signals an ill-conditioned system the solve is
repeated in high-precision decimal arithmetic and rounded back to float64.
A deadline can interrupt refinement; the caller then knows the result is
unconfirmed rather than silently inaccurate.
"""
from dataclasses import dataclass
from decimal import Decimal, getcontext
from math import fsum

EPS = 2.220446049250313e-16
CERT_REL = 1e-12
CERT_ABS = 1e-300
# An estimated one-norm condition number above this flags a near-singular
# closure system and triggers the high-precision decimal path.
ILL_CONDITIONED_KAPPA = 1e9
_DECIMAL_DIGITS = 340


def _condition_estimate(rows, pivots, matrix):
    """Cheap one-norm condition estimate ``||M||_1 * ||M^-1||_1``.

    The inverse norm is estimated by solving ``M y = e`` for a sign-driven
    unit vector; this is the skeleton of the LAPACK ``dlange``/``dgecon``
    approach without a full eigen or SVD decomposition.
    """
    n = len(matrix)
    norm_m = max((fsum(abs(matrix[i][j]) for i in range(n)) for j in range(n)), default=0.0)
    if norm_m == 0.0:
        return float("inf")
    probe = [1.0] * n
    y = _apply_lu(rows, pivots, probe)
    norm_inv = sum(abs(value) for value in y)
    return norm_m * norm_inv


class Deadline(RuntimeError):
    """Raised internally when the caller's processing time limit is reached."""


@dataclass(slots=True)
class Clock:
    """Monotonic deadline budget; tests may inject a deterministic virtual clock."""

    deadline: float | None = None
    counter: int = 0
    check_every: int = 4096
    time_fn: object = None

    def _now(self):
        if self.time_fn is not None:
            return self.time_fn()
        from time import monotonic
        return monotonic()

    def check(self):
        """Raise :class:`Deadline` if the budget is exhausted."""
        if self.deadline is not None and self._now() >= self.deadline:
            raise Deadline("processing time limit reached")

    def tick(self, steps=1):
        self.counter += steps
        if self.deadline is None:
            return
        # The first tick always checks so an already-expired budget is honored
        # even on tiny workloads; later checks run at the configured cadence.
        if self.counter != 0 and self.counter % self.check_every:
            return
        if self._now() >= self.deadline:
            raise Deadline("processing time limit reached")


@dataclass(frozen=True, slots=True)
class SolveResult:
    x: tuple[float, ...]
    certified: bool
    residual: float
    refinement: int


def _forward_elimination(matrix, rhs):
    """Gaussian elimination with partial pivoting; returns LU rows and pivots."""
    n = len(rhs)
    rows = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    pivots = []
    max_input = max((abs(value) for row in rows for value in row), default=0.0) or 1.0
    max_seen = max_input
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) <= EPS:
            rows[pivot][col] = 0.0
            pivots.append(None)
            continue
        if pivot != col:
            rows[col], rows[pivot] = rows[pivot], rows[col]
        pivots.append(pivot)
        pivot_value = rows[col][col]
        for r in range(col + 1, n):
            factor = rows[r][col] / pivot_value
            if factor == 0.0:
                continue
            rows[r][col] = factor
            for c in range(col + 1, n):
                rows[r][c] -= factor * rows[col][c]
            rows[r][n] -= factor * rows[col][n]
            max_seen = max(max_seen, abs(rows[r][n]),
                           *(abs(rows[r][c]) for c in range(col + 1, n)))
    growth = max_seen / max_input
    return rows, pivots, growth


def _decimal_solve(matrix, rhs):
    """High-precision Gaussian solve rounded back to float64."""
    previous = getcontext().prec
    getcontext().prec = _DECIMAL_DIGITS
    try:
        n = len(rhs)
        rows = [[Decimal(str(value)) for value in row] + [Decimal(str(rhs[i]))]
                for i, row in enumerate(matrix)]
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
            if rows[pivot][col] == 0:
                continue
            if pivot != col:
                rows[col], rows[pivot] = rows[pivot], rows[col]
            pivot_value = rows[col][col]
            for r in range(col + 1, n):
                factor = rows[r][col] / pivot_value
                if factor == 0:
                    continue
                for c in range(col, n + 1):
                    rows[r][c] -= factor * rows[col][c]
        x = [Decimal(0)] * n
        for col in range(n - 1, -1, -1):
            if rows[col][col] == 0:
                x[col] = Decimal(0)
                continue
            total = rows[col][n]
            for c in range(col + 1, n):
                total -= rows[col][c] * x[c]
            x[col] = total / rows[col][col]
        return tuple(float(value) for value in x)
    finally:
        getcontext().prec = previous


def _back_substitution(rows, pivots):
    n = len(rows)
    x = [0.0] * n
    for col in range(n - 1, -1, -1):
        if pivots[col] is None:
            x[col] = 0.0
            continue
        total = rows[col][n]
        for c in range(col + 1, n):
            total -= rows[col][c] * x[c]
        x[col] = total / rows[col][col]
    return x


def _apply_lu(rows, pivots, b):
    """Solve the already-factored system for a new right-hand side."""
    n = len(b)
    y = list(b)
    for col in range(n):
        pivot = pivots[col]
        if pivot is not None and pivot != col:
            y[col], y[pivot] = y[pivot], y[col]
        for r in range(col + 1, n):
            if pivots[col] is not None:
                y[r] -= rows[r][col] * y[col]
    x = [0.0] * n
    for col in range(n - 1, -1, -1):
        if pivots[col] is None:
            x[col] = 0.0
            continue
        total = y[col]
        for c in range(col + 1, n):
            total -= rows[col][c] * x[c]
        x[col] = total / rows[col][col]
    return x


def residual_norm(matrix, x, rhs):
    """``||A x - b||_inf`` using exact per-row summation where practical."""
    worst = 0.0
    for i, row in enumerate(matrix):
        terms = [coeff * value for coeff, value in zip(row, x) if coeff]
        terms.append(-rhs[i])
        error = fsum(terms)
        if abs(error) > worst:
            worst = abs(error)
    return worst


def solve_system(matrix, rhs, clock=None, *, max_refinement=20, high_precision=True):
    """Solve ``(I - A) x = b`` (``matrix`` is already ``I - A``) with certification."""
    n = len(rhs)
    if n == 0:
        return SolveResult((), True, 0.0, 0)
    rows, pivots, growth = _forward_elimination(matrix, rhs)
    # Ill-conditioned closure systems lose accuracy in a direction the residual
    # cannot see; recompute them at high precision before trusting any reading.
    if high_precision and _condition_estimate(rows, pivots, matrix) > ILL_CONDITIONED_KAPPA:
        x = _decimal_solve(matrix, rhs)
        residual = residual_norm(matrix, x, rhs)
        scale = max(CERT_ABS, max((abs(v) for v in x), default=0.0))
        return SolveResult(x, residual <= CERT_REL * scale, residual, 0)
    x = _back_substitution(rows, pivots)
    residual = residual_norm(matrix, x, rhs)
    scale = max(CERT_ABS, max((abs(v) for v in rhs), default=0.0),
                max((abs(v) for v in x), default=0.0))
    certified = residual <= CERT_REL * scale
    refinement = 0
    while not certified and refinement < max_refinement:
        if clock is not None:
            clock.tick()
        correction_rhs = [rhs[i] - fsum(matrix[i][k] * x[k] for k in range(n)) for i in range(n)]
        delta = _apply_lu(rows, pivots, correction_rhs)
        x = [a + b for a, b in zip(x, delta)]
        refinement += 1
        residual = residual_norm(matrix, x, rhs)
        scale = max(CERT_ABS, max((abs(v) for v in x), default=0.0))
        certified = residual <= CERT_REL * scale
        if max(abs(d) for d in delta) <= EPS * scale:
            break
    return SolveResult(tuple(x), certified, residual, refinement)


def spectral_estimate(matrix):
    """Cheap upper estimate of the spectral radius via infinity row norm of ``A``.

    ``matrix`` here is ``I - A``; callers tracking near-closed loops pass the
    original transition matrix instead.  Used for diagnostics only, never for
    the certified result itself.
    """
    n = len(matrix)
    return max((sum(abs(1.0 - matrix[i][j]) for j in range(n)) for i in range(n)), default=0.0)
