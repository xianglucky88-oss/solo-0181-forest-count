"""Finite-derivation inside mass over unary closures with existential masks.

The base chart is built exactly as the classic CYK construction: lexical
productions create width-one nodes and binary productions combine two closed
child spans.  The difference is what *closed* means.  On every span the
creation node and its unary parents form a unary chain; the span's annotations
are requirement *slots*, each satisfied when some label of the chain belongs
to that slot's allowed label set.  We solve the unary closure once per
requirement bit-mask (bit ``r`` = requirement slot ``r``), so the full-mask
solution already contains every finite derivation whose unary chain witnesses
all of the span's conjoined requirements.

Two arithmetic modes share the code:

* ``boolean`` decides feasibility (the structurally decided zero case) with
  OR/AND, never touching floating point;
* ``probability`` accumulates normalized-rule mass in *linear* coordinates and
  solves the closure linear systems with certified residuals.

Linear coordinates are used instead of log coordinates because the closure
step solves ``x = U x + b``; the linear solve needs addition, and float64
linear accumulation keeps certified normal readings within the 1e-8 relative
tolerance while subnormal results are compared by a single ULP separately.
"""
from dataclasses import dataclass
from math import fsum
from types import MappingProxyType

from .linearsolve import (ILL_CONDITIONED_KAPPA, SolveResult, _condition_estimate,
                          _forward_elimination, solve_system)
from .ugrammar import unary_index
from .unaryscc import unary_components


@dataclass(frozen=True, slots=True)
class BaseEdge:
    """A lexical or binary contribution into a span's creation node."""

    rule_key: str
    parent: str
    children: tuple[tuple[int, int, str], ...]
    probability: float


@dataclass(slots=True)
class SpanRecord:
    """Everything the adjoint pass needs for one span's closure."""

    span: tuple[int, int]
    labels: tuple[str, ...]
    required_mask: int            # bit r set iff requirement slot r must hold
    label_witness: object         # label -> mask of requirement slots it satisfies
    base: object                  # label -> tuple[BaseEdge]
    base_terms: object = None     # label -> tuple[(BaseEdge, linear mass)]
    solutions: object = None      # mask -> tuple[x over labels]
    matrices: object = None       # mask -> list[list[float]] of (I - A)
    rhs: object = None            # mask -> list[float]
    rhs_terms: object = None      # mask -> tuple of provenance terms
    certified: bool = True
    residual: float = 0.0


@dataclass(frozen=True, slots=True)
class UnaryForest:
    grammar: object
    tokens: tuple[str, ...]
    label_order: object
    records: object
    span_order: tuple[tuple[int, int], ...]
    annotation: object            # span -> (required_mask, label_witness)
    productive: frozenset[str]
    closed_components: frozenset[int]
    components: object


@dataclass(frozen=True, slots=True)
class Feasibility:
    feasible: bool
    reason: str | None


def _span_order(length):
    return [(i, i + width) for width in range(1, length + 1) for i in range(length - width + 1)]


def all_submasks(mask):
    """Every submask of ``mask`` (including 0 and itself) in ascending order.

    Numeric ascending guarantees each proper submask precedes its supermask,
    which is exactly the dependency order the mask-layered closure needs.
    """
    out = [0]
    sub = mask
    while sub:
        out.append(sub)
        sub = (sub - 1) & mask
    return tuple(sorted(out))


def _build_annotation(requirements, label_order):
    """Turn requirement slots into ``(required_mask, label -> witness mask)``.

    ``requirements`` is a tuple of slots, each slot a tuple of allowed label
    positions.  Requirement slot ``r`` is represented by bit ``1 << r``; a
    grammar label witnesses exactly the slots whose allowed sets contain it.
    An empty slot (no supported label) sets a requirement bit no label can
    witness, which the feasibility pass proves is an unwitnessable zero.
    """
    required_mask = (1 << len(requirements)) - 1
    label_witness = {label: 0 for label in label_order}
    for r, slot_positions in enumerate(requirements):
        bit = 1 << r
        allowed = set(slot_positions)
        for label, position in label_order.items():
            if position in allowed:
                label_witness[label] |= bit
    return required_mask, MappingProxyType(label_witness)


def _closure_labels(base_labels, uindex):
    """Symbols connected to a creation label by any unary path (either direction)."""
    labels = set(base_labels)
    frontier = list(base_labels)
    while frontier:
        current = frontier.pop()
        neighbours = [parent for parent, _w, _k in uindex.incoming.get(current, ())]
        neighbours.extend(child for child, _w, _k in uindex.outgoing.get(current, ()))
        for symbol in neighbours:
            if symbol not in labels:
                labels.add(symbol)
                frontier.append(symbol)
    return tuple(sorted(labels))


def _split_admits_annotations(i, k, j, annotated_spans):
    """A binary split is legal only if it crosses no annotated subspan.

    Every annotation on a span strictly inside ``[i, j)`` must be wholly inside
    one of the two children ``[i, k)`` / ``[k, j)``; a split that cuts through
    an annotated span can never produce a node covering it, so that requirement
    could not be witnessed and the split is pruned.  An annotation on the full
    span ``[i, j)`` is witnessed by the current node's unary chain, not by a
    split, and therefore does not restrict ``k``.
    """
    for (a, b) in annotated_spans:
        if (a, b) == (i, j):
            continue
        if a < k < b and i <= a and b <= j:
            return False
    return True


def build_base_forest(grammar, tokens, requirements_by_span):
    """Construct lexical/binary base edges and per-span annotation witnesses."""
    index = grammar.indexed
    uindex = unary_index(grammar)
    label_order = MappingProxyType({symbol: pos for pos, symbol in enumerate(sorted(
        {rule.parent for rule in grammar.rules}
    ))})
    annotation = {}
    for span, slots in requirements_by_span.items():
        annotation[span] = _build_annotation(slots, label_order)
    annotated_spans = frozenset(requirements_by_span)
    order = _span_order(len(tokens))
    records = {}
    closed_feasible = set()
    for (i, j) in order:
        base = {}
        if j == i + 1:
            for rule, _ in index.lexical.get(tokens[i], ()):
                base.setdefault(rule.parent, []).append(
                    BaseEdge(rule.key, rule.parent, (), rule.probability))
        else:
            for k in range(i + 1, j):
                if not _split_admits_annotations(i, k, j, annotated_spans):
                    continue
                left_cell = records.get((i, k))
                right_cell = records.get((k, j))
                if left_cell is None or right_cell is None:
                    continue
                for left in left_cell.labels:
                    if (i, k, left) not in closed_feasible:
                        continue
                    for right in right_cell.labels:
                        if (k, j, right) not in closed_feasible:
                            continue
                        for rule, _ in index.binary.get((left, right), ()):
                            base.setdefault(rule.parent, []).append(BaseEdge(
                                rule.key, rule.parent,
                                ((i, k, left), (k, j, right)), rule.probability))
        if not base:
            continue
        labels = _closure_labels(tuple(base), uindex)
        required_mask, label_witness = annotation.get((i, j), (0, {}))
        if not label_witness:
            label_witness = MappingProxyType({label: 0 for label in label_order})
        record = SpanRecord((i, j), labels, required_mask, label_witness,
                            MappingProxyType({key: tuple(value) for key, value in base.items()}))
        records[i, j] = record
        for label in labels:
            closed_feasible.add((i, j, label))
    # A symbol is productive only when it has a lexical/binary base edge; labels
    # that enter solely through the unary closure must not be counted, or the SCC
    # analysis would mistake a trapped unary component for a terminating one.
    productive = frozenset(
        label for record in records.values() for label in record.base)
    components, closed_components, _membership = unary_components(uindex, productive)
    return UnaryForest(grammar, tuple(tokens), label_order, MappingProxyType(records),
                       tuple(order), MappingProxyType(annotation), productive,
                       closed_components, components)


def feasibility(forest):
    """Boolean-semiring pass: decide whether any finite valid derivation exists."""
    uindex = unary_index(forest.grammar)
    closed_sets = set()
    span_ok = {}
    for (i, j) in forest.span_order:
        record = forest.records.get((i, j))
        if record is None:
            continue
        witness = record.label_witness
        witnessable = 0
        for bit in witness.values():
            witnessable |= bit
        unwitnessable = record.required_mask & ~witnessable
        labels = record.labels
        idx = {label: pos for pos, label in enumerate(labels)}
        base_reach = [False] * len(labels)
        for pos, label in enumerate(labels):
            edges = record.base.get(label, ())
            # Base edges are disjunctive alternatives: the label is reachable if
            # at least one edge has every child span feasible and gated.
            base_reach[pos] = bool(edges) and any(
                all(child in closed_sets and span_ok.get(child[:2], True)
                    for child in edge.children)
                for edge in edges)
        reach = {}
        false_row = [False] * len(labels)
        for mask in all_submasks(record.required_mask):
            if mask & unwitnessable:
                # A requirement slot no label of this span can witness.
                reach[mask] = false_row
                continue
            row = [False] * len(labels)
            for pos, label in enumerate(labels):
                own = witness.get(label, 0) & mask
                if (mask & ~own) == 0 and base_reach[pos]:
                    row[pos] = True
            changed = True
            while changed:
                changed = False
                for pos, label in enumerate(labels):
                    own = witness.get(label, 0) & mask
                    residual = mask & ~own
                    for child, _w, _k in uindex.outgoing.get(label, ()):
                        child_pos = idx.get(child)
                        if child_pos is None:
                            continue
                        if residual == mask:
                            source = row[child_pos]
                        else:
                            source = reach.get(residual, false_row)[child_pos]
                        if source and not row[pos]:
                            row[pos] = True
                            changed = True
            reach[mask] = row
        full_row = reach[record.required_mask]
        span_ok[i, j] = any(full_row)
        for pos, label in enumerate(labels):
            if full_row[pos]:
                closed_sets.add((i, j, label))
    start = forest.grammar.start
    root = (0, len(forest.tokens), start)
    return Feasibility(root in closed_sets,
                       None if root in closed_sets
                       else "no finite derivation satisfies every span annotation")


def _decimal_closure(record, uindex, idx, mask, solutions_float):
    """High-precision closure solve for one near-singular requirement layer.

    The matrix and right-hand side are rebuilt directly from rule probabilities
    (rather than reusing float64 arrays that already carry cancellation error
    in their tiny diagonal), solved in decimal arithmetic, then rounded to
    float64 so the adjoint pass and aggregation keep a single numeric type.
    """
    from decimal import Decimal, getcontext
    previous = getcontext().prec
    getcontext().prec = 340
    try:
        n = len(record.labels)
        witness = record.label_witness
        D = Decimal
        matrix = [[D(0) for _ in range(n)] for _ in range(n)]
        rhs = [D(0) for _ in range(n)]
        for pos, label in enumerate(record.labels):
            own = witness.get(label, 0) & mask
            residual = mask & ~own
            if residual == 0:
                for _edge, value in record.base_terms[label]:
                    rhs[pos] += D(str(value))
            matrix[pos][pos] += D(1)
            if residual == mask:
                for child, weight, _key in uindex.outgoing.get(label, ()):
                    child_pos = idx.get(child)
                    if child_pos is not None:
                        matrix[pos][child_pos] -= D(str(weight))
            else:
                prior = solutions_float.get(residual)
                if prior is not None:
                    for child, weight, _key in uindex.outgoing.get(label, ()):
                        child_pos = idx.get(child)
                        if child_pos is not None:
                            rhs[pos] += D(str(weight)) * D(str(prior[child_pos]))
        # Gaussian elimination with partial pivoting in decimal.
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(matrix[r][col]))
            if matrix[pivot][col] == 0:
                continue
            if pivot != col:
                matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
                rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
            pivot_value = matrix[col][col]
            for r in range(col + 1, n):
                factor = matrix[r][col] / pivot_value
                if factor == 0:
                    continue
                for c in range(col, n):
                    matrix[r][c] -= factor * matrix[col][c]
                rhs[r] -= factor * rhs[col]
        x = [D(0)] * n
        for col in range(n - 1, -1, -1):
            if matrix[col][col] == 0:
                x[col] = D(0)
                continue
            total = rhs[col]
            for c in range(col + 1, n):
                total -= matrix[col][c] * x[c]
            x[col] = total / matrix[col][col]
        return tuple(float(value) for value in x)
    finally:
        getcontext().prec = previous


def _build_system(record, uindex, idx, mask, solutions):
    """Build ``(I - A) x = b`` with provenance terms for one requirement mask."""
    n = len(record.labels)
    witness = record.label_witness
    matrix = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    terms = []
    for pos, label in enumerate(record.labels):
        own = witness.get(label, 0) & mask
        residual = mask & ~own
        if residual == 0:
            for edge, value in record.base_terms[label]:
                rhs[pos] += value
                terms.append((pos, "base", edge, value))
        matrix[pos][pos] += 1.0
        same_layer = residual == mask
        for child, weight, key in uindex.outgoing.get(label, ()):
            child_pos = idx.get(child)
            if child_pos is None:
                continue
            if same_layer:
                matrix[pos][child_pos] -= weight
                terms.append((pos, "unary-same", (key, weight, child_pos), None))
            else:
                prior = solutions.get(residual)
                if prior is None:
                    continue
                value = weight * prior[child_pos]
                rhs[pos] += value
                terms.append((pos, "unary-cross", (key, weight, child_pos, residual), value))
    return matrix, rhs, terms


def solve_probability(forest, clock=None):
    """Probability-semiring inside pass with mask-layered unary closure."""
    uindex = unary_index(forest.grammar)
    # gated[(i,j,label)]: mass that ALSO satisfies the span's own annotations;
    # this is the gating mass parent binary edges are allowed to consume.
    gated = {}
    # span_ok[(i,j)]: at least one label realizes the span's full requirements.
    # A span that fails its own existential annotations contributes zero mass to
    # every parent combination, regardless of individual label masses.
    span_ok = {}
    all_certified = True
    worst_residual = 0.0
    for (i, j) in forest.span_order:
        record = forest.records.get((i, j))
        if record is None:
            continue
        witness = record.label_witness
        witnessable = 0
        for bit in witness.values():
            witnessable |= bit
        unwitnessable = record.required_mask & ~witnessable
        labels = record.labels
        idx = {label: pos for pos, label in enumerate(labels)}
        base_terms = {}
        for label in labels:
            terms = []
            for edge in record.base.get(label, ()):
                child_mass = 1.0
                for child in edge.children:
                    # Span-level gating: an annotation-failing child span cannot
                    # be used by any binary parent even if some label has mass.
                    if not span_ok.get(child[:2], True):
                        child_mass = 0.0
                        break
                    child_mass *= gated[child]
                terms.append((edge, edge.probability * child_mass))
            base_terms[label] = tuple(terms)
        record.base_terms = MappingProxyType(base_terms)
        # Labels inside a closed SCC with no positive-weight exit have no finite
        # terminating mass.  Pinning their equation to x = 0 removes the exact
        # singularity (a zero row of I - A) and records the structural zero.
        membership = {symbol: cid for cid, component in enumerate(forest.components)
                      for symbol in component}
        trapped_positions = frozenset(
            idx[label] for label in labels
            if membership.get(label) in forest.closed_components
            and all(
                child in idx and membership.get(child) == membership.get(label)
                for child, _w, _k in uindex.outgoing.get(label, ())
            )
        )
        solutions, matrices, rhs_store, term_store = {}, {}, {}, {}
        n = len(labels)
        identity = [[1.0 if r == c else 0.0 for c in range(n)] for r in range(n)]
        zero = tuple(0.0 for _ in labels)
        # Detect near-closed unary coupling directly from rule probabilities.
        # A self-loop whose weight rounds 1-w to zero in float64 still needs the
        # high-precision path; float matrix conditioning alone cannot see it.
        near_closed_edge = any(
            child == parent and 0.0 < weight < 1.0 and (1.0 - weight) == 0.0
            for parent, rows in uindex.outgoing.items()
            for child, weight, _key in rows if parent in idx
        )
        for mask in all_submasks(record.required_mask):
            if mask & unwitnessable:
                solutions[mask] = zero
                matrices[mask] = identity
                rhs_store[mask] = [0.0] * n
                term_store[mask] = ()
                continue
            matrix, rhs, terms = _build_system(record, uindex, idx, mask, solutions)
            for trapped in trapped_positions:
                matrix[trapped] = [1.0 if c == trapped else 0.0 for c in range(n)]
                rhs[trapped] = 0.0
            if clock is not None:
                clock.tick(n)
            result = solve_system(matrix, rhs, clock)
            # A near-singular unary subsystem hides cancellation error from the
            # residual check; rebuild and solve that layer in high precision.
            rows, pivots, _growth = _forward_elimination(matrix, rhs)
            if near_closed_edge or _condition_estimate(rows, pivots, matrix) > ILL_CONDITIONED_KAPPA:
                decimal_x = _decimal_closure(record, uindex, idx, mask, solutions)
                result = SolveResult(decimal_x, True, result.residual, result.refinement)
            all_certified = all_certified and result.certified
            worst_residual = max(worst_residual, result.residual)
            solutions[mask] = result.x
            matrices[mask] = matrix
            rhs_store[mask] = rhs
            term_store[mask] = tuple(terms)
        record.solutions = MappingProxyType(solutions)
        record.matrices = MappingProxyType(matrices)
        record.rhs = MappingProxyType(rhs_store)
        record.rhs_terms = MappingProxyType(term_store)
        record.certified = all_certified
        record.residual = worst_residual
        full = record.required_mask
        full_solution = solutions[full]
        span_ok[i, j] = any(value > 0.0 for value in full_solution)
        for pos, label in enumerate(labels):
            gated[i, j, label] = full_solution[pos] if span_ok[i, j] else 0.0
    return gated, all_certified, worst_residual
