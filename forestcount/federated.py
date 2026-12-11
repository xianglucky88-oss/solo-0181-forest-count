"""Federated structural training when each endpoint owns only part of the rules.

Rule detail and current weights stay inside :class:`RuleShard` objects.  The
coordinator asks a shard for the candidates of one terminal or one child pair,
receives one inference summary per sentence, and forwards expected counts plus
shared parent denominators for re-estimation.  It never enumerates a shard's
complete rule table or raw weight table.

Two conventions are preserved exactly:

* a sentence is parsed against the union of every shard, so a derivation may
  mix rules owned by different endpoints even though no single endpoint can
  account for the whole sentence;
* rules with the same parent share one normalization and one pseudocount
  denominator no matter which endpoints own them.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import fsum, isclose, isfinite, log
from types import MappingProxyType
from zlib import crc32

from .cells import spans
from .conditioned import conditional
from .corpus import Sentence
from .intersection import intersect
from .marginals import alternatives
from .masks import Constraints
from .packed import Edge, Forest
from .parse_budget import ParseBudget
from .posterior import posterior
from .root import Unparseable
from .rules import Rule
from .stats import Statistics
from .supervised import StructuralObservation


__all__ = (
    'RuleShape', 'RuleShard', 'ShardProposal', 'ShardRound', 'ShardSummary',
    'FederatedGrammar', 'Federation', 'FederatedReading', 'FederatedObserver',
    'FederatedStatistics', 'FederatedIteration', 'FederatedTraining',
    'federated_parse', 'federated_structural_expectation',
    'federated_reestimate', 'train_federated', 'train_structural_federated',
    'train_distributed', 'split_grammar', 'make_shards',
)


@dataclass(frozen=True, slots=True)
class RuleShape:
    """The part of a production an automaton or a tree reader may inspect."""

    key: str
    parent: str
    children: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'children', tuple(self.children))


@dataclass(frozen=True, slots=True)
class ShardProposal:
    """Pre-update aggregate: parent partial totals, never per-rule rows."""

    partial_totals: tuple[tuple[str, float, int], ...]
    all_positive: bool


@dataclass(frozen=True, slots=True)
class ShardSummary:
    """Post-update local aggregate returned to the coordinator."""

    name: str
    maximum_change: float


@dataclass(frozen=True, slots=True)
class ShardRound:
    """One locally retained round: expected usage and resulting weights."""

    index: int
    expected: tuple[tuple[str, float], ...]
    probabilities: tuple[tuple[str, float], ...]
    maximum_change: float

    def expected_for(self, key):
        return dict(self.expected).get(key)

    def probability_for(self, key):
        return dict(self.probabilities).get(key)


@dataclass(frozen=True, slots=True)
class FederatedReading:
    """One sentence's inference result: enough for likelihood and counts."""

    key: str
    weight: float
    log_mass: float
    probability: float
    counts: tuple[tuple[str, float], ...]

    @property
    def weighted_log_mass(self):
        return self.log_mass * self.weight


class RuleShard:
    """A local rule table whose identities and weights never leave the shard.

    The public surface is deliberately narrow: candidate queries for one
    terminal or one child pair, a shape by identity, local parent totals and
    per-round readings.  No method hands the complete table to a coordinator.
    """

    def __init__(self, name, rules):
        if not isinstance(name, str) or not name:
            raise ValueError('a rule shard needs a nonempty name')
        rules = tuple(rules)
        if any(not isinstance(rule, Rule) for rule in rules):
            raise ValueError('rule shards store Rule objects')
        keys = [rule.key for rule in rules]
        if len(keys) != len(set(keys)):
            raise ValueError('duplicate rule key inside one shard')
        self._name = name
        self._rules = rules
        self._history = []
        self._reindex()

    @property
    def name(self):
        return self._name

    @property
    def keys(self):
        """Rule identities only; used for routing and ownership checks."""
        return tuple(rule.key for rule in self._rules)

    def owns(self, key):
        return key in self._by_key

    def shape(self, key):
        rule = self._by_key.get(key)
        return None if rule is None else RuleShape(rule.key, rule.parent, rule.children)

    def lexical_candidates(self, terminal):
        """``(key, parent, log weight)`` rows for one terminal."""
        return self._lexical.get(terminal, ())

    def binary_candidates(self, left, right):
        """``(key, parent, log weight)`` rows for one child pair."""
        return self._binary.get((left, right), ())

    def parent_probability_totals(self):
        groups = defaultdict(list)
        for rule in self._rules:
            groups[rule.parent].append(rule.probability)
        return tuple((parent, fsum(values), len(values)) for parent, values in groups.items())

    def probability_of(self, key):
        """Local current weight of one owned identity, for owner-side reads."""
        rule = self._by_key.get(key)
        if rule is None:
            raise KeyError(key)
        return rule.probability

    def round(self, index):
        return self._history[index]

    @property
    def rounds(self):
        return len(self._history)

    def log_weight_summary(self):
        if any(not rule.probability for rule in self._rules):
            return float('-inf'), False
        return fsum(log(rule.probability) for rule in self._rules), True

    def propose(self, counts, pseudocount):
        """Contribute this shard's shares of the global parent denominators."""
        partials = defaultdict(list)
        sizes = defaultdict(int)
        for rule in self._rules:
            weight = counts.get(rule.key, 0.0) + pseudocount
            if not isfinite(weight) or weight < 0:
                raise ValueError('invalid rule count')
            partials[rule.parent].append(weight)
            sizes[rule.parent] += 1
        all_positive = all(rule.probability > 0 for rule in self._rules)
        return ShardProposal(tuple((parent, fsum(values), sizes[parent])
                                   for parent, values in partials.items()), all_positive)

    def commit(self, index, counts, parent_totals, pseudocount):
        """Publish locally normalized weights using the shared parent totals."""
        if type(index) is not int or index < 0:
            raise ValueError('invalid shard round index')
        expected, probabilities, rules = [], [], []
        movement = 0.0
        for rule in self._rules:
            count = counts.get(rule.key, 0.0)
            weight = count + pseudocount
            total = parent_totals.get(rule.parent)
            if total is None:
                raise ValueError('missing parent normalization total')
            probability = weight / total if total else rule.probability
            if not isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError('invalid re-estimated probability')
            movement = max(movement, abs(probability - rule.probability))
            expected.append((rule.key, count))
            probabilities.append((rule.key, probability))
            rules.append(replace(rule, probability=probability))
        self._rules = tuple(rules)
        self._reindex()
        self._history.append(ShardRound(index, tuple(expected), tuple(probabilities), movement))
        return ShardSummary(self._name, movement)

    def record(self, index, counts):
        """Retain one round that ends the training loop without an update."""
        if type(index) is not int or index < 0:
            raise ValueError('invalid shard round index')
        expected = tuple((rule.key, counts.get(rule.key, 0.0)) for rule in self._rules)
        probabilities = tuple((rule.key, rule.probability) for rule in self._rules)
        self._history.append(ShardRound(index, expected, probabilities, 0.0))
        return ShardSummary(self._name, 0.0)

    def parses_alone(self, start, tokens, constraints=None, edge_limit=100_000, probe_limit=500_000):
        """Whether this endpoint's rules alone can span the sentence."""
        tokens = tuple(tokens)
        if not 1 <= len(tokens) <= 192 or any(not isinstance(t, str) or not t for t in tokens):
            raise ValueError('expected 1 to 192 nonempty text tokens')
        constraints = constraints if constraints is not None else Constraints()
        constraints.validate(len(tokens))
        budget = ParseBudget(edge_limit, probe_limit)
        chart = {}
        for i, j in spans(len(tokens)):
            if not constraints.span(i, j):
                continue
            reachable = set()
            if j == i + 1:
                for key, parent, _ in self.lexical_candidates(tokens[i]):
                    if constraints.label(i, j, parent):
                        budget.edge()
                        reachable.add(parent)
            else:
                for k in range(i + 1, j):
                    if not constraints.split(i, k, j):
                        continue
                    for left in chart.get((i, k), ()):
                        for right in chart.get((k, j), ()):
                            budget.probe()
                            for key, parent, _ in self.binary_candidates(left, right):
                                if constraints.label(i, j, parent):
                                    budget.edge()
                                    reachable.add(parent)
            if reachable:
                chart[i, j] = frozenset(reachable)
        return start in chart.get((0, len(tokens)), ())

    def _reindex(self):
        lexical = defaultdict(list)
        binary = defaultdict(list)
        for rule in sorted(self._rules, key=lambda item: item.key):
            if rule.probability:
                row = (rule.key, rule.parent, log(rule.probability))
                target, bucket = ((lexical, rule.children[0]) if len(rule.children) == 1
                                  else (binary, rule.children))
                target[bucket].append(row)
        self._by_key = {rule.key: rule for rule in self._rules}
        self._lexical = {key: tuple(value) for key, value in lexical.items()}
        self._binary = {key: tuple(value) for key, value in binary.items()}


class FederatedGrammar:
    """The grammar view handed to forests: identity lookups, never enumeration."""

    def __init__(self, start, federation):
        self.start = start
        self.by_key = _ShapeMap(federation)

    def __repr__(self):
        return f'FederatedGrammar(start={self.start!r})'


class _ShapeMap:
    """Lazy ``by_key`` replacement resolving one identity at a time.

    Iteration yields rule *identities* only, which routing and bookkeeping
    already need; parents, children and weights stay inside each shard.
    """

    def __init__(self, federation):
        self._federation = federation

    def get(self, key, default=None):
        shape = self._federation.shape(key)
        return default if shape is None else shape

    def __getitem__(self, key):
        shape = self._federation.shape(key)
        if shape is None:
            raise KeyError(key)
        return shape

    def __contains__(self, key):
        return self._federation.shape(key) is not None

    def __iter__(self):
        return iter(self._federation.rule_keys)

    def __len__(self):
        return len(self._federation.rule_keys)

    def keys(self):
        return list(self._federation.rule_keys)


class Federation:
    """Endpoints queried together during parsing and re-estimation."""

    def __init__(self, start, shards, *, reply_order=None):
        shards = tuple(shards)
        if not isinstance(start, str) or not start:
            raise ValueError('a federation needs a start symbol')
        if not shards:
            raise ValueError('a federation needs at least one rule shard')
        if any(not isinstance(shard, RuleShard) for shard in shards):
            raise ValueError('federations contain rule shards')
        names = [shard.name for shard in shards]
        if len(names) != len(set(names)):
            raise ValueError('duplicate shard name')
        owners = {}
        for shard in shards:
            for key in shard.keys:
                if key in owners:
                    raise ValueError('rule key owned by more than one shard')
                owners[key] = shard.name
        self._start = start
        self._shards = tuple(sorted(shards, key=lambda shard: shard.name))
        self._by_name = MappingProxyType({shard.name: shard for shard in self._shards})
        self._owners = MappingProxyType(dict(sorted(owners.items())))
        self._reply_order = reply_order
        self.grammar = FederatedGrammar(start, self)
        self.validate()
        self._reply_shards()

    @property
    def start(self):
        return self._start

    @property
    def shards(self):
        return self._shards

    @property
    def rule_keys(self):
        """Ownership identities only; no parents, children or weights."""
        return tuple(self._owners)

    def shard(self, name):
        shard = self._by_name.get(name)
        if shard is None:
            raise KeyError(name)
        return shard

    def owner(self, key):
        name = self._owners.get(key)
        if name is None:
            raise KeyError(key)
        return name

    def shape(self, key):
        name = self._owners.get(key)
        return None if name is None else self._by_name[name].shape(key)

    def route(self, key):
        """Assign a sentence identity to a driver without inspecting rules."""
        names = tuple(sorted(self._by_name))
        return names[crc32(key.encode()) % len(names)]

    def lexical(self, terminal):
        rows = []
        for shard in self._reply_shards():
            rows.extend(shard.lexical_candidates(terminal))
        rows.sort(key=lambda row: row[0])
        return tuple(rows)

    def binary(self, left, right):
        rows = []
        for shard in self._reply_shards():
            rows.extend(shard.binary_candidates(left, right))
        rows.sort(key=lambda row: row[0])
        return tuple(rows)

    def validate(self):
        """Check shared parent normalization without reading rule rows."""
        totals = defaultdict(list)
        for shard in self._reply_shards():
            for parent, partial, _ in shard.parent_probability_totals():
                totals[parent].append(partial)
        if self._start not in totals:
            raise ValueError('undefined start')
        for parent, parts in totals.items():
            if not isclose(fsum(parts), 1, rel_tol=1e-12, abs_tol=0):
                raise ValueError('all rules from a parent must sum to one')
        return True

    def log_weight_summary(self):
        parts = []
        positive = True
        for shard in self._reply_shards():
            value, shard_positive = shard.log_weight_summary()
            parts.append(value)
            positive = positive and shard_positive
        return (fsum(parts) if positive else float('-inf')), positive

    def parses_alone(self, name, tokens, constraints=None):
        return self.shard(name).parses_alone(self._start, tokens, constraints)

    def _reply_shards(self):
        if self._reply_order is None:
            return self._shards
        ordered = tuple(self._reply_order(self._shards))
        if len(ordered) != len(self._shards) or set(ordered) != set(self._shards):
            raise ValueError('reply order must contain every shard exactly once')
        return ordered


def _parse_federated(federation, tokens, constraints=None, edge_limit=120_000, probe_limit=600_000):
    tokens = tuple(tokens)
    if not 1 <= len(tokens) <= 192 or any(not isinstance(token, str) or not token for token in tokens):
        raise ValueError('expected 1 to 192 nonempty text tokens')
    constraints = constraints if constraints is not None else Constraints()
    constraints.validate(len(tokens))
    budget = ParseBudget(edge_limit, probe_limit)
    chart = {}
    for i, j in spans(len(tokens)):
        if not constraints.span(i, j):
            continue
        cell = defaultdict(list)
        for parent, edge in _federated_alternatives(federation, chart, tokens, constraints, budget, i, j):
            if constraints.label(i, j, parent):
                budget.edge()
                cell[parent].append(edge)
        if cell:
            chart[i, j] = MappingProxyType({symbol: tuple(edges) for symbol, edges in cell.items()})
    return Forest(tokens, federation.grammar, MappingProxyType(chart), budget.edges, budget.probes)


def _federated_alternatives(federation, chart, tokens, constraints, budget, i, j):
    if j == i + 1:
        for key, parent, weight in federation.lexical(tokens[i]):
            yield parent, Edge(key, weight)
        return
    for k in range(i + 1, j):
        if not constraints.split(i, k, j):
            continue
        for left in chart.get((i, k), ()):
            for right in chart.get((k, j), ()):
                budget.probe()
                for key, parent, weight in federation.binary(left, right):
                    yield parent, Edge(key, weight, ((i, k, left), (k, j, right)))


def federated_parse(federation, tokens, constraints=None, edge_limit=100_000, probe_limit=500_000):
    """Build one shared forest from the union of every shard's candidates."""
    return _parse_federated(federation, tokens, constraints, edge_limit, probe_limit)


def _alternative_counts(evidence):
    values = defaultdict(list)
    for _, edge, probability in alternatives(evidence):
        values[edge.key].append(probability)
    return {key: fsum(group) for key, group in values.items()}


def _normalize(items):
    normalized, seen = [], set()
    for item in items:
        if isinstance(item, Sentence):
            item = StructuralObservation(item)
        elif not isinstance(item, StructuralObservation):
            if not hasattr(item, 'sentence') or not hasattr(item, 'automaton'):
                raise ValueError('structural observations need a sentence and automaton')
        if item.key in seen:
            raise ValueError('corpus requires distinct sentence keys')
        seen.add(item.key)
        normalized.append(item)
    return tuple(normalized)


def _read_sentence(federation, item, edge_limit, probe_limit):
    sentence = item.sentence
    forest = _parse_federated(federation, sentence.tokens, sentence.constraints, edge_limit, probe_limit)
    try:
        if item.automaton is None:
            evidence = posterior(forest)
            probability = 1.0
        else:
            product = intersect(forest, item.automaton, edge_limit=edge_limit, probe_limit=probe_limit)
            evidence = conditional(product)
            probability = evidence.acceptance_probability
    except Unparseable:
        return None
    return FederatedReading(sentence.key, sentence.weight, evidence.log_mass, probability,
                            tuple(_alternative_counts(evidence).items()))


@dataclass(frozen=True, slots=True)
class FederatedStatistics:
    """Batch aggregates plus per-sentence readings; no rule table."""

    statistics: Statistics
    accepted_probability: tuple[tuple[str, float], ...]
    readings: tuple[FederatedReading, ...]
    routes: tuple[tuple[str, str], ...]


class FederatedObserver:
    """The summary side: consumes readings, never shard internals."""

    def __init__(self, rule_keys):
        self._keys = tuple(rule_keys)
        self._counts = {key: [] for key in self._keys}
        self._likelihoods, self._weights = [], []
        self._probabilities, self._rejected, self._readings, self._routes = [], [], [], []

    def observe(self, key, route, reading):
        self._routes.append((key, route))
        if reading is None:
            self._rejected.append(key)
            return
        self._readings.append(reading)
        self._probabilities.append((key, reading.probability))
        self._likelihoods.append(reading.weighted_log_mass)
        self._weights.append(reading.weight)
        local = dict(reading.counts)
        for rule_key in self._keys:
            self._counts[rule_key].append(local.get(rule_key, 0.0) * reading.weight)

    def finish(self):
        statistics = Statistics(fsum(self._likelihoods),
                                tuple((key, fsum(self._counts[key])) for key in self._keys),
                                tuple(self._rejected), fsum(self._weights))
        return FederatedStatistics(statistics, tuple(self._probabilities), tuple(self._readings),
                                   tuple(self._routes))


def federated_structural_expectation(federation, items, *, edge_limit=120_000, probe_limit=600_000):
    """One distributed E-step producing only inference-level results."""
    observer = FederatedObserver(federation.rule_keys)
    for item in _normalize(items):
        route = federation.route(item.key)
        observer.observe(item.key, route, _read_sentence(federation, item, edge_limit, probe_limit))
    return observer.finish()


def federated_reestimate(federation, statistics, pseudocount=0.0, *, index=None):
    """Share parent denominators, then let each shard update its own rules."""
    if not isfinite(pseudocount) or pseudocount < 0:
        raise ValueError('invalid pseudocount')
    counts = dict(statistics.expected)
    if statistics.unreachable or counts.keys() != set(federation.rule_keys):
        raise ValueError('incomplete or incompatible statistics')
    if index is None:
        indexes = {shard.rounds for shard in federation.shards}
        index = indexes.pop() if len(indexes) == 1 else 0
    shards = federation._reply_shards()
    totals = defaultdict(list)
    for shard in shards:
        for parent, partial, _ in shard.propose(counts, pseudocount).partial_totals:
            totals[parent].append(partial)
    parent_totals = {parent: fsum(parts) for parent, parts in totals.items()}
    return tuple(shard.commit(index, counts, parent_totals, pseudocount) for shard in shards)


@dataclass(frozen=True, slots=True)
class FederatedIteration:
    """One round's batch readings, checkable by sentence identity."""

    index: int
    likelihood: float
    objective: float
    maximum_change: float
    accepted_probability: tuple[tuple[str, float], ...]
    rejected: tuple[str, ...]
    expected: tuple[tuple[str, float], ...]
    routes: tuple[tuple[str, str], ...]

    def acceptance_for(self, key):
        return dict(self.accepted_probability).get(key)

    def expected_for(self, key):
        return dict(self.expected).get(key)


@dataclass(frozen=True, slots=True)
class FederatedTraining:
    federation: object
    steps: tuple[FederatedIteration, ...]

    @property
    def iterations(self):
        return len(self.steps)

    def owner_for(self, key):
        return self.federation.owner(key)

    def expected_for(self, round_index, key):
        shard = self.federation.shard(self.federation.owner(key))
        return shard.round(round_index).expected_for(key)

    def probability_for(self, round_index, key):
        shard = self.federation.shard(self.federation.owner(key))
        return shard.round(round_index).probability_for(key)

    def final_probability(self, key):
        shard = self.federation.shard(self.federation.owner(key))
        return shard.probability_of(key)


def train_federated(federation, items, *, iterations=8, pseudocount=0.0, tolerance=1e-9):
    """Structural EM over sharded rules, matching the centralized contract."""
    if type(iterations) is not int or not 0 <= iterations <= 64:
        raise ValueError('invalid structural EM iteration limit')
    if not isfinite(pseudocount) or pseudocount < 0 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid smoothing or convergence tolerance')
    items = _normalize(items)
    reports = []
    movement = 0.0
    for step in range(iterations + 1):
        result = federated_structural_expectation(federation, items)
        statistics = result.statistics
        if statistics.unreachable:
            raise Unparseable(f'impossible structural observations: {statistics.unreachable}')
        prior = 0.0
        if pseudocount:
            log_sum, positive = federation.log_weight_summary()
            prior = pseudocount * log_sum if positive else float('-inf')
        objective = statistics.weighted_log_mass + prior
        if reports and objective < reports[-1].objective - 1e-10 * max(1.0, abs(reports[-1].objective)):
            raise ArithmeticError('structural EM objective decreased')
        reports.append(FederatedIteration(step, statistics.weighted_log_mass, objective, movement,
                                          result.accepted_probability, statistics.unreachable,
                                          statistics.expected, result.routes))
        if step == iterations or (step and movement <= tolerance):
            counts = dict(statistics.expected)
            for shard in federation.shards:
                shard.record(step, counts)
            break
        summaries = federated_reestimate(federation, statistics, pseudocount, index=step)
        movement = max((summary.maximum_change for summary in summaries), default=0.0)
    return FederatedTraining(federation, tuple(reports))


train_structural_federated = train_federated
train_distributed = train_federated


def split_grammar(grammar, assignment):
    """Build shards from a grammar and an explicit ``key -> shard name`` map."""
    groups = defaultdict(list)
    assigned = set()
    for rule in grammar.rules:
        name = assignment.get(rule.key)
        if name is None:
            raise ValueError(f'rule {rule.key!r} has no shard assignment')
        groups[name].append(rule)
        assigned.add(rule.key)
    if assigned != set(grammar.by_key):
        raise ValueError('shard assignment does not cover the grammar')
    return tuple(RuleShard(name, group) for name, group in sorted(groups.items()))


def make_shards(grammar, names):
    """Round-robin assignment used by the example; deployments may differ."""
    names = tuple(names)
    if not names:
        raise ValueError('at least one shard name is required')
    assignment = {rule.key: names[index % len(names)] for index, rule in enumerate(grammar.rules)}
    return split_grammar(grammar, assignment)
