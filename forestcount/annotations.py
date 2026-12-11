"""Existential span annotations produced independently by review endpoints.

An annotation says that *some* node covering an exact half-open span
``[i, j)`` carries a label from an allowed set.  It is an existential,
disjunctive predicate: one node with any allowed label satisfies the whole
annotation.  Distinct annotations on the same span (including annotations
coming from different endpoints) are *conjoined*: the derivation must witness
each of them, though different nodes may witness different annotations and a
single node may witness several at once.

The raw labels and spans are only visible to the endpoint that owns the
annotation.  :class:`AnnotationShard` is the endpoint-side object; it is
published to the aggregator as an opaque :class:`FactorTable`, which only
carries numeric per-label indicator positions keyed by sentence and span
identity, never a label name, token string or annotation provenance.
"""
from dataclasses import dataclass
from types import MappingProxyType

# At most this many independent annotations may be conjoined on one span; the
# mask-layered closure enumerates one layer per requirement slot.
MAX_REQUIREMENTS_PER_SPAN = 15


@dataclass(frozen=True, slots=True)
class SpanAnnotation:
    """One endpoint's existential, disjunctive label requirement on one span."""

    sentence: str
    span: tuple[int, int]
    labels: frozenset[str]

    def __post_init__(self):
        span = (int(self.span[0]), int(self.span[1]))
        if not self.sentence or span[0] >= span[1]:
            raise ValueError("annotation needs a sentence and a nonempty span")
        if any(not isinstance(label, str) or not label for label in self.labels):
            raise ValueError("annotation labels must be nonempty strings")
        object.__setattr__(self, "span", span)
        object.__setattr__(self, "labels", frozenset(self.labels))

    def factor(self, label_order):
        """Numeric indicator positions over the grammar's label vocabulary.

        Labels absent from the grammar contribute no position, so an annotation
        whose allowed labels are all unsupported yields an empty requirement
        slot that no node can witness -- the reviewer reports a decided zero.
        This is the only object allowed to leave the owning endpoint: it holds
        opaque integer positions, never label names.
        """
        return tuple(sorted(label_order[label] for label in self.labels
                            if label in label_order))


@dataclass(frozen=True, slots=True)
class AnnotationShard:
    """The annotations held by one review endpoint for its spans."""

    endpoint: str
    items: tuple[SpanAnnotation, ...]

    def __post_init__(self):
        if not self.endpoint:
            raise ValueError("annotation shard needs an endpoint identity")
        object.__setattr__(self, "items", tuple(self.items))


@dataclass(frozen=True, slots=True)
class FactorTable:
    """Aggregator-side requirement slots keyed by sentence and span identity.

    ``factors[sentence][span]`` is a tuple of requirement *slots*; each slot is
    a tuple of allowed label positions (the disjunction inside one annotation).
    Slots are conjoined across the tuple.  Slots are stored sorted and
    de-duplicated, which makes the merge associative and commutative, so
    repacking shards, reassigning endpoints or reordering replies cannot change
    the table.
    """

    label_order: object
    factors: object

    def span_count(self, sentence):
        return len(self.factors.get(sentence, ()))

    def requirements_for(self, sentence, length):
        """Validate spans and return ``{(i, j): tuple-of-slot-position-tuples}``."""
        result = {}
        for (i, j), slots in self.factors.get(sentence, {}).items():
            if not 0 <= i < j <= length:
                raise ValueError("annotation span outside sentence")
            if len(slots) > MAX_REQUIREMENTS_PER_SPAN:
                raise ValueError("too many conjoined annotations on one span")
            result[i, j] = slots
        return result


def publish(shards, label_order):
    """Convert endpoint shards into the aggregator-visible factor table.

    Each annotation becomes one requirement slot.  Slots on a span are sorted
    and de-duplicated so the published table is independent of which endpoint
    held which annotation and of publication order.
    """
    grouped = {}
    owners = {}
    for shard in tuple(shards):
        for annotation in shard.items:
            positions = annotation.factor(label_order)
            bucket = grouped.setdefault(annotation.sentence, {}).setdefault(
                annotation.span, set())
            # An empty tuple is a valid (unwitnessable) slot; keep it distinct.
            bucket.add(positions)
            owners.setdefault((annotation.sentence, annotation.span), set()).add(
                shard.endpoint)
    frozen = MappingProxyType({
        sentence: MappingProxyType({
            span: tuple(sorted(slots)) for span, slots in span_slots.items()
        })
        for sentence, span_slots in grouped.items()
    })
    return (FactorTable(MappingProxyType(dict(label_order)), frozen),
            MappingProxyType({key: frozenset(names) for key, names in owners.items()}))
