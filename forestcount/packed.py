"""Packed alternatives retaining rule identity and child nodes."""
from dataclasses import dataclass, field
from itertools import count

_FOREST_IDS = count()


def _new_token():
    return next(_FOREST_IDS)


@dataclass(frozen=True, slots=True)
class Edge:
    key: str
    weight: float
    children: tuple[tuple[int, int, str], ...] = ()


@dataclass(frozen=True, slots=True)
class Forest:
    tokens: tuple[str, ...]
    grammar: object
    chart: object
    edges: int
    probes: int
    token: int = field(default_factory=_new_token)
