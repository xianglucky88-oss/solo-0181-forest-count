"""Packed alternatives retaining rule identity and child nodes."""
from dataclasses import dataclass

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
