"""Bound both successful alternatives and failed child-pair probes."""
from dataclasses import dataclass

class ParseLimit(ValueError):
    pass

@dataclass(slots=True)
class ParseBudget:
    max_edges: int
    max_probes: int
    edges: int = 0
    probes: int = 0

    def __post_init__(self):
        if min(self.max_edges, self.max_probes) < 1:
            raise ValueError('positive parse limits required')

    def edge(self):
        self.edges += 1
        if self.edges > self.max_edges:
            raise ParseLimit('packed edge budget exhausted')

    def probe(self):
        self.probes += 1
        if self.probes > self.max_probes:
            raise ParseLimit('child pair probe budget exhausted')
