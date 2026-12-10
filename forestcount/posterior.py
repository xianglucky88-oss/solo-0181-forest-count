"""Bind posterior mass to one root and its entire packed forest."""
from dataclasses import dataclass
from types import MappingProxyType
from .inside import inside
from .outside import outside
from .root import root_node

@dataclass(frozen=True, slots=True)
class Posterior:
    forest: object
    root: tuple[int, int, str]
    interior: object
    exterior: object
    log_mass: float

def posterior(forest, start=None):
    root = root_node(forest, start)
    interior = inside(forest)
    exterior = outside(forest, root, interior)
    return Posterior(forest, root, MappingProxyType(interior), MappingProxyType(exterior), interior[root])
