"""Publish the likelihood and expected counts of one E-step."""
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Statistics:
    weighted_log_mass: float
    expected: tuple[tuple[str, float], ...]
    unreachable: tuple[str, ...]
    weight: float
