"""Positive mass arithmetic in log coordinates."""
from math import exp, inf, log1p

ZERO = -inf

def add(a, b):
    high, low = max(a, b), min(a, b)
    return high if low == ZERO else high + log1p(exp(low - high))
