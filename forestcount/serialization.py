"""Stable JSON-compatible grammar interchange preserving production IDs."""
from .grammar import Grammar
from .rules import Rule

def pack(grammar):
    return {'version': 1, 'start': grammar.start,
            'rules': [(r.key, r.parent, list(r.children), r.probability) for r in grammar.rules]}

def unpack(payload):
    if not isinstance(payload, dict) or set(payload) != {'version', 'start', 'rules'} or payload['version'] != 1:
        raise ValueError('unsupported grammar document')
    return Grammar(payload['start'], tuple(Rule(*record) for record in payload['rules']))
