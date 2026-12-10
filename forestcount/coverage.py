"""Distinguish unproductive symbols, nonreachable symbols and missing words."""
def grammar_coverage(grammar):
    positive = tuple(r for r in grammar.rules if r.probability)
    productive = {r.parent for r in positive if len(r.children) == 1}
    while True:
        expanded = productive | {r.parent for r in positive if len(r.children) == 2 and set(r.children) <= productive}
        if expanded == productive:
            break
        productive = expanded
    reachable = {grammar.start}
    while True:
        expanded = reachable | {c for r in positive if len(r.children) == 2 and r.parent in reachable for c in r.children}
        if expanded == reachable:
            break
        reachable = expanded
    parents = {r.parent for r in grammar.rules}
    return {'unproductive': tuple(sorted(parents - productive)), 'unreachable': tuple(sorted(parents - reachable)),
            'terminals': tuple(sorted(r.children[0] for r in positive if len(r.children) == 1 and r.parent in reachable))}
