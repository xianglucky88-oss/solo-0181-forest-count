"""Strongly connected components of the unary nonterminal graph.

A unary production ``A -> B`` is a directed edge.  Finite derivations require
every unary cycle to have a *positive-weight exit*: an edge leaving the cycle
toward a symbol that can terminate through a lexical or binary production.  A
strongly connected component with no such exit traps every derivation that
enters it, so its terminating mass is exactly zero -- a structurally decided
zero, not a numerical accident.  Tarjan's algorithm gives deterministic SCC
ordering under the grammar's stable rule ordering.
"""


def _tarjan(nodes, outgoing):
    index_of = {}
    low = {}
    stack = []
    on_stack = set()
    counter = [0]
    components = []

    def visit(node):
        index_of[node] = low[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on_stack.add(node)
        for child, _, _ in outgoing.get(node, ()):
            if child not in index_of:
                visit(child)
                low[node] = min(low[node], low[child])
            elif child in on_stack:
                low[node] = min(low[node], index_of[child])
        if low[node] == index_of[node]:
            component = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.append(member)
                if member == node:
                    break
            components.append(tuple(sorted(component)))

    for node in sorted(nodes):
        if node not in index_of:
            visit(node)
    return tuple(components)


def unary_components(index, productive):
    """Return SCCs and the set of components with no positive-weight exit.

    ``productive`` is the set of symbols that can terminate (a positive-mass
    lexical or binary base exists).  A component is *closed* when none of its
    outgoing edges reaches either a productive symbol outside the component
    or another component that can escape; components are consumed in reverse
    topological order so escape status propagates exactly.
    """
    nodes = set(index.outgoing) | set(index.incoming) | set(productive)
    components = _tarjan(nodes, index.outgoing)
    membership = {symbol: cid for cid, component in enumerate(components) for symbol in component}
    escapes = [False] * len(components)
    closed = []
    for cid in reversed(range(len(components))):
        component = components[cid]
        members = set(component)
        can_escape = any(symbol in productive for symbol in component)
        for symbol in component:
            for child, weight, _ in index.outgoing.get(symbol, ()):
                if weight <= 0:
                    continue
                if child in members:
                    continue
                target = membership[child]
                if child in productive or escapes[target]:
                    can_escape = True
        escapes[cid] = can_escape
        if not can_escape:
            closed.append(cid)
    return components, frozenset(closed), membership
