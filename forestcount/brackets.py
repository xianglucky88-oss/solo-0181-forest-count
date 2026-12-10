"""Tree span scoring keeps label identity and counts empty comparisons."""
def brackets(tree, lexical=False):
    if not tree.children:
        return {(tree.span, tree.symbol)} if lexical else set()
    return {(tree.span, tree.symbol)}.union(*(brackets(child, lexical) for child in tree.children))

def bracket_score(candidate, reference):
    actual, expected = brackets(candidate), brackets(reference)
    denominator = len(actual) + len(expected)
    return 2 * len(actual & expected) / denominator if denominator else 1.0
