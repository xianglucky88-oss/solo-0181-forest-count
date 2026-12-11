"""Canonical tree identities and the deterministic review tie order.

A tree identity is the root-down sequence of ``(rule key, split position)``
events, visited left child before right child. Identities only use persistent
rule keys and token positions, so they stay invariant when forest shards or
response batches are reordered.
"""


def tree_path(tree):
    """Return the root-down rule/split identity path of one reconstructed tree."""
    path = []
    _walk(tree, path)
    return tuple(path)


def _walk(tree, path):
    split = tree.children[0].span[1] if tree.children else tree.span[1] - tree.span[0]
    path.append((tree.rule, split))
    for child in tree.children:
        _walk(child, path)


def compare_paths(left, right):
    """Compare identity paths lexicographically by rule key then split position."""
    for (l_rule, l_split), (r_rule, r_split) in zip(left, right):
        if l_rule != r_rule:
            return -1 if l_rule < r_rule else 1
        if l_split != r_split:
            return -1 if l_split < r_split else 1
    if len(left) != len(right):
        return -1 if len(left) < len(right) else 1
    return 0


class _PathKey:
    __slots__ = ('path',)

    def __init__(self, path):
        self.path = path

    def __lt__(self, other):
        return compare_paths(self.path, other.path) < 0

    def __eq__(self, other):
        return compare_paths(self.path, other.path) == 0


def canonical_trees(forest, post, limit=None):
    """Enumerate legal root trees sorted by the review tie order.

    The posterior is only used to obtain the root node; every enumerated tree
    is a complete forest derivation and therefore carries positive posterior
    mass.
    """
    from .derivations import enumerate_trees
    trees = tuple(enumerate_trees(forest, post.root, limit=limit))
    return tuple(sorted(trees, key=lambda t: _PathKey(tree_path(t))))


def path_probability(tree, post):
    """Posterior probability of a complete tree under its forest posterior."""
    from .derivations import tree_posterior
    return tree_posterior(tree, post)
