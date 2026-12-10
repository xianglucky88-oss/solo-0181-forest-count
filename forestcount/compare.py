"""Compare grammar versions on exactly the same weighted observations."""
from .chart import parse
from .corpus import validate_corpus
from .posterior import posterior
from .root import Unparseable
from .entropy import tree_entropy

def compare(left, right, corpus):
    def measure(grammar, sentence):
        try:
            vote = posterior(parse(grammar, sentence.tokens, sentence.constraints))
        except Unparseable:
            return None
        return vote.log_mass, tree_entropy(vote)
    return tuple((sentence.key, measure(left, sentence), measure(right, sentence)) for sentence in validate_corpus(corpus))
