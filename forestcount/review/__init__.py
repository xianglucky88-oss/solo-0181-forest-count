"""Distributed forest review: per-sentence tree choice under a submission quota.

Sentence endpoints keep their full forests and only publish :class:`SentenceSummary`
inference results. The review endpoint combines the summaries, scores whole-batch
candidates through :class:`Scorer`, and runs a branch-and-bound search in
:class:`ReviewCoordinator` while publishing monotone credible bounds on the
batch-optimal expected micro-averaged F1.
"""
from .identity import tree_path, compare_paths, canonical_trees
from .derivations import (enumerate_trees, edge_weight, log_tree_posterior,
                          tree_posterior, count_derivations)
from .distributions import (reward_distribution, distribution_to_json,
                            distribution_from_json, expected_match as distribution_expected_match,
                            expected_recall_ratio)
from .brackets import expected_reference_count, expected_matches, candidate_brackets
from .summary import SentenceSummary, summarize, choice_moments, restore_summary
from .scoring import ScoredChoice, Scorer, exact_batch_score, oracle_best
from .coordinator import (ReviewCoordinator, ReviewResult, SubmissionRecord,
                          ReviewTimeout, NoSummaryError, DuplicateSummaryError)

__all__ = (
    'tree_path', 'compare_paths', 'canonical_trees',
    'enumerate_trees', 'edge_weight', 'log_tree_posterior', 'tree_posterior',
    'count_derivations',
    'reward_distribution', 'distribution_to_json', 'distribution_from_json',
    'distribution_expected_match', 'expected_recall_ratio',
    'expected_reference_count', 'expected_matches', 'candidate_brackets',
    'SentenceSummary', 'summarize', 'choice_moments', 'restore_summary',
    'ScoredChoice', 'Scorer', 'exact_batch_score', 'oracle_best',
    'ReviewCoordinator', 'ReviewResult', 'SubmissionRecord',
    'ReviewTimeout', 'NoSummaryError', 'DuplicateSummaryError',
)
