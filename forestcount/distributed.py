"""Alias module for :mod:`forestcount.federated`.

Kept so callers that describe the feature as *distributed* training can import
the same objects without a second implementation.
"""
from .federated import (FederatedGrammar, FederatedIteration, FederatedReading,
                        FederatedStatistics, FederatedTraining, Federation,
                        RuleShape, RuleShard, ShardProposal, ShardRound, ShardSummary,
                        federated_parse, federated_reestimate,
                        federated_structural_expectation, make_shards, split_grammar,
                        train_distributed, train_federated, train_structural_federated)

__all__ = (
    'RuleShape', 'RuleShard', 'ShardProposal', 'ShardRound', 'ShardSummary',
    'FederatedGrammar', 'Federation', 'FederatedReading', 'FederatedStatistics',
    'FederatedIteration', 'FederatedTraining', 'federated_parse',
    'federated_structural_expectation', 'federated_reestimate', 'train_federated',
    'train_structural_federated', 'train_distributed', 'split_grammar', 'make_shards',
)
