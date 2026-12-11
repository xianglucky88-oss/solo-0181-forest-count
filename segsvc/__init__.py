"""分词候选联合复核服务。

在固定语法 (forestcount.Grammar) 之上联合判断分布在各工作端的带权
候选词边: 原边后验、首选切分与定案、提交额度与可达上界、置信度更正
后的再复核。现有确定词序入口由 SyntaxService.parse_probability 保留。
"""
from .edges import EdgeDescriptor, EdgeRecord, to_fraction
from .engine import (SearchOutcome, completion_heights, edge_posteriors,
                     exact_index, free_grammar_maxima, inside_outside,
                     ranked_candidates)
from .service import (AggregationService, Candidate, CorrectionReviewResult,
                      OldPreferredStatus, ReviewResult, Reviewer, ReviewerBrief,
                      SearchStats)
from .syntax import SyntaxService
from .workers import AggregationView, WorkerEndpoint

__all__ = ['AggregationService', 'AggregationView', 'Candidate',
           'CorrectionReviewResult', 'EdgeDescriptor', 'EdgeRecord',
           'OldPreferredStatus', 'ReviewResult', 'Reviewer', 'ReviewerBrief',
           'SearchOutcome', 'SearchStats', 'SyntaxService', 'WorkerEndpoint',
           'completion_heights', 'edge_posteriors', 'exact_index',
           'free_grammar_maxima', 'inside_outside', 'ranked_candidates',
           'to_fraction']
