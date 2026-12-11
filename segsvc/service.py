"""汇总端: 联合复核、提交额度、定案判定与置信度更正后的再复核。

汇总端只读边身份、位置边界和推断结果, 让固定语法联合判断全部候选:
inside-outside 给出原边后验并回投所属端; 最佳优先搜索在正式候选提交
额度内交付已评分合法候选及其支持度, 同时给出全局可达支持度的上界;
只有证实没有会排在当前候选之前的切分才定案。初次复核与更正置信度后
的复核各有自己的提交额度; 更正后指出旧首选证实保留、被替换或仍待判定。
"""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .engine import (edge_posteriors, exact_index, free_grammar_maxima,
                     inside_outside, ranked_candidates)
from .workers import AggregationView

__all__ = ['AggregationService', 'Candidate', 'CorrectionReviewResult',
           'OldPreferredStatus', 'ReviewResult', 'Reviewer', 'ReviewerBrief',
           'SearchStats']

_ZERO = Fraction(0)
_ONE = Fraction(1)


@dataclass(frozen=True, slots=True)
class Candidate:
    """实际提交的完整切分: 原边身份序列、支持度与名次。"""
    edges: tuple
    support: float
    rank: int


@dataclass(frozen=True, slots=True)
class SearchStats:
    """候选搜索的预算消耗: 弹出次数、完整评分次数、前沿是否穷尽。"""
    pops: int
    completions: int
    exhausted: bool


@dataclass(frozen=True, slots=True)
class ReviewResult:
    """一次复核的交付: 后验、已提交候选及评分、可达上界、首选与定案。"""
    has_support: bool        # 整句是否存在合法解析
    total_support: float     # 全部完整切分的合法联合概率质量
    posteriors: object       # {边身份: 后验}; 无合法解析时为 None (无有效后验)
    submitted: tuple         # 实际提交的切分及评分 (不超过本次提交额度)
    reachable_bound: float   # 全局可达支持度的上界 (任何未提交切分)
    preferred: object        # 首选的原边身份序列; 无合法解析时为 None
    preferred_support: float
    finalized: bool          # 已证实没有会排在当前候选之前的切分
    quota: int               # 本次正式候选提交额度
    search: SearchStats


class OldPreferredStatus(Enum):
    """更正置信度后旧首选的判定。"""
    RETAINED = '证实保留'
    REPLACED = '被替换'
    UNDECIDED = '仍待判定'


@dataclass(frozen=True, slots=True)
class CorrectionReviewResult(ReviewResult):
    """更正后的复核: 附带旧首选及其当前支持度与判定。"""
    old_preferred: object
    old_preferred_support: object
    old_status: OldPreferredStatus


@dataclass(frozen=True, slots=True)
class ReviewerBrief:
    """复核人所见: 完整切分的首选及其是否定案。"""
    preferred: object
    finalized: bool


class Reviewer:
    """复核人: 只看完整切分的首选及其是否定案。"""

    def __init__(self):
        self.briefs = []

    def receive(self, brief):
        self.briefs.append(brief)

    @property
    def latest(self):
        return self.briefs[-1] if self.briefs else None


@dataclass(slots=True)
class _ExactReview:
    """一次复核的精确内部记录 (供更正后比较)。"""
    has_support: bool
    total: Fraction
    posteriors: object       # {边身份: Fraction} 或 None
    known: tuple             # ((身份序列, Fraction 支持度), ...) 已排名
    frontier_bound: Fraction
    pops: int
    completions: int
    exhausted: bool


def _check_budget(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f'expected a positive integer {name}')


class AggregationService:
    """汇总端: 只读边身份、位置边界和推断结果, 联合判断全部候选。"""

    def __init__(self, sentence_length, syntax, workers):
        if type(sentence_length) is not int or sentence_length < 1:
            raise ValueError('expected a positive integer sentence length')
        self._length = sentence_length
        self._syntax = syntax
        self._grammar = syntax.grammar
        self._views = tuple(worker if isinstance(worker, AggregationView)
                            else AggregationView(worker) for worker in workers)
        if not self._views:
            raise ValueError('expected at least one worker endpoint')
        spans = {}
        owners = {}
        for view in self._views:
            for descriptor in view.descriptors():
                edge_id = descriptor.edge_id
                if edge_id in spans:
                    raise ValueError(f'duplicate edge identity: {edge_id}')
                if not descriptor.end <= sentence_length:
                    raise ValueError(f'edge escapes the sentence: {edge_id}')
                spans[edge_id] = (descriptor.start, descriptor.end)
                owners[edge_id] = view
        self._spans = spans
        self._owners = owners
        out = [[] for _ in range(sentence_length)]
        for edge_id, (start, end) in spans.items():
            out[start].append((edge_id, end))
        self._out = tuple(tuple(sorted(bucket)) for bucket in out)
        self._reviewers = []
        self._last = None

    @property
    def sentence_length(self):
        return self._length

    def register_reviewer(self, reviewer):
        """登记复核人; 每次复核后其看到首选及是否定案。"""
        self._reviewers.append(reviewer)
        return reviewer

    # --- 复核入口 ---

    def review(self, submission_quota, *, pop_budget=50_000, completion_budget=2_000):
        """初次复核: 提交额度 submission_quota 为本轮正式候选额度。"""
        exact = self._run_review(submission_quota, pop_budget, completion_budget)
        self._last = exact
        result = _public_result(exact, submission_quota)
        self._notify(result)
        return result

    def correct_confidences(self, updates):
        """更正置信度: 按边身份路由到所属工作端。"""
        for edge_id, value in updates.items():
            self._owners[edge_id].apply_correction(edge_id, value)

    def review_after_correction(self, submission_quota, *,
                                pop_budget=50_000, completion_budget=2_000):
        """更正置信度后的复核: 有自己的提交额度, 并判定旧首选去向。"""
        old = self._last
        exact = self._run_review(submission_quota, pop_budget, completion_budget)
        self._last = exact
        old_preferred, old_support, status = self._compare(old, exact)
        result = _correction_result(exact, submission_quota, old_preferred,
                                    old_support, status)
        self._notify(result)
        return result

    # --- 内部: 联合推断 ---

    def _run_review(self, quota, pop_budget, completion_budget):
        if type(quota) is not int or quota < 0:
            raise ValueError('expected a nonnegative integer submission quota')
        _check_budget('pop_budget', pop_budget)
        _check_budget('completion_budget', completion_budget)
        grammar = self._grammar
        weights = {}
        for view in self._views:
            weights.update(view.inference_weights(grammar))
        terminal_spans = {}
        for edge_id, weight_map in weights.items():
            start, end = self._spans[edge_id]
            cell = terminal_spans.setdefault((start, end), {})
            for parent, weight in weight_map.items():
                cell[parent] = cell.get(parent, _ZERO) + weight
        index = exact_index(grammar)
        _beta, alpha, total = inside_outside(self._length, terminal_spans,
                                             index, grammar.start)
        if not total:
            # 无合法解析: 报告无支持, 无有效后验或首选
            return _ExactReview(False, _ZERO, None, (), _ZERO, 0, 0, True)
        posteriors = edge_posteriors(alpha, self._spans, weights, total)
        for view in self._views:  # 所属端看到原边后验
            view.receive_posteriors({edge_id: float(posteriors[edge_id])
                                     for edge_id, owner in self._owners.items()
                                     if owner is view})
        height_at = self._completion_heights()
        conf_cache = {}
        score_cache = {}

        def path_confidence(path):
            cached = conf_cache.get(path)
            if cached is None:
                cached = self._path_confidence(path)
                conf_cache[path] = cached
            return cached

        def path_score(path):
            cached = score_cache.get(path)
            if cached is None:
                cached = path_confidence(path) * self._path_mass(path)
                score_cache[path] = cached
            return cached

        outcome = ranked_candidates(self._length, self._out, height_at,
                                    path_confidence, path_score,
                                    quota, pop_budget, completion_budget)
        return _ExactReview(True, total, posteriors, outcome.known,
                            outcome.frontier_bound, outcome.pops,
                            outcome.completions, outcome.exhausted)

    def _completion_heights(self):
        """完成上界表 J(pos, t) 及 height_at 回调。

        按 (pos, t) 自句末回推: J(N, t) = G[t] (按词元数的语法因子上界),
        J(pos, t) 为各工作端回包的 置信度 × J(end, t+1) 逐格最大 — 完成
        置信度连乘与语法因子的联合最大, 是对给定语法因子下最紧的可行
        上界。词元数等于边数, 置信度留在各端, 汇总端只收推断结果。
        """
        maxima = free_grammar_maxima(self._grammar, self._length)
        table = [[_ZERO] * (self._length + 1) for _ in range(self._length + 1)]
        table[self._length] = list(maxima)
        for position in range(self._length - 1, -1, -1):
            row = table[position]
            for view in self._views:
                contribution = view.completion_bounds(position, table)
                for t in range(self._length):
                    candidate = contribution[t]
                    if candidate is not None and candidate > row[t]:
                        row[t] = candidate

        def height_at(position, tokens):
            return table[position][tokens]

        return height_at

    def _path_confidence(self, path):
        """路径置信度连乘: 各端只回推断结果 (本端边连乘)。"""
        by_owner = {}
        for edge_id in path:
            by_owner.setdefault(self._owners[edge_id], []).append(edge_id)
        product = _ONE
        for view in sorted(by_owner, key=lambda item: item.worker_id):
            product *= view.confidence_product(tuple(by_owner[view]))
        return product

    def _path_mass(self, path):
        """路径词序的原语法概率: 词元由各端直送句法入口装配。"""
        session = self._syntax.begin_session()
        by_owner = {}
        for edge_id in path:
            by_owner.setdefault(self._owners[edge_id], []).append(edge_id)
        for view in self._views:
            owned = by_owner.get(view)
            if owned:
                view.send_path_tokens(session, tuple(owned), self._syntax)
        return self._syntax.score_session(session)

    def _path_support(self, path):
        """一条完整切分在当前置信度下的精确支持度。"""
        return self._path_confidence(path) * self._path_mass(path)

    def _compare(self, old, new):
        """判定旧首选: 证实保留、被替换或仍待判定。"""
        if old is None or not old.known:
            return (None, None, OldPreferredStatus.RETAINED if not new.known
                    else OldPreferredStatus.REPLACED)
        old_preferred = old.known[0][0]
        old_support = self._path_support(old_preferred)
        for path, support in new.known:
            if path == old_preferred:
                continue
            if support > old_support or (support == old_support
                                         and path < old_preferred):
                return old_preferred, old_support, OldPreferredStatus.REPLACED
        if new.frontier_bound < old_support:
            return old_preferred, old_support, OldPreferredStatus.RETAINED
        return old_preferred, old_support, OldPreferredStatus.UNDECIDED

    def _notify(self, result):
        brief = ReviewerBrief(result.preferred, result.finalized)
        for reviewer in self._reviewers:
            reviewer.receive(brief)


def _public_result(exact, quota):
    if not exact.has_support:
        return ReviewResult(False, 0.0, None, (), 0.0, None, None, False,
                            quota, SearchStats(exact.pops, exact.completions,
                                               exact.exhausted))
    submitted = tuple(Candidate(path, float(support), rank + 1)
                      for rank, (path, support) in enumerate(exact.known[:quota]))
    bound = exact.frontier_bound
    rest = exact.known[quota:]
    if rest:
        bound = max(bound, rest[0][1])
    preferred = exact.known[0][0] if exact.known else None
    preferred_support = float(exact.known[0][1]) if exact.known else None
    finalized = bool(exact.known) and exact.frontier_bound < exact.known[0][1]
    return ReviewResult(True, float(exact.total),
                        {edge_id: float(posterior)
                         for edge_id, posterior in exact.posteriors.items()},
                        submitted, float(bound), preferred, preferred_support,
                        finalized, quota,
                        SearchStats(exact.pops, exact.completions, exact.exhausted))


def _correction_result(exact, quota, old_preferred, old_support, status):
    base = _public_result(exact, quota)
    return CorrectionReviewResult(
        has_support=base.has_support, total_support=base.total_support,
        posteriors=base.posteriors, submitted=base.submitted,
        reachable_bound=base.reachable_bound, preferred=base.preferred,
        preferred_support=base.preferred_support, finalized=base.finalized,
        quota=base.quota, search=base.search,
        old_preferred=old_preferred,
        old_preferred_support=None if old_support is None else float(old_support),
        old_status=status)
