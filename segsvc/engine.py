"""词图与固定语法的联合推断引擎。

在固定语法 (forestcount.Grammar) 的不可变索引上执行精确有理数
inside-outside: 词边 (i,j) 的终结符权重为 置信度 × 词元的终结符发射
概率, 根质量即全部完整切分的合法联合概率质量之和 (边置信度相互独立,
解析服从对应词序的原语法概率)。最佳优先搜索在提交额度受限时仍交付
已评分合法候选与全局可达支持度的上界。全部中间量使用 Fraction,
结果与工作端划分、回包次序无关。
"""
from bisect import insort
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from heapq import heappop, heappush

from forestcount.cells import spans

__all__ = ['ExactIndex', 'SearchOutcome', 'exact_index', 'inside_outside',
           'edge_posteriors', 'completion_heights', 'free_grammar_maxima',
           'ranked_candidates']

_ZERO = Fraction(0)
_ONE = Fraction(1)


@dataclass(frozen=True, slots=True)
class ExactIndex:
    """固定语法的精确索引: 终结符发射、二元规则与父规则表。"""
    lexical: object    # token -> ((parent, prob), ...), 按父符号排序
    binary: object     # (left, right) -> ((parent, prob), ...)
    by_parent: object  # parent -> ((left, right, prob), ...)


@lru_cache(maxsize=None)
def exact_index(grammar):
    """把固定语法编译为精确有理数索引 (按语法缓存)。"""
    lexical = {}
    for token, entries in grammar.indexed.lexical.items():
        merged = {}
        for rule, _log_weight in entries:
            prob = Fraction(rule.probability)
            merged[rule.parent] = merged.get(rule.parent, _ZERO) + prob
        lexical[token] = tuple(sorted(merged.items()))
    binary = {}
    for children, entries in grammar.indexed.binary.items():
        merged = {}
        for rule, _log_weight in entries:
            prob = Fraction(rule.probability)
            merged[rule.parent] = merged.get(rule.parent, _ZERO) + prob
        binary[children] = tuple(sorted(merged.items()))
    by_parent = {}
    for (left, right), rules in binary.items():
        for parent, prob in rules:
            by_parent.setdefault(parent, []).append((left, right, prob))
    by_parent = {parent: tuple(sorted(rows)) for parent, rows in by_parent.items()}
    return ExactIndex(lexical, binary, by_parent)


def inside_outside(length, terminal_spans, index, start):
    """精确 inside-outside。

    terminal_spans: {(i, j): {parent: weight}} — 落在该跨度上的全部词边
    终结符权重之和。返回 (beta, alpha, total): beta/alpha 按跨度组织为
    {(i, j): {符号: 质量}}; total 为全部完整切分的合法联合概率质量,
    为零表示整句无合法解析。
    """
    beta = {}
    binary = index.binary
    for i, j in spans(length):
        cell = {}
        terms = terminal_spans.get((i, j))
        if terms:
            for parent, weight in terms.items():
                cell[parent] = cell.get(parent, _ZERO) + weight
        for k in range(i + 1, j):
            left = beta.get((i, k))
            right = beta.get((k, j))
            if left is None or right is None:
                continue
            for left_sym, left_mass in left.items():
                for right_sym, right_mass in right.items():
                    rules = binary.get((left_sym, right_sym))
                    if rules is None:
                        continue
                    base = left_mass * right_mass
                    for parent, prob in rules:
                        cell[parent] = cell.get(parent, _ZERO) + prob * base
        if cell:
            beta[i, j] = cell
    total = beta.get((0, length), {}).get(start, _ZERO)
    alpha = {}
    if total:
        alpha[0, length] = {start: _ONE}
        for i, j in spans(length, reverse=True):
            contexts = alpha.get((i, j))
            if not contexts:
                continue
            for parent, context in contexts.items():
                for left_sym, right_sym, prob in index.by_parent.get(parent, ()):
                    for k in range(i + 1, j):
                        left = beta.get((i, k))
                        right = beta.get((k, j))
                        if left is None or right is None:
                            continue
                        left_mass = left.get(left_sym)
                        right_mass = right.get(right_sym)
                        if left_mass is None or right_mass is None:
                            continue
                        outer = context * prob
                        left_cell = alpha.setdefault((i, k), {})
                        left_cell[left_sym] = left_cell.get(left_sym, _ZERO) \
                            + outer * right_mass
                        right_cell = alpha.setdefault((k, j), {})
                        right_cell[right_sym] = right_cell.get(right_sym, _ZERO) \
                            + outer * left_mass
    return beta, alpha, total


def edge_posteriors(alpha, edge_spans, weights, total):
    """原边后验: 在整句存在合法解析的条件下该边出现的概率。

    weights: {边身份: {父符号: 置信度 × 发射概率}}; total 为合法联合质量。
    """
    posteriors = {}
    for edge_id, weight_map in weights.items():
        i, j = edge_spans[edge_id]
        contexts = alpha.get((i, j))
        mass = _ZERO
        if contexts:
            for parent, weight in weight_map.items():
                context = contexts.get(parent)
                if context:
                    mass += context * weight
        posteriors[edge_id] = mass / total
    return posteriors


def completion_heights(length, edges, maxima):
    """J(pos, t): 已消耗 t 个词元的路径从 pos 完成切分的支持度上界。

    在词图 DAG 上按 (pos, t) 递推: J(N, t) = G[t], J(pos, t) 为所有出边
    置信度 × J(end, t+1) 的最大值 — 即 完成置信度连乘 × 完成后词序质量
    上界 的联合最大, 是对给定按词元数语法因子下最紧的可行上界 (纯函数
    参考实现; 分布式实现中各工作端按位置回包、汇总端取最大, 两者必须
    一致)。edges: (start, end, confidence) 序列; maxima: 按词元数的语法
    因子上界 (见 free_grammar_maxima)。
    """
    table = [[_ZERO] * (length + 1) for _ in range(length + 1)]
    table[length] = [maxima[t] if t < len(maxima) else _ZERO
                     for t in range(length + 1)]
    out = [[] for _ in range(length)]
    for start, end, confidence in edges:
        out[start].append((end, confidence))
    for pos in range(length - 1, -1, -1):
        row = table[pos]
        for t in range(length):
            best = _ZERO
            for end, confidence in out[pos]:
                tail = table[end][t + 1]
                if tail:
                    candidate = confidence * tail
                    if candidate > best:
                        best = candidate
            row[t] = best
    return table


@lru_cache(maxsize=None)
def free_grammar_maxima(grammar, length):
    """任意长度不超过 length 的词序的原语法概率上界 (按词元数)。

    返回长度为 length + 1 的元组: 下标 t 为任意 t 词元词序的原语法概率
    (全部解析之和) 的上界, 下标 0 恒为零。词元位置取所有词元中的最大
    发射概率, 规则与切分按 inside 求和 — 由归纳法可知它不小于任何同长
    词序的串概率, 因而是可行的完成上界语法因子 (单棵解析的 Viterbi 最大
    值不具备该性质, 不能用作上界)。完整切分的词元数等于其边数, 上界按
    词元数而非句子位置数取得。
    """
    index = exact_index(grammar)
    top = {}
    for token, emissions in index.lexical.items():
        for parent, prob in emissions:
            if prob > top.get(parent, _ZERO):
                top[parent] = prob
    widths = [dict() for _ in range(length + 1)]
    widths[1] = dict(top)
    for width in range(2, length + 1):
        cell = {}
        for (left, right), rules in index.binary.items():
            for k in range(1, width):
                left_best = widths[k].get(left)
                right_best = widths[width - k].get(right)
                if not left_best or not right_best:
                    continue
                base = left_best * right_best
                for parent, prob in rules:
                    cell[parent] = cell.get(parent, _ZERO) + prob * base
        widths[width] = cell
    return tuple(widths[w].get(grammar.start, _ZERO) for w in range(length + 1))


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """最佳优先搜索产物: 已评分合法候选、残余边界与预算消耗。"""
    known: tuple             # ((原边身份序列, 支持度), ...), 按 (-支持度, 身份序列) 排名
    frontier_bound: Fraction  # 未展开前沿的支持度上界 (穷尽时为零)
    pops: int
    completions: int
    exhausted: bool


def ranked_candidates(length, out_edges, height_at, path_confidence, path_score,
                      quota, pop_budget, completion_budget):
    """按支持度上界最佳优先枚举完整切分。

    out_edges[i]: 从位置 i 出发的 (边身份, 终点) 序列, 按边身份排序。
    height_at(position, tokens): 已消耗 tokens 个词元的路径从 position
    完成任意切分的支持度上界 (已含按词元数取得的语法因子)。
    path_confidence(path) 返回路径置信度连乘, path_score(path) 返回完整
    切分的精确支持度 (非法切分为零)。候选按 (-支持度, 原边身份序列) 排名,
    正支持度并列时取身份序列字典序最小者。搜索在证明前 target 名或预算
    耗尽时停止; 残余前沿上界对所有未评分切分仍然有效。
    """
    target = max(1, quota)
    known = []
    heap = []
    for edge_id, end in out_edges[0]:
        path = (edge_id,)
        bound = path_confidence(path) * height_at(end, 1)
        if bound:
            heappush(heap, (-bound, path, end))
    pops = 0
    completions = 0
    while heap:
        frontier = -heap[0][0]
        if len(known) >= target and frontier < known[target - 1][1]:
            break
        if pops >= pop_budget or completions >= completion_budget:
            break
        _neg_bound, path, end = heappop(heap)
        pops += 1
        if end == length:
            completions += 1
            support = path_score(path)
            if support > _ZERO:
                insort(known, (path, support), key=lambda item: (-item[1], item[0]))
            continue
        for edge_id, nxt in out_edges[end]:
            new_path = path + (edge_id,)
            bound = path_confidence(new_path) * height_at(nxt, len(new_path))
            if bound:
                heappush(heap, (-bound, new_path, nxt))
    frontier = -heap[0][0] if heap else _ZERO
    return SearchOutcome(tuple(known), frontier, pops, completions, not heap)
