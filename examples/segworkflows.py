"""分词候选联合复核的可复现示例。

在固定语法上联合判断分布在各工作端的带权候选词边: 原边后验、首选与
定案、提交额度与可达上界、置信度更正后的再复核, 以及换工作端或回包
次序后的定案一致性。每个场景自检并返回可核对结果。
"""
from fractions import Fraction
from math import isclose

from forestcount import Grammar, Rule
from segsvc import (AggregationService, OldPreferredStatus, Reviewer,
                    SyntaxService, WorkerEndpoint)

__all__ = ['SEG_WORKFLOWS', 'grammar', 'chain_grammar']


def grammar():
    """固定语法: 与现有确定词序入口共用。"""
    return Grammar('S', (
        Rule('S:NP+VP', 'S', ('NP', 'VP'), 0.75),
        Rule('S:NP+V', 'S', ('NP', 'V'), 0.25),
        Rule('VP:V+NP', 'VP', ('V', 'NP'), 1.0),
        Rule('NP:猫', 'NP', ('猫',), 0.5),
        Rule('NP:狗', 'NP', ('狗',), 0.5),
        Rule('V:追', 'V', ('追',), 0.6),
        Rule('V:吃', 'V', ('吃',), 0.4),
    ))


def chain_grammar():
    """链式语法: 任意长度 ≥3 的词序可解析, 词序质量按位置分解。"""
    return Grammar('S', (
        Rule('S:W+T', 'S', ('W', 'T'), 0.5),
        Rule('S:W+S', 'S', ('W', 'S'), 0.5),
        Rule('T:W+T', 'T', ('W', 'T'), 0.25),
        Rule('T:W+W', 'T', ('W', 'W'), 0.75),
        Rule('W:猫', 'W', ('猫',), 0.5),
        Rule('W:狗', 'W', ('狗',), 0.5),
    ))


def _demo_service():
    """猫/追/狗 三位置词图: 同跨度同词元的边仍有不同身份与置信度。"""
    syntax = SyntaxService(grammar())
    w1, w2 = WorkerEndpoint('w1'), WorkerEndpoint('w2')
    w1.add_edge('e1', 0, 1, '猫', 0.9)
    w1.add_edge('e5', 0, 1, '猫', 0.4)
    w2.add_edge('e2', 1, 2, '追', 0.8)
    w2.add_edge('e6', 1, 2, '吃', 0.3)
    w1.add_edge('e3', 2, 3, '狗', 0.7)
    w2.add_edge('e7', 2, 3, '狗', 0.6)
    return AggregationService(3, syntax, (w1, w2)), (w1, w2)


def _masses():
    pg_zhui = Fraction(3, 4) * Fraction(1, 2) * 1 * Fraction(0.6) * Fraction(1, 2)
    pg_chi = Fraction(3, 4) * Fraction(1, 2) * 1 * Fraction(0.4) * Fraction(1, 2)
    return pg_zhui, pg_chi


def joint_review():
    """联合判断候选: 后验、支持度与首选均可闭式核对。"""
    service, (w1, w2) = _demo_service()
    reviewer = service.register_reviewer(Reviewer())
    result = service.review(4)
    pg_zhui, pg_chi = _masses()
    total = (Fraction(0.9) + Fraction(0.4)) * (Fraction(0.7) + Fraction(0.6)) * \
        (Fraction(0.8) * pg_zhui + Fraction(0.3) * pg_chi)
    assert result.has_support and float(total) == result.total_support
    assert result.posteriors['e1'] == float(Fraction(0.9) / Fraction(1.3))
    assert result.posteriors['e2'] == float(
        Fraction(0.8) * pg_zhui / (Fraction(0.8) * pg_zhui + Fraction(0.3) * pg_chi))
    assert result.preferred == ('e1', 'e2', 'e3') and result.finalized
    assert result.preferred_support == float(Fraction(0.9) * Fraction(0.8)
                                             * Fraction(0.7) * pg_zhui)
    assert [row.rank for row in result.submitted] == [1, 2, 3, 4]
    assert w1.posterior_of('e1') == result.posteriors['e1']
    assert w2.posterior_of('e6') == result.posteriors['e6']
    assert reviewer.latest.preferred == result.preferred and reviewer.latest.finalized
    return result.total_support, result.preferred, result.reachable_bound


def deterministic_entry():
    """现有句法入口仍处理确定词序, 单路径词图退化为该入口。"""
    syntax = SyntaxService(grammar())
    prob = syntax.parse_probability(('猫', '追', '狗'))
    pg_zhui, _ = _masses()
    assert isclose(prob, float(pg_zhui), rel_tol=1e-12)
    worker = WorkerEndpoint('w1')
    worker.add_edge('e1', 0, 1, '猫', 1.0)
    worker.add_edge('e2', 1, 2, '追', 1.0)
    worker.add_edge('e3', 2, 3, '狗', 1.0)
    result = AggregationService(3, syntax, (worker,)).review(1)
    assert result.preferred == ('e1', 'e2', 'e3') and result.finalized
    assert result.total_support == float(pg_zhui)
    return prob, result.total_support


def identity_tiebreak():
    """同边界同词元同置信度的边身份不同: 并列时取身份序列字典序最小。"""
    worker = WorkerEndpoint('w1')
    worker.add_edge('b1', 0, 1, '猫', 0.5)
    worker.add_edge('a1', 0, 1, '猫', 0.5)
    worker.add_edge('e2', 1, 2, '追', 0.8)
    worker.add_edge('e3', 2, 3, '狗', 0.7)
    result = AggregationService(3, SyntaxService(grammar()), (worker,)).review(4)
    assert result.preferred == ('a1', 'e2', 'e3')
    assert result.submitted[0].support == result.submitted[1].support
    assert result.posteriors['a1'] == result.posteriors['b1'] == 0.5
    return result.preferred, result.submitted[0].support


def no_parse():
    """无合法解析: 报告无支持, 无有效后验或首选。"""
    worker = WorkerEndpoint('w1')
    worker.add_edge('e1', 0, 1, '猫', 0.9)
    worker.add_edge('e2', 1, 2, '未知词', 0.9)
    result = AggregationService(2, SyntaxService(grammar()), (worker,)).review(3)
    assert not result.has_support and result.posteriors is None
    assert result.preferred is None and not result.finalized
    assert result.submitted == () and worker.posteriors == {}
    return result.has_support, result.total_support


def quota_and_bound():
    """额度有限: 交付后验、已评分候选支持度与全局可达上界, 证实才定案。"""
    syntax = SyntaxService(grammar())
    worker = WorkerEndpoint('w1')
    worker.add_edge('a1', 0, 1, '猫', 0.9)
    worker.add_edge('a2', 0, 1, '猫', 0.4)
    worker.add_edge('b1', 1, 2, '追', 0.8)
    worker.add_edge('b2', 1, 2, '追', 0.5)
    worker.add_edge('b3', 1, 2, '吃', 0.6)
    service = AggregationService(2, syntax, (worker,))
    result = service.review(2)
    assert len(result.submitted) == 2 and result.quota == 2
    pg_mao_zhui = Fraction(1, 4) * Fraction(1, 2) * Fraction(0.6)
    pg_mao_chi = Fraction(1, 4) * Fraction(1, 2) * Fraction(0.4)
    third = Fraction(0.9) * Fraction(0.6) * pg_mao_chi
    assert result.submitted[0].support == float(Fraction(0.9) * Fraction(0.8) * pg_mao_zhui)
    assert result.reachable_bound == float(third) and result.finalized
    limited = service.review(2, pop_budget=1)
    assert not limited.finalized and limited.preferred is None
    assert limited.posteriors is not None and limited.reachable_bound > 0
    return result.reachable_bound, limited.finalized


def huge_lattice():
    """完整切分数 (2^30) 远超提交额度: 仍交付可信后验、可用候选及上界。"""
    syntax = SyntaxService(chain_grammar())
    worker = WorkerEndpoint('w1')
    for i in range(30):
        worker.add_edge(f'c{i}', i, i + 1, '猫', 0.6)
        worker.add_edge(f'g{i}', i, i + 1, '狗', 0.55)
    result = AggregationService(30, syntax, (worker,)).review(3)
    expected = 0.6 / 1.15
    assert all(isclose(result.posteriors[f'c{i}'], expected, rel_tol=1e-12)
               for i in range(30))
    assert result.preferred == tuple(f'c{i}' for i in range(30)) and result.finalized
    assert len(result.submitted) == 3 and result.reachable_bound > 0
    return result.preferred[:3], result.search


def correction_review():
    """更正置信度后再复核: 旧首选证实保留、被替换或仍待判定。"""
    service, _ = _demo_service()
    first = service.review(4)
    assert first.preferred == ('e1', 'e2', 'e3')
    service.correct_confidences({'e7': 0.65})
    retained = service.review_after_correction(4)
    assert retained.old_status is OldPreferredStatus.RETAINED
    assert retained.preferred == first.preferred
    service.correct_confidences({'e2': 0.3, 'e6': 0.95})
    replaced = service.review_after_correction(4)
    assert replaced.old_status is OldPreferredStatus.REPLACED
    assert replaced.preferred == ('e1', 'e6', 'e3') and replaced.finalized
    service.correct_confidences({'e2': 0.85})
    undecided = service.review_after_correction(4, pop_budget=3)
    assert undecided.old_status is OldPreferredStatus.UNDECIDED
    assert not undecided.finalized
    return (retained.old_status.value, replaced.old_status.value,
            undecided.old_status.value)


def consistent_finalization():
    """换工作端或回包次序后, 定案结果一致。"""
    edges = (('e1', 0, 1, '猫', 0.9), ('e5', 0, 1, '猫', 0.4),
             ('e2', 1, 2, '追', 0.8), ('e6', 1, 2, '吃', 0.3),
             ('e3', 2, 3, '狗', 0.7), ('e7', 2, 3, '狗', 0.6),
             ('e8', 0, 2, '猫', 0.2), ('e9', 1, 3, '追', 0.1))
    layouts = ((('w1', edges[:4]), ('w2', edges[4:])),
               (('w1', edges[::2]), ('w2', edges[1::2])),
               (('w3', edges[5:]), ('w1', edges[:3]), ('w2', edges[3:5])),
               (('w2', edges[2:6]), ('w1', edges[:2]), ('w3', edges[6:])))
    results = []
    for layout in layouts:
        workers = []
        for worker_id, owned in layout:
            worker = WorkerEndpoint(worker_id)
            for edge_id, start, end, token, confidence in owned:
                worker.add_edge(edge_id, start, end, token, confidence)
            workers.append(worker)
        service = AggregationService(3, SyntaxService(grammar()), workers)
        results.append(service.review(4))
    assert all(result == results[0] for result in results)
    assert results[0].finalized
    return results[0].preferred, results[0].total_support


SEG_WORKFLOWS = (joint_review, deterministic_entry, identity_tiebreak, no_parse,
                 quota_and_bound, huge_lattice, correction_review,
                 consistent_finalization)


def main():
    from argparse import ArgumentParser
    choices = {workflow.__name__.replace('_', '-'): workflow for workflow in SEG_WORKFLOWS}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=(*choices, 'all'), default='all', nargs='?')
    selected = parser.parse_args().workflow
    cases = choices if selected == 'all' else {selected: choices[selected]}
    for label, run in cases.items():
        print(label, run())


if __name__ == '__main__':
    main()
