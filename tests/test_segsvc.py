"""segsvc 联合复核服务的单元测试。

用暴力枚举作参照, 核对原边后验与支持度的精确性 (相对误差要求 1e-9,
此处直接验证浮点转换后的精确相等)、并列字典序、无解析报告、提交额度
与可达上界、定案证明、更正后判定、换端/换序一致性及数据流约束。
"""
import random
import unittest
from fractions import Fraction

from forestcount import Grammar, Rule
from segsvc import (AggregationService, AggregationView, OldPreferredStatus,
                    Reviewer, SyntaxService, WorkerEndpoint, completion_heights,
                    free_grammar_maxima)


def grammar():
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
    return Grammar('S', (
        Rule('S:W+T', 'S', ('W', 'T'), 0.5),
        Rule('S:W+S', 'S', ('W', 'S'), 0.5),
        Rule('T:W+T', 'T', ('W', 'T'), 0.25),
        Rule('T:W+W', 'T', ('W', 'W'), 0.75),
        Rule('W:猫', 'W', ('猫',), 0.5),
        Rule('W:狗', 'W', ('狗',), 0.5),
    ))


def brute_force(length, edges, syntax):
    """暴力枚举全部完整切分: (总质量, 后验, 排名)。edges: id -> (i, j, token, conf)。"""
    out = [[] for _ in range(length)]
    for edge_id, (start, end, _token, _conf) in edges.items():
        out[start].append((edge_id, end))
    ranked = []

    def visit(position, path, confidence):
        if position == length:
            tokens = tuple(edges[edge][2] for edge in path)
            support = confidence * syntax.sentence_mass(tokens)
            if support > 0:
                ranked.append((tuple(path), support))
            return
        for edge_id, end in out[position]:
            path.append(edge_id)
            visit(end, path, confidence * edges[edge_id][3])
            path.pop()

    visit(0, [], Fraction(1))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    total = sum((support for _, support in ranked), Fraction(0))
    posteriors = None
    if total:
        posteriors = {edge_id: sum((support for path, support in ranked
                                    if edge_id in path), Fraction(0)) / total
                      for edge_id in edges}
    return total, posteriors, ranked


def random_lattice(rng, length, tokens, density=0.55):
    edges = {}
    counter = [0]

    def add(start, end, token, confidence):
        counter[0] += 1
        edges[f'e{counter[0]}'] = (start, end, token, confidence)

    for start in range(length):
        for end in range(start + 1, min(length, start + 3) + 1):
            for token in tokens:
                if rng.random() < density:
                    add(start, end, token, Fraction(rng.choice((3, 5, 7, 9)), 10))
    # 保证至少一条完整路径
    for i in range(length):
        add(i, i + 1, rng.choice(tokens), Fraction(rng.choice((5, 7, 9)), 10))
    count = [0] * (length + 1)
    count[0] = 1
    for i in range(length):
        for edge_id, (start, end, _t, _c) in edges.items():
            if start == i:
                count[end] += count[i]
    if count[length] > 4000:
        return random_lattice(rng, length, tokens, density * 0.8)
    return edges


def make_service(length, edges, syntax, layouts):
    workers = [WorkerEndpoint(f'w{i}') for i in range(len(layouts))]
    for edge_id, (start, end, token, confidence) in edges.items():
        slot = layouts[_stable_slot(edge_id) % len(layouts)]
        workers[slot].add_edge(edge_id, start, end, token, confidence)
    return AggregationService(length, syntax, workers), workers


def _stable_slot(edge_id):
    return int.from_bytes(edge_id.encode('utf-8'), 'little')


class EngineTest(unittest.TestCase):
    def test_inside_outside_matches_brute_force(self):
        rng = random.Random(20261211)
        syntax = SyntaxService(grammar())
        for _ in range(30):
            length = rng.randint(2, 5)
            edges = random_lattice(rng, length, ('猫', '狗', '追', '吃', '未知'))
            service, _workers = make_service(length, edges, syntax, (0, 0, 1))
            result = service.review(64)
            total, posteriors, ranked = brute_force(length, edges, syntax)
            if not total:
                self.assertFalse(result.has_support)
                self.assertIsNone(result.posteriors)
                continue
            self.assertTrue(result.has_support)
            self.assertEqual(float(total), result.total_support)
            for edge_id in edges:
                self.assertEqual(float(posteriors[edge_id]),
                                 result.posteriors[edge_id], edge_id)
            top = ranked[0]
            self.assertEqual(top[0], result.preferred)
            self.assertEqual(float(top[1]), result.preferred_support)
            for row, (path, support) in zip(result.submitted, ranked):
                self.assertEqual(path, row.edges)
                self.assertEqual(float(support), row.support)
            # 全局可达上界必须覆盖任何未提交候选的真实支持度
            if len(ranked) > 64:
                self.assertGreaterEqual(result.reachable_bound,
                                        float(ranked[64][1]))
            else:
                self.assertEqual(result.reachable_bound, 0.0)
                self.assertTrue(result.finalized)

    def test_sentence_mass_matches_existing_entry(self):
        rng = random.Random(7)
        syntax = SyntaxService(grammar())
        tokens = ('猫', '狗', '追', '吃')
        for _ in range(40):
            sequence = tuple(rng.choice(tokens) for _ in range(rng.randint(1, 5)))
            exact = syntax.sentence_mass(sequence)
            prob = syntax.parse_probability(sequence)
            if exact:
                self.assertLessEqual(abs(prob - float(exact)) / float(exact), 1e-9)
            else:
                self.assertEqual(prob, 0.0)

    def test_completion_heights_match_distributed(self):
        rng = random.Random(3)
        length = 6
        edges = random_lattice(rng, length, ('猫', '狗'))
        syntax = SyntaxService(grammar())
        maxima = free_grammar_maxima(syntax.grammar, length)
        reference = completion_heights(
            length, [(s, e, c) for s, e, _t, c in edges.values()], maxima)
        workers = [WorkerEndpoint('a'), WorkerEndpoint('b')]
        for edge_id, (start, end, token, confidence) in edges.items():
            workers[_stable_slot(edge_id) % 2].add_edge(edge_id, start, end,
                                                        token, confidence)
        table = [[Fraction(0)] * (length + 1) for _ in range(length + 1)]
        table[length] = list(maxima)
        for position in range(length - 1, -1, -1):
            row = table[position]
            for worker in workers:
                contribution = worker.completion_bounds(position, table)
                for t in range(length):
                    candidate = contribution[t]
                    if candidate is not None and candidate > row[t]:
                        row[t] = candidate
        self.assertEqual(tuple(tuple(r) for r in reference),
                         tuple(tuple(r) for r in table))


class ServiceTest(unittest.TestCase):
    def demo(self):
        syntax = SyntaxService(grammar())
        w1, w2 = WorkerEndpoint('w1'), WorkerEndpoint('w2')
        w1.add_edge('e1', 0, 1, '猫', 0.9)
        w1.add_edge('e5', 0, 1, '猫', 0.4)
        w2.add_edge('e2', 1, 2, '追', 0.8)
        w2.add_edge('e6', 1, 2, '吃', 0.3)
        w1.add_edge('e3', 2, 3, '狗', 0.7)
        w2.add_edge('e7', 2, 3, '狗', 0.6)
        return AggregationService(3, syntax, (w1, w2)), (w1, w2)

    def test_validation(self):
        worker = WorkerEndpoint('w1')
        with self.assertRaises(ValueError):
            worker.add_edge('x', 0, 1, '猫', 0.0)
        with self.assertRaises(ValueError):
            worker.add_edge('x', 0, 1, '猫', 1.5)
        with self.assertRaises(ValueError):
            worker.add_edge('x', 1, 1, '猫', 0.5)
        with self.assertRaises(ValueError):
            worker.add_edge('x', 0, 1, '', 0.5)
        worker.add_edge('x', 0, 1, '猫', 0.5)
        with self.assertRaises(ValueError):
            worker.add_edge('x', 0, 1, '猫', 0.5)
        service, _ = self.demo()
        with self.assertRaises(KeyError):
            service.correct_confidences({'nope': 0.5})
        with self.assertRaises(ValueError):
            service.review(-1)

    def test_tie_break_lexicographic(self):
        worker = WorkerEndpoint('w1')
        worker.add_edge('zz', 0, 1, '猫', 0.5)
        worker.add_edge('aa', 0, 1, '猫', 0.5)
        worker.add_edge('m2', 1, 2, '追', 0.8)
        worker.add_edge('m3', 2, 3, '狗', 0.7)
        result = AggregationService(3, SyntaxService(grammar()), (worker,)).review(8)
        self.assertEqual(result.preferred, ('aa', 'm2', 'm3'))
        self.assertEqual(result.submitted[0].support, result.submitted[1].support)
        self.assertLess(result.submitted[0].edges, result.submitted[1].edges)

    def test_no_parse_reports_no_support(self):
        worker = WorkerEndpoint('w1')
        worker.add_edge('e1', 0, 1, '猫', 0.9)
        worker.add_edge('e2', 1, 2, '未知词', 0.9)
        result = AggregationService(2, SyntaxService(grammar()), (worker,)).review(4)
        self.assertFalse(result.has_support)
        self.assertIsNone(result.posteriors)
        self.assertIsNone(result.preferred)
        self.assertFalse(result.finalized)
        self.assertEqual(result.submitted, ())
        self.assertEqual(worker.posteriors, {})

    def test_quota_bound_and_finalization(self):
        syntax = SyntaxService(grammar())
        worker = WorkerEndpoint('w1')
        worker.add_edge('a1', 0, 1, '猫', 0.9)
        worker.add_edge('a2', 0, 1, '猫', 0.4)
        worker.add_edge('b1', 1, 2, '追', 0.8)
        worker.add_edge('b2', 1, 2, '追', 0.5)
        worker.add_edge('b3', 1, 2, '吃', 0.6)
        service = AggregationService(2, syntax, (worker,))
        edges = {'a1': (0, 1, '猫', Fraction(0.9)), 'a2': (0, 1, '猫', Fraction(0.4)),
                 'b1': (1, 2, '追', Fraction(0.8)), 'b2': (1, 2, '追', Fraction(0.5)),
                 'b3': (1, 2, '吃', Fraction(0.6))}
        _total, _post, ranked = brute_force(2, edges, syntax)
        result = service.review(2)
        self.assertEqual(len(result.submitted), 2)
        self.assertEqual(float(ranked[2][1]), result.reachable_bound)
        self.assertTrue(result.finalized)
        limited = service.review(2, pop_budget=1)
        self.assertFalse(limited.finalized)
        self.assertIsNotNone(limited.posteriors)
        self.assertGreaterEqual(limited.reachable_bound, float(ranked[0][1]))

    def test_huge_lattice_still_delivers(self):
        syntax = SyntaxService(chain_grammar())
        worker = WorkerEndpoint('w1')
        for i in range(30):
            worker.add_edge(f'c{i}', i, i + 1, '猫', 0.6)
            worker.add_edge(f'g{i}', i, i + 1, '狗', 0.55)
        result = AggregationService(30, syntax, (worker,)).review(3)
        self.assertTrue(result.finalized)
        self.assertEqual(result.preferred, tuple(f'c{i}' for i in range(30)))
        self.assertEqual(len(result.submitted), 3)
        expected = 0.6 / 1.15
        for i in range(30):
            self.assertAlmostEqual(result.posteriors[f'c{i}'], expected, delta=1e-12)
        # 串概率为全部解析之和: 上界必须覆盖未提交的第 4 名 (2^30 条切分中)
        string_mass = syntax.sentence_mass(('猫',) * 30)
        fourth = Fraction(0.55) * Fraction(0.6) ** 29 * string_mass
        self.assertGreaterEqual(result.reachable_bound, float(fourth))
        self.assertEqual(result.submitted[0].support,
                         float(Fraction(0.6) ** 30 * string_mass))

    def test_correction_statuses(self):
        service, _workers = self.demo()
        first = service.review(4)
        service.correct_confidences({'e7': 0.65})
        retained = service.review_after_correction(4)
        self.assertIs(retained.old_status, OldPreferredStatus.RETAINED)
        self.assertEqual(retained.old_preferred, first.preferred)
        service.correct_confidences({'e2': 0.3, 'e6': 0.95})
        replaced = service.review_after_correction(4)
        self.assertIs(replaced.old_status, OldPreferredStatus.REPLACED)
        self.assertEqual(replaced.preferred, ('e1', 'e6', 'e3'))
        service.correct_confidences({'e2': 0.85})
        undecided = service.review_after_correction(4, pop_budget=3)
        self.assertIs(undecided.old_status, OldPreferredStatus.UNDECIDED)
        self.assertFalse(undecided.finalized)

    def test_correction_support_recomputed(self):
        service, _workers = self.demo()
        first = service.review(4)
        service.correct_confidences({'e2': 0.4})
        result = service.review_after_correction(4)
        syntax = SyntaxService(grammar())
        support = (Fraction(0.9) * Fraction(0.4) * Fraction(0.7)
                   * syntax.sentence_mass(('猫', '追', '狗')))
        self.assertEqual(float(support), result.old_preferred_support)
        self.assertEqual(result.old_preferred, first.preferred)

    def test_consistency_across_workers_and_orders(self):
        rng = random.Random(99)
        syntax = SyntaxService(grammar())
        edges = random_lattice(rng, 4, ('猫', '狗', '追', '吃'))
        results = []
        for trial in range(6):
            order = list(edges.items())
            rng.shuffle(order)
            count = rng.randint(1, 4)
            workers = [WorkerEndpoint(f'w{i}') for i in range(count)]
            for edge_id, (start, end, token, confidence) in order:
                workers[rng.randrange(count)].add_edge(edge_id, start, end,
                                                       token, confidence)
            rng.shuffle(workers)
            service = AggregationService(4, SyntaxService(grammar()), workers)
            results.append(service.review(5))
        for result in results[1:]:
            self.assertEqual(results[0], result)
        self.assertTrue(results[0].finalized)

    def test_dataflow_restrictions(self):
        worker = WorkerEndpoint('w1')
        worker.add_edge('e1', 0, 1, '猫', 0.9)
        view = AggregationView(worker)
        allowed = {'worker_id', 'descriptors', 'inference_weights',
                   'confidence_product', 'completion_bounds', 'send_path_tokens',
                   'receive_posteriors', 'apply_correction'}
        public = {name for name in dir(view) if not name.startswith('_')}
        self.assertLessEqual(public, allowed)
        descriptor = view.descriptors()[0]
        self.assertFalse(hasattr(descriptor, 'token'))
        self.assertFalse(hasattr(descriptor, 'confidence'))
        service, _ = self.demo()
        self.assertTrue(all(isinstance(item, AggregationView)
                            for item in service._views))

    def test_single_position_sentence(self):
        worker = WorkerEndpoint('w1')
        worker.add_edge('x', 0, 1, '猫', 0.8)
        worker.add_edge('y', 0, 1, '狗', 0.6)
        syntax = SyntaxService(chain_grammar())
        # 链式语法不派生单词元词序: 无合法解析
        result = AggregationService(1, syntax, (worker,)).review(2)
        self.assertFalse(result.has_support)
        grammar2 = Grammar('S', (Rule('S:W+T', 'S', ('W', 'T'), 1.0),
                                 Rule('T:W+W', 'T', ('W', 'W'), 1.0),
                                 Rule('W:猫', 'W', ('猫',), 0.5),
                                 Rule('W:狗', 'W', ('狗',), 0.5)))
        worker2 = WorkerEndpoint('w2')
        worker2.add_edge('x', 0, 1, '猫', 0.8)
        worker2.add_edge('y', 0, 1, '狗', 0.6)
        worker2.add_edge('z', 1, 2, '猫', 0.7)
        worker2.add_edge('w', 2, 3, '狗', 0.9)
        service = AggregationService(3, SyntaxService(grammar2), (worker2,))
        result = service.review(2)
        self.assertTrue(result.finalized)
        self.assertEqual(result.preferred, ('x', 'z', 'w'))
        self.assertAlmostEqual(result.posteriors['x'], 0.8 / 1.4, places=12)

    def test_correction_review_without_prior_review(self):
        service, _workers = self.demo()
        service.correct_confidences({'e7': 0.65})
        result = service.review_after_correction(4)
        self.assertIsNone(result.old_preferred)
        self.assertIs(result.old_status, OldPreferredStatus.REPLACED)
        self.assertIsNotNone(result.preferred)

    def test_variable_span_consistency(self):
        rng = random.Random(2026)
        syntax = SyntaxService(chain_grammar())
        edges = {}
        for i in range(12):
            for span in (1, 2):
                if i + span > 12:
                    continue
                for token in ('猫', '狗'):
                    if rng.random() < 0.7:
                        tag = f'e{i}_{span}_{token}'
                        edges[tag] = (i, i + span, token,
                                      Fraction(rng.choice((4, 6, 8)), 10))
        results = []
        for _ in range(4):
            order = list(edges.items())
            rng.shuffle(order)
            workers = [WorkerEndpoint(f'w{i}') for i in range(3)]
            for edge_id, (start, end, token, confidence) in order:
                workers[rng.randrange(3)].add_edge(edge_id, start, end,
                                                   token, confidence)
            service = AggregationService(12, SyntaxService(chain_grammar()),
                                         workers)
            results.append(service.review(3))
        for result in results[1:]:
            self.assertEqual(results[0], result)
        self.assertTrue(results[0].finalized)
        self.assertEqual(len(results[0].submitted), 3)

    def test_correction_consistency_across_layouts(self):
        rng = random.Random(777)
        edges = random_lattice(rng, 4, ('猫', '狗', '追', '吃'))
        updates = {}
        for edge_id in rng.sample(sorted(edges), 3):
            updates[edge_id] = Fraction(rng.choice((2, 5, 9)), 10)
        results = []
        for _ in range(4):
            order = list(edges.items())
            rng.shuffle(order)
            workers = [WorkerEndpoint(f'w{i}') for i in range(3)]
            for edge_id, (start, end, token, confidence) in order:
                workers[rng.randrange(3)].add_edge(edge_id, start, end,
                                                   token, confidence)
            rng.shuffle(workers)
            service = AggregationService(4, SyntaxService(grammar()), workers)
            service.review(3)
            service.correct_confidences(updates)
            results.append(service.review_after_correction(3))
        for result in results[1:]:
            self.assertEqual(results[0], result)
        self.assertIn(results[0].old_status, tuple(OldPreferredStatus))

    def test_posterior_delivery_and_reviewer(self):
        service, (w1, w2) = self.demo()
        reviewer = service.register_reviewer(Reviewer())
        result = service.review(4)
        self.assertEqual(set(w1.posteriors), {'e1', 'e3', 'e5'})
        self.assertEqual(set(w2.posteriors), {'e2', 'e6', 'e7'})
        for worker in (w1, w2):
            for edge_id, posterior in worker.posteriors.items():
                self.assertEqual(posterior, result.posteriors[edge_id])
        self.assertEqual(reviewer.latest.preferred, result.preferred)
        self.assertEqual(reviewer.latest.finalized, result.finalized)

    def test_precision_exact_zero_and_values(self):
        service, _workers = self.demo()
        result = service.review(4)
        edges = {'e1': (0, 1, '猫', Fraction(0.9)), 'e5': (0, 1, '猫', Fraction(0.4)),
                 'e2': (1, 2, '追', Fraction(0.8)), 'e6': (1, 2, '吃', Fraction(0.3)),
                 'e3': (2, 3, '狗', Fraction(0.7)), 'e7': (2, 3, '狗', Fraction(0.6))}
        syntax = SyntaxService(grammar())
        total, posteriors, ranked = brute_force(3, edges, syntax)
        for edge_id in edges:
            self.assertEqual(float(posteriors[edge_id]), result.posteriors[edge_id])
        self.assertEqual(float(total), result.total_support)
        # 不在任何合法切分中的边: 后验精确为零
        worker = WorkerEndpoint('solo')
        worker.add_edge('ok', 0, 1, '猫', 0.9)
        worker.add_edge('bad', 0, 1, '未知词', 0.9)
        worker.add_edge('nx', 1, 2, '追', 0.9)
        single = AggregationService(2, SyntaxService(grammar()), (worker,)).review(2)
        self.assertEqual(single.posteriors['bad'], 0.0)
        self.assertGreater(single.posteriors['ok'], 0.0)


if __name__ == '__main__':
    unittest.main()
