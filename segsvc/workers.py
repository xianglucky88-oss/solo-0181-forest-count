"""工作端与汇总端受限视图。

各端保留原始词边记录及置信度; 汇总端只读边身份、位置边界和推断结果
(终结符权重、路径置信度连乘、完成上界消息、原边后验回投)。词元只从
工作端直送句法入口, 不经过汇总端。
"""
from fractions import Fraction

from .edges import EdgeDescriptor, EdgeRecord, to_fraction
from .engine import exact_index

__all__ = ['WorkerEndpoint', 'AggregationView']


class WorkerEndpoint:
    """工作端: 保管原始词边记录及置信度。"""

    def __init__(self, worker_id):
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError('expected a nonempty worker identity')
        self._worker_id = worker_id
        self._records = {}
        self._posteriors = {}

    @property
    def worker_id(self):
        return self._worker_id

    def add_edge(self, edge_id, start, end, token, confidence):
        """登记一条带权候选词边 (原始记录由本端保管)。"""
        record = EdgeRecord(edge_id, start, end, token, to_fraction(confidence))
        if record.edge_id in self._records:
            raise ValueError(f'duplicate edge identity: {record.edge_id}')
        self._records[record.edge_id] = record
        return record

    # --- 推断接口: 仅经 AggregationView 暴露给汇总端 ---

    def descriptors(self):
        """边身份与位置边界 (不含词元与置信度)。"""
        return tuple(EdgeDescriptor(record.edge_id, record.start, record.end)
                     for record in sorted(self._records.values(),
                                          key=lambda record: record.edge_id))

    def inference_weights(self, grammar):
        """推断结果: 每条原边的终结符权重 {父符号: 置信度 × 发射概率}。"""
        index = exact_index(grammar)
        weights = {}
        for record in self._records.values():
            emissions = index.lexical.get(record.token, ())
            weights[record.edge_id] = {parent: record.confidence * prob
                                       for parent, prob in emissions}
        return weights

    def confidence_product(self, edge_ids):
        """推断结果: 本端所持指定原边的置信度连乘。"""
        product = Fraction(1)
        for edge_id in edge_ids:
            product *= self._records[edge_id].confidence
        return product

    def completion_bounds(self, position, table):
        """推断结果: 本端从 position 出发的原边对完成上界表的贡献向量。

        table[end][t+1] 为已算出的后继上界; 返回按已消耗词元数 t 排列的
        向量, 每格为本端出边 置信度 × table[end][t+1] 的最大值 (无贡献的
        格为 None)。汇总端逐格取各端最大, 与纯函数参考实现一致。
        """
        width = len(table)
        best = [None] * width
        for record in self._records.values():
            if record.start != position:
                continue
            row = table[record.end]
            for t in range(width - 1):
                tail = row[t + 1]
                if tail:
                    candidate = record.confidence * tail
                    if best[t] is None or candidate > best[t]:
                        best[t] = candidate
        return best

    def send_path_tokens(self, session_id, edge_ids, syntax):
        """把本端所持路径边的词元直接送往句法入口, 不经汇总端。"""
        syntax.accept_tokens(session_id, tuple(
            (self._records[edge_id].start, self._records[edge_id].end,
             self._records[edge_id].token) for edge_id in edge_ids))

    def receive_posteriors(self, posteriors):
        """所属端看到原边后验。"""
        for edge_id in posteriors:
            if edge_id not in self._records:
                raise KeyError(f'edge not held by this worker: {edge_id}')
        self._posteriors.update(posteriors)

    def posterior_of(self, edge_id):
        return self._posteriors[edge_id]

    @property
    def posteriors(self):
        """本端所持原边的最新后验。"""
        return dict(self._posteriors)

    def apply_correction(self, edge_id, confidence):
        """更正置信度; 原始词边记录仍由本端保管。"""
        record = self._records[edge_id]
        self._records[edge_id] = EdgeRecord(record.edge_id, record.start, record.end,
                                            record.token, to_fraction(confidence))


class AggregationView:
    """汇总端对工作端的受限视图: 只读边身份、位置边界和推断结果。"""

    __slots__ = ('_worker',)

    def __init__(self, worker):
        self._worker = worker

    @property
    def worker_id(self):
        return self._worker.worker_id

    def descriptors(self):
        return self._worker.descriptors()

    def inference_weights(self, grammar):
        return self._worker.inference_weights(grammar)

    def confidence_product(self, edge_ids):
        return self._worker.confidence_product(edge_ids)

    def completion_bounds(self, position, table):
        return self._worker.completion_bounds(position, table)

    def send_path_tokens(self, session_id, edge_ids, syntax):
        self._worker.send_path_tokens(session_id, edge_ids, syntax)

    def receive_posteriors(self, posteriors):
        self._worker.receive_posteriors(posteriors)

    def apply_correction(self, edge_id, confidence):
        self._worker.apply_correction(edge_id, confidence)
