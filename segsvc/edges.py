"""候选词边的原始记录与边界描述。

分词服务把同一句的带权候选词边分给不同工作端保管: 工作端持有
`EdgeRecord` (边身份、位置边界、词元、置信度), 汇总端只读
`EdgeDescriptor` (边身份与位置边界)。词图有限, 边沿句子位置向前,
置信度大于零且不超过一。
"""
from dataclasses import dataclass
from fractions import Fraction

__all__ = ['EdgeRecord', 'EdgeDescriptor', 'to_fraction']


def to_fraction(value):
    """把数值输入转换为精确有理数。

    浮点按其二进制原值、字符串按其十进制原值解释。全部推断在精确
    有理数上进行, 因此结果与工作端划分、回包次序无关。
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError('expected a numeric confidence, not bool')
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError(f'unsupported numeric value: {type(value)!r}')


def _check_positions(start, end):
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError('expected integer positions with 0 <= start < end')


@dataclass(frozen=True, slots=True)
class EdgeRecord:
    """工作端保管的原始词边记录: 身份、位置边界、词元与置信度。"""

    edge_id: str
    start: int
    end: int
    token: str
    confidence: Fraction

    def __post_init__(self):
        if not isinstance(self.edge_id, str) or not self.edge_id:
            raise ValueError('expected a nonempty edge identity')
        _check_positions(self.start, self.end)
        if not isinstance(self.token, str) or not self.token:
            raise ValueError('expected a nonempty token')
        confidence = to_fraction(self.confidence)
        if not 0 < confidence <= 1:
            raise ValueError('confidence must be greater than zero and at most one')
        object.__setattr__(self, 'confidence', confidence)


@dataclass(frozen=True, slots=True)
class EdgeDescriptor:
    """汇总端只读的边身份与位置边界 (不含词元与置信度)。"""

    edge_id: str
    start: int
    end: int

    def __post_init__(self):
        if not isinstance(self.edge_id, str) or not self.edge_id:
            raise ValueError('expected a nonempty edge identity')
        _check_positions(self.start, self.end)
