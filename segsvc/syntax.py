"""句法入口: 固定语法处理确定词序, 并为联合候选装配分布式词序。

`parse_probability` 是只处理确定词序的现有入口 (forestcount 森林加对数
inside); `sentence_mass` 给出同一固定语法对确定词序的精确质量, 供联合
推断引擎使用; 会话接口让各工作端把路径词元直送本入口, 在汇总端看不到
词元的情况下装配完整词序并评分。
"""
from fractions import Fraction
from math import exp

from forestcount import parse as _forest_parse
from forestcount.inside import inside as _forest_inside
from forestcount.root import Unparseable, root_node

from .engine import exact_index, inside_outside

__all__ = ['SyntaxService']

_ZERO = Fraction(0)


class SyntaxService:
    """固定语法的句法入口 (确定词序 + 分布式词序装配会话)。"""

    def __init__(self, grammar):
        self._grammar = grammar
        self._mass_cache = {}
        self._sessions = {}
        self._next_session = 0

    @property
    def grammar(self):
        return self._grammar

    def parse_probability(self, tokens):
        """现有句法入口: 确定词序的原语法概率 (浮点)。"""
        tokens = tuple(tokens)
        forest = _forest_parse(self._grammar, tokens)
        try:
            root = root_node(forest)
        except Unparseable:
            return 0.0
        return exp(_forest_inside(forest)[root])

    def sentence_mass(self, tokens):
        """确定词序的原语法概率 (精确有理数, 联合引擎使用)。"""
        tokens = tuple(tokens)
        mass = self._mass_cache.get(tokens)
        if mass is None:
            if not tokens:
                mass = _ZERO
            else:
                index = exact_index(self._grammar)
                terminal_spans = {}
                for i, token in enumerate(tokens):
                    emissions = index.lexical.get(token)
                    if emissions:
                        terminal_spans[i, i + 1] = dict(emissions)
                _beta, _alpha, mass = inside_outside(len(tokens), terminal_spans,
                                                     index, self._grammar.start)
            self._mass_cache[tokens] = mass
        return mass

    def is_legal(self, tokens):
        """该确定词序是否存在合法解析。"""
        return self.sentence_mass(tokens) > _ZERO

    # --- 分布式词序装配会话: 词元由工作端直送, 不经过汇总端 ---

    def begin_session(self):
        session_id = self._next_session
        self._next_session += 1
        self._sessions[session_id] = []
        return session_id

    def accept_tokens(self, session_id, span_tokens):
        """接收工作端直送的 (start, end, token) 片段。"""
        self._sessions[session_id].extend(span_tokens)

    def score_session(self, session_id):
        """装配完整词序并返回原语法概率 (精确有理数)。"""
        pieces = self._sessions.pop(session_id)
        position = 0
        tokens = []
        for start, end, token in sorted(pieces):
            if start != position or end <= start:
                raise ValueError('path tokens are not contiguous from position zero')
            tokens.append(token)
            position = end
        return self.sentence_mass(tuple(tokens))
