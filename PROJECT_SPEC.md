# 概率句法森林与语法重估

给定预切分句子和二元概率语法，构造受约束的共享句法森林，计算语句质量、最佳树、节点后验和无标注训练后的规则。

## 输入与输出

`Grammar` 接收有身份的单终结符或二元规则，`parse(grammar, tokens, constraints)` 返回共享森林。随后可以调用 `posterior`、`best_tree`、`ranked_trees`、`prune` 或 `train` 完成推断和重估。

## 计算约定

概率按照规则的父符号归一，句子为 1 至 192 个非空词元。跨度采用半开区间 `[i,j)`。强制括号参与切分可行性判定，标签掩码约束已经出现的精确跨度。词句权重与句内条件概率分别计算。排名以语法原始概率的对数表示。

## 数值及资源边界

森林构造分别限制候选探测与有效边数。无有效根通过 `Unparseable` 标识，搜索预算通过 `ParseLimit` 标识。候选导出最多 32 棵，按规则身份区分推导。训练记录不可达观测，正伪计数改变训练目标。

## 模块职责

| 模块 | 职责 | 定义 |
| --- | --- | --- |
| `forestcount/brackets.py` | Tree span scoring keeps label identity and counts empty comparisons. | brackets, bracket_score |
| `forestcount/cells.py` | Topological span order shared by both chart passes. | spans |
| `forestcount/chart.py` | CYK construction with mask-aware split and topological publication. | parse |
| `forestcount/compare.py` | Compare grammar versions on exactly the same weighted observations. | compare |
| `forestcount/corpus.py` | Weighted independent observations with per-sentence hard supervision. | Sentence, validate_corpus |
| `forestcount/counts.py` | Project expected edge counts to persistent rule identities. | rule_counts |
| `forestcount/coverage.py` | Distinguish unproductive symbols, nonreachable symbols and missing words. | grammar_coverage |
| `forestcount/em.py` | Trace complete EM steps without accepting impossible observations. | Training, train |
| `forestcount/entropy.py` | Measure ambiguity of entire trees rather than local chart cells. | tree_entropy |
| `forestcount/expectation.py` | Compute expected rule counts respecting the observation masks. | expectation |
| `forestcount/grammar.py` | A normalized binary/lexical grammar with immutably attached indexes. | Grammar |
| `forestcount/indexed.py` | Index positive-mass rules by terminal or viable child pair. | RuleIndex, index_rules |
| `forestcount/inside.py` | Sum derivations once per packed node. | inside |
| `forestcount/kbest.py` | Merge exact per-edge rank streams into ranked derivations. | ranked_trees |
| `forestcount/logmass.py` | Positive mass arithmetic in log coordinates. | add |
| `forestcount/m_step.py` | Publish a new grammar with independent parent normalization. | reestimate |
| `forestcount/marginals.py` | Constituent and alternative posteriors in original token coordinates. | constituents, alternatives |
| `forestcount/masks.py` | User constraints on exact span labels and mandatory brackets. | Constraints |
| `forestcount/outside.py` | Accumulate all parent contexts of a reachable chart node. | outside |
| `forestcount/packed.py` | Packed alternatives retaining rule identity and child nodes. | Edge, Forest |
| `forestcount/pairs.py` | Enumerate a sorted Cartesian score surface with a bounded frontier. | pair_prefix |
| `forestcount/parse_budget.py` | Bound both successful alternatives and failed child-pair probes. | ParseLimit, ParseBudget |
| `forestcount/posterior.py` | Bind posterior mass to one root and its entire packed forest. | Posterior, posterior |
| `forestcount/prune.py` | Filter alternatives by their original posterior, then remove dead roots. | prune |
| `forestcount/root.py` | Resolve the root of a forest and distinguish unreachable roots. | Unparseable, root_node |
| `forestcount/rules.py` | Rule identities persist across probability updates. | Rule |
| `forestcount/sample.py` | Conditional tree draws including all hidden derivation choices. | sample_tree |
| `forestcount/serialization.py` | Stable JSON-compatible grammar interchange preserving production IDs. | pack, unpack |
| `forestcount/stats.py` | Publish the likelihood and expected counts of one E-step. | Statistics |
| `forestcount/tree.py` | A reconstructed tree preserves label, span, production and terminal. | Tree, make_tree |
| `forestcount/viterbi.py` | Maximum-mass tree with deterministic rule and split ties. | best_tree |
