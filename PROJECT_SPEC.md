# 概率句法森林与语法重估

给定词元和概率语法，构造共享森林并推断或重估；支持树自动机的结构条件、受限解码和混合标注语料训练。

## 输入与输出

`Grammar` 接收有身份的单终结符或二元规则，`parse(grammar, tokens, constraints)` 返回共享森林。随后可以调用 `posterior`、`best_tree`、`ranked_trees`、`prune` 或 `train` 完成推断和重估。 `intersect` 将树自动机与原森林求积，`conditional`、`filtered_ranked` 和 `filtered_sample` 在允许的根状态上推断，`train_structural` 接收混合结构标注的语料。

## 计算约定

概率按照规则的父符号归一，句子为 1 至 192 个非空词元。跨度采用半开区间 `[i,j)`。强制括号参与切分可行性判定，标签掩码约束已经出现的精确跨度。词句权重与句内条件概率分别计算。排名以语法原始概率的对数表示。 自动机按规则身份及有序子状态确定父状态，一个推导至多对应一个状态，缺失迁移会删除推导。根状态质量以原森林质量归一，条件后验以接受根质量归一。规则计数投影回原始身份，平滑训练报告带先验的目标。

## 数值及资源边界

森林构造分别限制候选探测与有效边数。无有效根通过 `Unparseable` 标识，搜索预算通过 `ParseLimit` 标识。候选导出最多 32 棵，按规则身份区分推导。训练记录不可达观测，正伪计数改变训练目标。

## 模块职责

| 模块 | 职责 | 定义 |
| --- | --- | --- |
| `forestcount/automaton.py` | Deterministic bottom-up annotations keyed by production identity. | Transition, TreeAutomaton, occurrence_automaton |
| `forestcount/brackets.py` | Tree span scoring keeps label identity and counts empty comparisons. | brackets, bracket_score |
| `forestcount/cells.py` | Topological span order shared by both chart passes. | spans |
| `forestcount/chart.py` | CYK construction with mask-aware split and topological publication. | parse |
| `forestcount/compare.py` | Compare grammar versions on exactly the same weighted observations. | compare |
| `forestcount/conditioned.py` | Compute acceptance mass, conditional marginals and labelled derivations. | FilteredPosterior, conditional, projected_constituents, filtered_ranked, filtered_sample |
| `forestcount/corpus.py` | Weighted independent observations with per-sentence hard supervision. | Sentence, validate_corpus |
| `forestcount/counts.py` | Project expected edge counts to persistent rule identities. | rule_counts |
| `forestcount/coverage.py` | Distinguish unproductive symbols, nonreachable symbols and missing words. | grammar_coverage |
| `forestcount/em.py` | Trace complete EM steps without accepting impossible observations. | Training, train |
| `forestcount/entropy.py` | Measure ambiguity of entire trees rather than local chart cells. | tree_entropy |
| `forestcount/expectation.py` | Compute expected rule counts respecting the observation masks. | expectation |
| `forestcount/federated.py` | Federated structural EM over rule shards with local rule detail and shared parent normalization. | RuleShard, Federation, FederatedTraining, federated_structural_expectation, federated_reestimate, train_federated, split_grammar, make_shards |
| `forestcount/grammar.py` | A normalized binary/lexical grammar with immutably attached indexes. | Grammar |
| `forestcount/indexed.py` | Index positive-mass rules by terminal or viable child pair. | RuleIndex, index_rules |
| `forestcount/inside.py` | Sum derivations once per packed node. | inside |
| `forestcount/intersection.py` | Intersect a packed syntax forest with bottom-up derivation states. | Intersection, intersect |
| `forestcount/kbest.py` | Merge exact per-edge rank streams into ranked derivations. | ranked_trees |
| `forestcount/logmass.py` | Positive mass arithmetic in log coordinates. | add |
| `forestcount/m_step.py` | Publish a new grammar with independent parent normalization. | reestimate |
| `forestcount/marginals.py` | Constituent and alternative posteriors in original token coordinates. | constituents, alternatives |
| `forestcount/masks.py` | User constraints on exact span labels and mandatory brackets. | Constraints |
| `forestcount/outside.py` | Accumulate all parent contexts of a reachable chart node. | outside, contexts |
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
| `forestcount/supervised.py` | Train from sentence-level structural events alongside plain token observations. | StructuralObservation, SupervisedIteration, SupervisedTraining, structural_expectation, train_structural |
| `forestcount/tree.py` | A reconstructed tree preserves label, span, production and terminal. | Tree, make_tree |
| `forestcount/viterbi.py` | Maximum-mass tree with deterministic rule and split ties. | best_tree |
