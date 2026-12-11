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

## 分布式复核选树

原句与完整森林留在所属端，端侧只发布不含森林的 `review.SentenceSummary`：合法树身份（根向下、先左后右的规则键与切分位置）、预测括号数、以及参照后验下 `(参照括号数, 命中数)` 的联合奖励分布。评审端 `review.Scorer` 对各句独立分布做卷积，精确计算整批微平均 F1 的期望；两侧括号总数同时为空时沿用原评分的满分约定。标签参数只计指定标签的非词法跨度。

`review.ReviewCoordinator` 在汇总上做最优优先分支定界，维护持久复核记录。每次 `run` 可追加正式评分额度，提交的整批候选、得分与剩余额度进入 `SubmissionRecord` 审计轨迹；已报告下界不得降低、上界不得升高。上界由每句奖励分布的可容许不等式（期望命中/预测的精度界与期望召回比界）推出，必然覆盖真实最优。零额度或额度耗尽时仍返回一棵合法整批选择与可信上下界；额度不足以穷举时同样给出合法选择与界。只有分支定界剪枝证实全局最优、且并列按句子身份顺序与树身份路径裁决后才置 `optimal` 与 `tie_resolved`。`timeout`/`deadline` 到期返回已确认结果，若首组评分尚未确认则抛 `ReviewTimeout` 并保留可信界。树身份仅依赖持久规则键与词位，分片或回包乱序后定案归属与分数一致。

| 模块 | 职责 | 定义 |
| --- | --- | --- |
| `forestcount/review/identity.py` | 根向下规则/切分身份路径与确定性并列次序。 | tree_path, compare_paths, canonical_trees |
| `forestcount/review/derivations.py` | 有界完整推导枚举、推导计数与树后验。 | enumerate_trees, count_derivations, tree_posterior |
| `forestcount/review/distributions.py` | 打包森林上的参照括号数/命中数联合分布 DP。 | reward_distribution |
| `forestcount/review/brackets.py` | 标签过滤的非词法括号与括号边际。 | candidate_brackets, bracket_marginals |
| `forestcount/review/summary.py` | 可离开端侧的无森林汇总及 JSON 往返。 | SentenceSummary, summarize, restore_summary |
| `forestcount/review/scoring.py` | 分布卷积精确期望微平均 F1 与穷举 oracle。 | Scorer, expected_micro_f1, oracle_best |
| `forestcount/review/coordinator.py` | 带额度、时限与单调界的分支定界复核。 | ReviewCoordinator, ReviewResult, SubmissionRecord |
