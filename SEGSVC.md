# 分词候选联合复核服务 (segsvc)

在固定语法 (`forestcount.Grammar`) 之上联合判断分布在各工作端的带权候选
词边。现有句法入口 (`forestcount.parse` / `SyntaxService.parse_probability`)
只处理确定词序, 本服务让同一固定语法能够联合判断全部候选切分。

## 运行

需要 Python 3.11.2, 仅标准库。在仓库根目录:

```sh
python3 -m compileall -q forestcount examples segsvc tests
python3 -m examples.segworkflows all     # 联合复核场景 (亦并入 examples.workflows all)
python3 -m unittest discover -s tests    # 单元测试 (暴力枚举参照)
```

## 架构与数据流

```
工作端 WorkerEndpoint        汇总端 AggregationService          句法入口 SyntaxService
  原始词边记录+置信度   -->    边身份+位置边界 (descriptors)
  推断结果 (权重/连乘/   -->    精确 inside-outside、完成上界表、
  上界贡献/词元直送)          最佳优先候选搜索、定案判定
                        -->    原边后验回投所属端
                        -->    复核人: 首选+是否定案
                        -->    调用方: 实际提交切分及评分+可达上界
  词元 --------------------->  句法入口 (会话装配完整词序, 不经汇总端)
```

- **各端保留原始词边记录及置信度**: `WorkerEndpoint` 持有 `EdgeRecord`
  (身份、边界、词元、置信度)。汇总端只经 `AggregationView` 读取边身份、
  位置边界和推断结果 (终结符权重、路径置信度连乘、完成上界贡献、后验回
  投); 词元由工作端直送句法入口的评分会话, 汇总端看不到词元。
- **固定语法联合判断**: 词边 (i,j) 的终结符权重为 置信度 × 词元发射概率,
  在语法的不可变索引上做精确 inside-outside, 根质量即全部完整切分的合法
  联合概率质量 (边置信度相互独立, 解析服从对应词序的原语法概率)。
- **精确算术**: 全部中间量为 `fractions.Fraction`, 输出时才转 float
  (正确舍入, 相对误差 ≤ 0.5 ulp, 远小于 1e-9); 与工作端划分、回包次序
  无关, 换端或换序后定案结果逐位一致。

## 概念与判定

- **支持度**: 切分 π 的支持度 = ∏边置信度 × 原语法对π词序的串概率
  (全部解析之和); 词序无合法解析时该切分无支持。`SyntaxService.
  sentence_mass` 给出确定词序的精确串概率。
- **原边后验**: 在整句存在合法解析 (总质量 > 0) 的条件下该边出现的概率,
  即 含该边的切分支持度之和 / 总支持度; 由 inside-outside 一次算出并回投
  所属端 (`WorkerEndpoint.receive_posteriors`)。
- **首选与并列**: 支持度最大者为首选; 正支持度并列时取原边身份序列字典序
  最小者 (排名键 `(-支持度, 身份序列)`)。
- **提交额度**: 每次复核 (初次 `review` 与更正后 `review_after_correction`)
  各有自己的正式候选提交额度 `submission_quota`; 调用方从
  `ReviewResult.submitted` 看到实际提交的切分及评分 (支持度与名次)。
- **全局可达支持度上界**: `ReviewResult.reachable_bound` = max(未展开前沿
  上界, 已知未提交候选支持度), 覆盖任何未提交切分。完成上界表 J(pos, t)
  在词图 DAG 上递推 (J(N,t)=G[t], J(pos,t)=max 置信度×J(end,t+1)), 其中
  G[t] 是任意 t 词元词序串概率的上界 (`free_grammar_maxima`, 按 inside
  求和而非单棵解析最大值, 否则不可行); 这是对给定语法因子下最紧的可行
  上界, 且由工作端分布式回包计算。
- **定案**: 只有证实没有会排在当前候选之前的切分才定案 — 残余前沿上界
  严格小于当前首选支持度 (已知候选已按精确排名, 未评分切分全部被上界
  压住)。`ReviewResult.finalized` 为真时首选即定案。
- **无合法解析**: 总质量为零时报告无支持 (`has_support=False`)、无有效后
  验 (`posteriors=None`)、无首选, 不定案。
- **更正后再复核**: `correct_confidences` 按边身份路由到所属端更正;
  `review_after_correction` 用自己的提交额度复核, 并判定旧首选:
  证实保留 (无已知挑战者且前沿上界低于其当前支持度)、被替换 (存在精确
  支持度排在旧首选之前的已知候选)、仍待判定 (以上都不成立)。

## 模块

| 模块 | 职责 |
| --- | --- |
| `segsvc/edges.py` | 原始词边记录与边界描述; 置信度 (0,1] 校验; 精确数转换 |
| `segsvc/engine.py` | 精确 inside-outside、原边后验、完成上界表、最佳优先候选搜索 |
| `segsvc/workers.py` | 工作端保管原始记录; 汇总端受限视图只读身份/边界/推断结果 |
| `segsvc/syntax.py` | 句法入口: 确定词序 (现有入口 + 精确串概率) 与分布式装配会话 |
| `segsvc/service.py` | 汇总端: 复核、提交额度、定案、更正再复核、复核人简报 |

## 验证对照

| 规范要点 | 验证 |
| --- | --- |
| 联合判断/后验/支持度精确 (≤1e-9, 实为精确相等) | `joint-review`, `EngineTest.test_inside_outside_matches_brute_force` |
| 现有入口仍处理确定词序 | `deterministic-entry`, `test_sentence_mass_matches_existing_entry` |
| 同边界同词元不同身份/置信度; 并列取字典序最小 | `identity-tiebreak`, `test_tie_break_lexicographic` |
| 无合法解析报告无支持、无有效后验或首选 | `no-parse`, `test_no_parse_reports_no_support` |
| 额度有限交付后验/已评分支持度/可达上界; 证实才定案 | `quota-and-bound`, `test_quota_bound_and_finalization` |
| 切分数远超额度仍交付可信后验、候选及上界 | `huge-lattice`, `test_huge_lattice_still_delivers` (2^30 条切分) |
| 更正后指出证实保留/被替换/仍待判定 | `correction-review`, `test_correction_statuses` |
| 所属端看原边后验; 复核人看首选及定案 | `test_posterior_delivery_and_reviewer` |
| 汇总端只读身份/边界/推断结果 | `test_dataflow_restrictions` |
| 精确零及归属单独判定 | `test_precision_exact_zero_and_values` |
| 换工作端或回包次序后定案一致 | `consistent-finalization`, `test_consistency_across_workers_and_orders`, `test_variable_span_consistency` |
| 边向前、置信度 (0,1]、词图有限 | `test_validation` |
