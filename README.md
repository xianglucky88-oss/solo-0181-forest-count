# 概率句法森林与语法重估

给定词元和概率语法，构造共享森林并推断或重估；支持树自动机的结构条件、受限解码和混合标注语料训练。

## 运行

需要 Python **3.11.2**，仅使用标准库。在仓库根目录运行。

```sh
python3 -m compileall -q forestcount examples
python3 -m examples.workflows all
```

`Grammar` 接收有身份的单终结符或二元规则，`parse(grammar, tokens, constraints)` 返回共享森林。随后可以调用 `posterior`、`best_tree`、`ranked_trees`、`prune` 或 `train` 完成推断和重估。 `intersect` 将树自动机与原森林求积，`conditional`、`filtered_ranked` 和 `filtered_sample` 在允许的根状态上推断，`train_structural` 接收混合结构标注的语料。

运行单个场景时将 `all` 替换为下面的名称。

| 场景 | 可核对结果 |
| --- | --- |
| `mass` | 分别复核全部树质量和树熵 |
| `hard-bracket` | 强制括号进入完整树且期望频次可手算 |
| `label-refusal` | 可构建内部 chart 仍识别根标签失败 |
| `rankings` | 同一 chart 给出一致的最佳与次佳树 |
| `sampled` | 固定种子重现树选择且满足根条件 |
| `pruning` | 从原后验筛边后重算保留树质量 |
| `reestimate` | 依据条件期望频数更新语法与似然 |
| `unreachable` | 带权合并可达句，同时记录缺词句 ID |
| `exchanged` | 语法交换保留规则身份和语句评分 |
| `search-limit` | 查找受限时及时抛出预算错误 |
| `bracket-evaluation` | 树跨度匹配体现结构偏差 |
| `rule-count-distribution` | 精确区分规则出现次数与溢出状态，发布各状态质量 |
| `filtered-decoding` | 只在支持的根状态上排序和采样，恢复原语法标签 |
| `filtered-projection` | 投影条件成分后验和原规则计数，合并自动机状态 |
| `structural-training` | 混合结构标注与普通样本训练，并保留平滑目标的观测轨迹 |

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。

## 分词候选联合复核 (segsvc)

在固定语法之上联合判断分布在各工作端的带权候选词边: 原边后验回投所属
端, 复核人看到完整切分的首选及其是否定案, 调用方看到实际提交的切分及
评分与全局可达支持度上界; 更正置信度后再复核并指出旧首选证实保留、被
替换或仍待判定。全部推断使用精确有理数, 换工作端或回包次序后定案一致。

```sh
python3 -m compileall -q forestcount examples segsvc tests
python3 -m examples.segworkflows all
python3 -m unittest discover -s tests
```

| 场景 | 可核对结果 |
| --- | --- |
| `joint-review` | 联合判断候选: 后验、支持度与首选均可闭式核对 |
| `deterministic-entry` | 现有句法入口仍处理确定词序, 单路径词图退化一致 |
| `identity-tiebreak` | 同边界同词元不同身份, 并列取身份序列字典序最小 |
| `no-parse` | 无合法解析时报告无支持, 无有效后验或首选 |
| `quota-and-bound` | 额度有限时交付后验、已评分候选支持度与可达上界 |
| `huge-lattice` | 2^30 条完整切分远超额度仍交付可信后验、候选及上界 |
| `correction-review` | 更正后再复核: 旧首选证实保留、被替换或仍待判定 |
| `consistent-finalization` | 换工作端或回包次序后定案结果一致 |

设计、数据流与规范逐条对照见 [SEGSVC.md](SEGSVC.md)。
