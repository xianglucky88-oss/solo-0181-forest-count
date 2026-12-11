# 概率句法森林与语法重估

给定词元和概率语法，构造共享森林并推断或重估；支持树自动机的结构条件、受限解码和混合标注语料训练。

## 运行

需要 Python **3.11.2**，仅使用标准库。在仓库根目录运行。

```sh
python3 -m compileall -q forestcount examples
python3 -m examples.workflows all
```

`Grammar` 接收有身份的单终结符或二元规则，`parse(grammar, tokens, constraints)` 返回共享森林。随后可以调用 `posterior`、`best_tree`、`ranked_trees`、`prune` 或 `train` 完成推断和重估。 `intersect` 将树自动机与原森林求积，`conditional`、`filtered_ranked` 和 `filtered_sample` 在允许的根状态上推断，`train_structural` 接收混合结构标注的语料。

规则可分散在多个 `RuleShard` 中，由 `Federation(start, shards)` 统一查询。`train_federated(federation, items, ...)` 与 `train_structural` 采用同一轮数与停止条件：每轮按句子身份发布结构接收概率、整批似然，各规则所属端保留该轮期望用量与更新后权重，`FederatedTraining` 提供 `owner_for`、`expected_for`、`probability_for` 按身份读取。同一父符号的规则即使分属不同端，也共享一次性归一化与伪计数。集中端只接收推断与重估摘要，不枚举各端规则明细。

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
| `federated-training` | 规则分片后按同一集中契约训练，各轮读数与集中结果逐句对齐 |

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。
