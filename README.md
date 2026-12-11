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
| `review-smoke` | 端侧汇总、精确期望评分、额度审计与乱序一致性 |
| `review-distribution-check` | 奖励分布与精确期望 F1 对全枚举参照树 |
| `review-ties-bounds` | 并列裁决、上界覆盖与紧额度大组合空间 |
| `review-random-count` | 标签过滤下随机参照计数暴露线性近似偏差 |
| `review-deadline-order` | 时限部分返回、首评缺失报错与分片定案一致性 |
| `review-edge-cases` | 全空满分、大小不均森林与 1e-9 评分精度 |

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。
