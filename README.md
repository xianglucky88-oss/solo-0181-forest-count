# 概率句法森林与语法重估

给定预切分句子和二元概率语法，构造受约束的共享句法森林，计算语句质量、最佳树、节点后验和无标注训练后的规则。

## 运行

需要 Python **3.11.2**，仅使用标准库。在仓库根目录运行。

```sh
python3 -m compileall -q forestcount examples
python3 -m examples.workflows all
```

`Grammar` 接收有身份的单终结符或二元规则，`parse(grammar, tokens, constraints)` 返回共享森林。随后可以调用 `posterior`、`best_tree`、`ranked_trees`、`prune` 或 `train` 完成推断和重估。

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

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。
