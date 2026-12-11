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
| `unary-closure-review` | 含可退出一元循环的有限推导总质量与残差认证读数 |
| `existential-annotation-review` | 存在式跨度标注门控质量，并识别已判定的零合法质量 |
| `federated-invariance` | 改变标注分片、句子归属与回包顺序后结果与集中联合一致 |

## 一元非终结符与跨端标注复核

单子节点 `Rule` 在其子节点是已声明非终结符时即**一元非终结符产生式**，否则是终结符产生式；一元规则与同父的其它规则共享同一次概率归一。`review_sentence` 在词法/二元基础节点之上对一元链按需求掩码分层求解闭包，给出有限推导的总概率和每条原规则的**条件期望用量**（一条规则重复出现时计入全部次数）。

`SpanAnnotation` 是存在式、析取式的跨度标注：要求该半开跨度上至少一个节点的标签落在允许集合内；同一跨度的多条标注为合取，可由不同节点分别满足。原始词序和标注只在所属工作端可读，`publish` 只把不透明的标签位置槽与句子/跨度身份交给汇总端。`federated_review` 负责跨端合并与句子归属，其结果与 `centralized_review` 的集中联合结果逐位一致。

复核返回三态：`decided-zero`（布尔可行性证明零合法质量，无条件期望读数为零）、`certified-nonzero`（残差认证通过的可信非零结果）、`unconfirmed`（时限内未确认）。近闭合循环在条件数或自环指示近奇异时自动切换高精度十进制求解；正常非零读数相对误差不超过 1e-8，次正规读数允许一个最小浮点间距。处理时限通过 `timeout` 参数设定从提交到返回的预算。

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。
