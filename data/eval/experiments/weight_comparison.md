# 混合检索权重对比：6:4 vs 7:3

统一使用 100 条金标准：`data/eval/rag_eval_golden_100.json`。
每次实验都重新构建 answer + contexts，再运行 RAGAS（DeepSeek 裁判 + 本地 bge-m3 embedding）。

| 配置 | dense_weight / sparse_weight | faithfulness | answer_relevancy | context_precision | context_recall | 平均耗时 |
|---|---|---:|---:|---:|---:|---:|
| 旧基线 | 1.0 / 0.7（约 5.9:4.1） | 0.9562 | 0.9573 | 0.9450 | 0.9800 | 1.663s |
| 6:4 | 0.6 / 0.4 | 0.9636 | 0.9587 | 0.9450 | 0.9800 | 1.530s |
| 7:3 | 0.7 / 0.3 | 0.9325 | 0.9604 | 0.9450 | 0.9800 | 1.491s |

## 逐样本变化

- 旧基线 → 6:4：有 5 条检索上下文发生变化（id=24, 25, 26, 27, 35）；
- 6:4 → 7:3：有 4 条检索上下文发生变化（id=3, 5, 19, 50）；
- 其余样本上下文完全一致。

变化样例：

- id=3「课程优势有哪些？」：6:4 上下文 `a2_p0, a2_p3`，7:3 为 `a2_p0, a2_p8`；
- id=5「课程与大厂合作有什么优势？」：6:4 `a2_p8, a2_p0`，7:3 `a2_p3, a2_p0`；
- id=19「聊天机器人项目可以应用于哪些场景？」：6:4 `a2_p2, a2_p9`，7:3 `a2_p2, a2_p8`；
- id=50「这个智能聊天机器人项目适用于哪些场景？」：6:4 `a2_p2, a2_p9`，7:3 `a2_p2, a2_p0`。

## 结论与注意

1. 三种权重下 `context_precision` 和 `context_recall` 平均值完全相同（0.9450 / 0.9800），100 条里绝大多数检索结果不变，变化样本的 RAGAS 相关性判定也没有改变均分；
2. 6:4 的 `faithfulness` 比 7:3 高 0.0311，但 RAGAS 裁判存在波动：例如 id=24、id=91 在两次运行中 answer 和 contexts 完全一致，faithfulness 却从 1.0 变成 0.0，说明这部分差异包含裁判/生成随机性，不能全部归因于权重；
3. 7:3 的 `answer_relevancy` 比 6:4 仅高 0.0017，差异很小；
4. 6:4 平均耗时 1.530s，7:3 平均耗时 1.491s，差异不大；
5. 当前 `config.ini` 已恢复为 6:4（0.6 / 0.4），主目录结果文件也已恢复为 6:4 版本。

## 实验文件

- `data/eval/experiments/baseline_1.0_0.7/`
- `data/eval/experiments/weight_6_4/`
- `data/eval/experiments/weight_7_3/`
