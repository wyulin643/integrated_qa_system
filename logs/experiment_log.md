# 实验与数据版本日志

> 用途：记录每次数据、模型、检索配置或评估脚本的变更，以及对应的 Git 提交版本和评估结果，方便回溯「某个指标是在哪版数据/代码上得到的」。
>
> 相关文档：
> - 分类器 V1~V4 训练明细：[logs/training_log.md](training_log.md)
> - 分类器版本说明：[logs/version_notes.json](version_notes.json)
> - RAGAS 当前评估报告：[logs/ragas_eval_report.md](ragas_eval_report.md)
> - 混合检索权重对比：[data/eval/experiments/weight_comparison.md](../data/eval/experiments/weight_comparison.md)
> - 项目 README：[README.md](../README.md)

---

## 1. 版本总表

| 日期 | Git 提交 | 变更类型 | 主要数据/产物 | 关键评估结果 |
|---|---|---|---|---|
| 2026-12-29 | 仓库初始化前（后随 `84f6eec` 导入） | BERT V1 原始数据 | `data/model_generic_5000.json`（486 条：通用 129 / 专业 357） | 验证集：手动版 1.0000，Trainer 0.9898 |
| 2026-12-29 | 仓库初始化前（后随 `84f6eec` 导入） | BERT V2 数据增强 + 去重均衡 | `data/model_generic_v2.jsonl`（1200 条，600/600） | 验证集 accuracy 0.9750 |
| 2026-12-29 | 仓库初始化前（后随 `84f6eec` 导入） | BERT V3 按 ai_data 重定义标签 | `data/model_generic_v3.jsonl`（1200 条，600/600）、`data/v3/` | 验证集 0.9875；模拟 100 条 0.8000 |
| 2026-12-29 | 仓库初始化前（后随 `84f6eec` 导入） | BERT V4 方案 A 数据 | `data/model_generic_v4.jsonl`（1200 条，600/600）、`data/v4/` | 验证集 0.9958；标准 100 条 1.0000；多变人设 100 条 0.9300 |
| 2026-12-30 | `84f6eec` | 项目代码与评估数据首次入库 | BM25 FAQ、query 改写、对话记忆、RAGAS 30→100 条评估集；`data/eval/` | RAGAS 100 条，旧权重 1.0/0.7：faithfulness 0.9562 / answer_relevancy 0.9573 / context_precision 0.9450 / context_recall 0.9800 |
| 2026-12-30 | `741b52f` | 文档 | 新增 `README.md` | 无数据变化 |
| 2026-12-30 | `8345cfd` | 混合检索权重实验（6:4 vs 7:3） | `data/eval/experiments/`（baseline_1.0_0.7、weight_6_4、weight_7_3、weight_comparison.md）；主结果恢复为 6:4 | 见下方权重实验明细 |

---

## 2. 数据版本记录

### 2.1 分类器数据

| 数据文件 | 行数 | 标签分布 | 说明 |
|---|---:|---|---|
| `data/model_generic_5000.json` | 486 | 通用知识 129 / 专业咨询 357 | V1 原始数据（旧定义：IT 培训服务咨询） |
| `data/model_generic_v2.jsonl` | 1200 | 600 / 600 | V2 增强 + 去重均衡（旧定义） |
| `data/model_generic_v3.jsonl` | 1200 | 600 / 600 | V3 按 `ai_data` 文档重定义标签 |
| `data/model_generic_v4.jsonl` | 1200 | 600 / 600 | V4 方案 A：专业咨询 = AI 课程咨询；通用知识 = 概念/原理/代码/常识 |
| `data/v3/audit_original_486_reviewed.csv` | 486 | 专业 36 / 通用 132 / 剔除 318 | 原 486 条数据审计结果 |
| `data/v4/professional_new_course_grounded.jsonl` | 564 | 专业咨询 | V4 课程咨询专业样本 |
| `data/v3/professional_new_grounded.jsonl` | 564 | 专业咨询 | V3 文档依据专业样本 |

### 2.2 RAGAS 评估数据

| 数据文件 | 数量 | 说明 |
|---|---:|---|
| `data/eval/rag_eval_golden_30.json` | 30 | 原项目 30 条金标准副本（`id / question / ground_truth`） |
| `data/eval/rag_eval_golden_100.json` | 100 | 29 条原专业咨询 + 71 条基于知识库文档生成的课程咨询问答 |
| `data/eval/rag_eval_golden_100_report.json` | - | 生成过滤统计（重复 5、非专业咨询 27 等） |
| `data/eval/ragas_eval_dataset.json` | 100 | RAGAS 输入：`question / answer / contexts / ground_truth` |
| `data/eval/rag_eval_run_details.json` | 100 | 当前 6:4 版本的逐样本运行明细（分类、策略、改写 query、上下文、耗时） |
| `data/eval/ragas_eval_results.json` | 100 | 当前 6:4 版本 RAGAS 逐样本与平均分 |
| `data/eval/ragas_eval_per_sample.csv` | 100 | 逐样本 CSV |
| `data/eval/experiments/` | 3 组 | 1.0/0.7 基线、6:4、7:3 的完整评估产物 |

---

## 3. 混合检索权重实验明细（`8345cfd`）

评估集统一为 100 条 `data/eval/rag_eval_golden_100.json`，每次均重新生成 answer + contexts 后跑 RAGAS。

| 配置 | dense_weight / sparse_weight | faithfulness | answer_relevancy | context_precision | context_recall | 平均耗时 |
|---|---|---:|---:|---:|---:|---:|
| 旧基线 | 1.0 / 0.7（约 5.9:4.1） | 0.9562 | 0.9573 | 0.9450 | 0.9800 | 1.663s |
| 6:4 | 0.6 / 0.4 | 0.9636 | 0.9587 | 0.9450 | 0.9800 | 1.530s |
| 7:3 | 0.7 / 0.3 | 0.9325 | 0.9604 | 0.9450 | 0.9800 | 1.491s |

观察：

- 6:4 → 7:3 只有 4 条检索上下文发生变化（id=3, 5, 19, 50）；旧基线 → 6:4 有 5 条变化（id=24, 25, 26, 27, 35）；
- 三组 `context_precision` / `context_recall` 平均值完全相同；
- id=24、id=91 在 6:4 与 7:3 两次运行中 answer/contexts 完全一致但 faithfulness 1.0→0.0，说明 faithfulness 差值包含 RAGAS LLM 裁判波动；
- 当前配置已恢复为 6:4，主目录结果文件也是 6:4 版本。

---

## 4. 后续记录模板

新增一次数据/实验变更时，补一行到总表，并记录：

```markdown
### YYYY-MM-DD — 变更名称（Git commit `xxxxxxx`）
- 数据文件/行数/标签分布：
- 代码或配置变更：
- 评估集：
- 指标结果：
- 结论与下一步：
```

---

## 5. 当前工作树约定

- `config.ini` 被 `.gitignore` 忽略，不随仓库提交；模板在 `config.example.ini`；
- 日志类 `*.log`、`*.pid` 不入库；评估报告、训练日志和实验记录会提交；
- 数据/权重实验产物放在 `data/eval/experiments/`，每次实验保留独立子目录，避免覆盖对比基线。
