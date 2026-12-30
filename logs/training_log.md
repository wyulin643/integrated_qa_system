# 训练实验日志（按版本 V1 → V2 → V3 → V4 ...）

> 数据来源: `logs/training_log.jsonl`（每次训练自动追加） + `logs/version_notes.json`（版本说明）；本文件自动重新生成。

## 版本目录

- [V1 — 原始数据（486 条，旧定义：IT 培训服务咨询）](#v1)
- [V2 — 数据增强 + 均衡（旧定义，1200 条 600/600）](#v2)
- [V3 — 对齐 ai_data 文档重建定义（1200 条 600/600）](#v3)
- [V4 — 方案 A（专业咨询=课程咨询，通用知识=概念/原理/常识，1200 条 600/600）](#v4)

---

<a id="v1"></a>

## V1 — 原始数据（486 条，旧定义：IT 培训服务咨询）

> **标签定义**：专业咨询 = 与 IT 教育培训服务相关（课程/学费/师资/报名/校区等）；通用知识 = 数学计算、代码、概念原理、常识。

### 这个版本做了什么

- 使用原始数据集 model_generic_5000.json（486 条：通用知识 129 / 专业咨询 357）
- 实现两条训练路线：手写 PyTorch 训练循环版（finetune_query_classifier.py）和 HuggingFace Trainer 版（finetune_query_classifier_trainer.py）
- 模型：bert-base-chinese 主干 + BertForSequenceClassification(num_labels=2)；max_length=128、epochs=3、batch_size=8、lr=5e-5、weight_decay=0.01、warmup_steps=20、分层划分 80/20
- 兼容原项目旧 checkpoint：pytorch_model.bin 用 torch.load(weights_only=False) 加载，并把 LayerNorm 的 gamma/beta 映射成 weight/bias
- 建立训练日志（logs/training_log.jsonl / .md），回填 run-001-manual、run-002-trainer；run-003 为复跑验证

### 遇到的问题

- 手动版验证准确率 1.0000（98/98）、Trainer 版 0.9898（97/98），看起来过高
- 验证集只有 98 条且与训练集同一简单合成分布；类别不均衡（129 vs 357）
- 真实口语测试很差：例如「帮我推荐一门课」被判成通用知识；错例「运维需要学习Linux操作系统吗？」有标注歧义
- 没有独立测试集，不能用验证集代表真实线上准确率

### 评测结果

- run-001-manual 验证准确率 1.0000（98 条，best_epoch=2, best_val_loss=0.0010）
- run-002/003-trainer 验证准确率 0.9898（98 条，混淆矩阵 [[25,1],[0,72]]，错例：运维需要学习Linux操作系统吗？）

### 训练记录（runs）

#### run-001-manual — 2026-12-29 17:30:40

- **脚本**: `_finetune_query_classifier.py (手动版, 回填)`（模式: manual）
- **输出模型**: `/home/user9763/models/bert_query_classifier_manual`

**参数配置**

| 参数 | 值 |
|---|---|
| base_model | `/home/user9763/models/bert-base-chinese` |
| data_path | `/home/user9763/IT/integrated_qa_system/data/model_generic_5000.json` |
| epochs | `3` |
| batch_size | `8` |
| lr | `5e-05` |
| weight_decay | `0.01` |
| warmup_steps | `20` |
| max_length | `128` |
| val_ratio | `0.2` |
| seed | `42` |
| device | `cuda` |
| max_grad_norm | `1.0` |
| optimizer | `torch.optim.AdamW + get_linear_schedule_with_warmup` |

**数据**

- 总样本: 486 | 类别分布: {'通用知识': 129, '专业咨询': 357}
- 训练集: 388 {'通用知识': 103, '专业咨询': 285} | 验证集: 98 {'通用知识': 26, '专业咨询': 72}

**每轮指标**

| epoch | train_loss | train_acc | val_loss | val_acc | lr | seconds |
|---|---|---|---|---|---|---|
| 1 | 0.2278 | 0.9046 | 0.0069 | 1.0000 | 3.86e-05 | 6.7000 |
| 2 | 0.0578 | 0.9845 | 0.0010 | 1.0000 | 1.93e-05 | 5.3000 |
| 3 | 0.0359 | 0.9923 | 0.0790 | 0.9898 | 0.00e+00 | 5.3000 |

**最终结果**

- 最优 epoch: 2 | best_val_loss: 0.0010
- 验证集准确率: 1.0000
- 分类报告:

```
              precision    recall  f1-score   support

        通用知识     1.0000    1.0000    1.0000        26
        专业咨询     1.0000    1.0000    1.0000        72

    accuracy                         1.0000        98
   macro avg     1.0000    1.0000    1.0000        98
weighted avg     1.0000    1.0000    1.0000        98
```
- 混淆矩阵: `[[26, 0], [0, 72]]`
- 备注: 回填: 手动训练循环版; 已修正 gamma/beta -> weight/bias 映射; 验证集与训练集同分布且较简单

#### run-002-trainer — 2026-12-29 17:30:40

- **脚本**: `finetune_query_classifier_trainer.py (Trainer 版, 回填)`（模式: trainer）
- **输出模型**: `/home/user9763/models/bert_query_classifier_trainer`

**参数配置**

| 参数 | 值 |
|---|---|
| base_model | `/home/user9763/models/bert-base-chinese` |
| data_path | `/home/user9763/IT/integrated_qa_system/data/model_generic_5000.json` |
| epochs | `3` |
| batch_size | `8` |
| lr | `5e-05` |
| weight_decay | `0.01` |
| warmup_steps | `20` |
| max_length | `128` |
| val_ratio | `0.2` |
| seed | `42` |
| device | `cuda` |
| trainer | `transformers.Trainer` |
| logging_steps | `10` |
| metric_for_best_model | `eval_loss` |

**数据**

- 总样本: 486 | 类别分布: {'通用知识': 129, '专业咨询': 357}
- 训练集: 388 {'通用知识': 103, '专业咨询': 285} | 验证集: 98 {'通用知识': 26, '专业咨询': 72}

**每轮指标**

| epoch | train_loss | train_acc | val_loss | val_acc | lr | seconds |
|---|---|---|---|---|---|---|
| 1 | - | - | 0.0500 | 0.9898 | - | - |
| 2 | - | - | 0.0777 | 0.9898 | - | - |
| 3 | - | - | 0.0617 | 0.9898 | - | - |

**最终结果**

- 最优 epoch: 1 | best_val_loss: 0.0500
- 验证集准确率: 0.9898
- 分类报告:

```
              precision    recall  f1-score   support

        通用知识     1.0000    0.9615    0.9804        26
        专业咨询     0.9863    1.0000    0.9931        72

    accuracy                         0.9898        98
   macro avg     0.9932    0.9808    0.9867        98
weighted avg     0.9899    0.9898    0.9897        98
```
- 混淆矩阵: `[[25, 1], [0, 72]]`
- 备注: 回填: HF Trainer 版; 误判样本: 「运维需要学习Linux操作系统吗？」(真实=通用知识, 预测=专业咨询, p=0.9911); 训练总耗时约 37.3s

#### run-003-trainer — 2026-12-29 17:31:31

- **脚本**: `finetune_query_classifier_trainer.py`（模式: trainer）
- **输出模型**: `/home/user9763/models/bert_query_classifier_trainer`

**参数配置**

| 参数 | 值 |
|---|---|
| base_model | `/home/user9763/models/bert-base-chinese` |
| data_path | `/home/user9763/IT/integrated_qa_system/data/model_generic_5000.json` |
| epochs | `3` |
| batch_size | `8` |
| lr | `5e-05` |
| weight_decay | `0.01` |
| warmup_steps | `20` |
| max_length | `128` |
| val_ratio | `0.2` |
| seed | `42` |
| device | `cuda` |
| trainer | `transformers.Trainer` |
| logging_steps | `10` |
| metric_for_best_model | `eval_loss` |

**数据**

- 总样本: 486 | 类别分布: {'通用知识': 129, '专业咨询': 357}
- 训练集: 388 {'通用知识': 103, '专业咨询': 285} | 验证集: 98 {'通用知识': 26, '专业咨询': 72}

**每轮指标**

| epoch | train_loss | train_acc | val_loss | val_acc | lr | seconds |
|---|---|---|---|---|---|---|
| 1 | 0.2818 | - | 0.0500 | 0.9898 | 4.21e-05 | - |
| 2 | 0.0888 | - | 0.0777 | 0.9898 | 2.24e-05 | - |
| 3 | 0.0378 | - | 0.0617 | 0.9898 | 2.76e-06 | - |

**最终结果**

- 最优 epoch: 1 | best_val_loss: 0.0500
- 验证集准确率: 0.9898
- 分类报告:

```
              precision    recall  f1-score   support

        通用知识     1.0000    0.9615    0.9804        26
        专业咨询     0.9863    1.0000    0.9931        72

    accuracy                         0.9898        98
   macro avg     0.9932    0.9808    0.9867        98
weighted avg     0.9899    0.9898    0.9897        98
```
- 混淆矩阵: `[[25, 1], [0, 72]]`

### 如何基于这一版迭代到下一版

→ V2：怀疑数据量/类别均衡不足，按旧定义用 DeepSeek 做数据增强并做去重，扩到 1200 条（600/600）。

---

<a id="v2"></a>

## V2 — 数据增强 + 均衡（旧定义，1200 条 600/600）

> **标签定义**：沿用 V1 旧定义（专业咨询 = IT 培训服务咨询）；数据由原 486 + LLM 增强构成。

### 这个版本做了什么

- 先试点每类生成 100 条，发现近义重复多；改进生成 Prompt 减少生活常识、增加边界样本
- 引入去重：字面相似度（字符 bigram Jaccard ≥0.72 / SequenceMatcher ≥0.85）+ bge-m3 embedding 余弦相似度 ≥0.88；调用本机 8003 embedding 服务
- 扩充并均衡到 1200 条（通用知识 600 / 专业咨询 600），生成 model_generic_v2.jsonl；原数据与 v1 模型保留
- 用 Trainer 在 v2 上训练两轮（run-004、run-005）

### 遇到的问题

- 验证准确率 0.9750（240 条），6 条错误全部是「专业咨询 → 通用知识」，会跳过 Milvus 检索，方向危险
- 更严重：对照真实知识库 ai_data 发现旧定义跑偏——原 357 条专业咨询里按科目统计：AI/大模型约 79、Java 68、测试 67、大数据 67、运维 75，而直接命中 ai_data 文档主题词的只有约 5 条
- 原数据中 318 条是其他学科培训/学费报名/校区师资等，ai_data 两份文档（AI 课程大纲 + LLM 基础知识）根本答不了
- 增强数据本身较简单，验证集指标偏乐观

### 评测结果

- run-004/005-trainer 验证准确率 0.9750（240 条，120/120；混淆矩阵 [[120,0],[6,114]]，6 条专业→通用）

### 训练记录（runs）

#### run-004-trainer — 2026-12-29 17:44:53

- **脚本**: `finetune_query_classifier_trainer.py`（模式: trainer）
- **输出模型**: `/home/user9763/models/bert_query_classifier_trainer_v2`

**参数配置**

| 参数 | 值 |
|---|---|
| base_model | `/home/user9763/models/bert-base-chinese` |
| data_path | `/home/user9763/IT/integrated_qa_system/data/model_generic_v2.jsonl` |
| epochs | `3` |
| batch_size | `8` |
| lr | `5e-05` |
| weight_decay | `0.01` |
| warmup_steps | `20` |
| max_length | `128` |
| val_ratio | `0.2` |
| seed | `42` |
| device | `cuda` |
| trainer | `transformers.Trainer` |
| logging_steps | `10` |
| metric_for_best_model | `eval_loss` |

**数据**

- 总样本: 1200 | 类别分布: {'通用知识': 600, '专业咨询': 600}
- 训练集: 960 {'通用知识': 480, '专业咨询': 480} | 验证集: 240 {'通用知识': 120, '专业咨询': 120}

**每轮指标**

| epoch | train_loss | train_acc | val_loss | val_acc | lr | seconds |
|---|---|---|---|---|---|---|
| 1 | 0.1692 | - | 0.1171 | 0.9750 | 3.53e-05 | - |
| 2 | 0.0525 | - | 0.1746 | 0.9708 | 1.76e-05 | - |
| 3 | 0.0257 | - | 0.1185 | 0.9792 | 0.00e+00 | - |

**最终结果**

- 最优 epoch: 1 | best_val_loss: 0.1171
- 验证集准确率: 0.9750
- 分类报告:

```
              precision    recall  f1-score   support

        通用知识     0.9524    1.0000    0.9756       120
        专业咨询     1.0000    0.9500    0.9744       120

    accuracy                         0.9750       240
   macro avg     0.9762    0.9750    0.9750       240
weighted avg     0.9762    0.9750    0.9750       240
```
- 混淆矩阵: `[[120, 0], [6, 114]]`

#### run-005-trainer — 2026-12-29 17:47:50

- **脚本**: `finetune_query_classifier_trainer.py`（模式: trainer）
- **输出模型**: `/home/user9763/models/bert_query_classifier_trainer_v2`

**参数配置**

| 参数 | 值 |
|---|---|
| base_model | `/home/user9763/models/bert-base-chinese` |
| data_path | `/home/user9763/IT/integrated_qa_system/data/model_generic_v2.jsonl` |
| epochs | `3` |
| batch_size | `8` |
| lr | `5e-05` |
| weight_decay | `0.01` |
| warmup_steps | `20` |
| max_length | `128` |
| val_ratio | `0.2` |
| seed | `42` |
| device | `cuda` |
| trainer | `transformers.Trainer` |
| logging_steps | `10` |
| metric_for_best_model | `eval_loss` |

**数据**

- 总样本: 1200 | 类别分布: {'通用知识': 600, '专业咨询': 600}
- 训练集: 960 {'通用知识': 480, '专业咨询': 480} | 验证集: 240 {'通用知识': 120, '专业咨询': 120}

**每轮指标**

| epoch | train_loss | train_acc | val_loss | val_acc | lr | seconds |
|---|---|---|---|---|---|---|
| 1 | 0.1692 | - | 0.1171 | 0.9750 | 3.53e-05 | - |
| 2 | 0.0525 | - | 0.1746 | 0.9708 | 1.76e-05 | - |
| 3 | 0.0257 | - | 0.1185 | 0.9792 | 0.00e+00 | - |

**最终结果**

- 最优 epoch: 1 | best_val_loss: 0.1171
- 验证集准确率: 0.9750
- 分类报告:

```
              precision    recall  f1-score   support

        通用知识     0.9524    1.0000    0.9756       120
        专业咨询     1.0000    0.9500    0.9744       120

    accuracy                         0.9750       240
   macro avg     0.9762    0.9750    0.9750       240
weighted avg     0.9762    0.9750    0.9750       240
```
- 混淆矩阵: `[[120, 0], [6, 114]]`

### 如何基于这一版迭代到下一版

→ V3：重读 ai_data（人工智能就业课课程大纲 + LLM基础知识.pdf 12 页），把「专业咨询」重定义为可由 ai_data 两份文档回答的问题；用 LLM 审核原 486 条，保留 36 专业 / 132 通用 / 剔除 318；重建 1200 条 v3。

---

<a id="v3"></a>

## V3 — 对齐 ai_data 文档重建定义（1200 条 600/600）

> **标签定义**：专业咨询 = 可由 ai_data 两份文档（AI 课程大纲 + LLM 基础知识）回答的问题；通用知识 = 数学/代码/常识等文档未覆盖内容。

### 这个版本做了什么

- 整理知识清单 data/v3/ai_data_knowledge_outline.md（课程大纲九阶段/项目/优势 + LLM背景/语言模型/N-gram/神经网络LM/Transformer/评估指标）
- 用 DeepSeek 批量审核原始 486 条（audit_original_486.csv），再按规则人工修正为 audit_original_486_reviewed.csv：专业咨询 36 / 通用知识 132 / 剔除 318（剔除项存 excluded_other_subject_or_service.jsonl）
- 基于文档生成 564 条专业咨询；通用知识 600 = 原 132 + 复用旧增强 468 → 生成 model_generic_v3.jsonl（1200 条，600/600）
- Trainer 训练 v3（run-006）；把 8005 分类服务从旧模型切到 v3；写了 100 条模拟评测脚本并修正测试集主题偏斜（按主题均匀采样）

### 遇到的问题

- 验证集 0.9875（237/240）看起来很好，但 100 条模拟评测只有 0.8000（专业 recall 0.62，19 条专业→通用）
- 根因是标签重叠：LLM基础知识里的概念题（语言模型/Transformer/N-gram/BLEU/ROUGE/困惑度）既在知识库里、又能被通用大模型直接回答，模型把文档概念题也判成通用知识
- 两个标签混淆了「主题领域」和「是否需要检索」两个维度；模型还非常自信（p≈0.999）地判错
- 补充发现：训练通用知识里混入了 31 条 AI/ML/LLM 概念题，与专业知识在字面上高度相似，加重了混淆

### 评测结果

- run-006-trainer 验证准确率 0.9875（240 条：通用 120 专业 120；混淆矩阵 [[118,2],[1,119]]，macro F1 0.9875）
- v3 模拟 100 条测试：0.8000（49/50 通用正确，31/50 专业正确；专业→通用 19，通用→专业 1），文件：data/v3/sim_real_test_100_report.md

### 训练记录（runs）

#### run-006-trainer — 2026-12-29 18:14:20

- **脚本**: `finetune_query_classifier_trainer.py`（模式: trainer）
- **输出模型**: `/home/user9763/models/bert_query_classifier_trainer_v3`

**参数配置**

| 参数 | 值 |
|---|---|
| base_model | `/home/user9763/models/bert-base-chinese` |
| data_path | `/home/user9763/IT/integrated_qa_system/data/model_generic_v3.jsonl` |
| epochs | `3` |
| batch_size | `8` |
| lr | `5e-05` |
| weight_decay | `0.01` |
| warmup_steps | `20` |
| max_length | `128` |
| val_ratio | `0.2` |
| seed | `42` |
| device | `cuda` |
| trainer | `transformers.Trainer` |
| logging_steps | `10` |
| metric_for_best_model | `eval_loss` |

**数据**

- 总样本: 1200 | 类别分布: {'通用知识': 600, '专业咨询': 600}
- 训练集: 960 {'通用知识': 480, '专业咨询': 480} | 验证集: 240 {'通用知识': 120, '专业咨询': 120}

**每轮指标**

| epoch | train_loss | train_acc | val_loss | val_acc | lr | seconds |
|---|---|---|---|---|---|---|
| 1 | 0.3050 | - | 0.1338 | 0.9708 | 3.53e-05 | - |
| 2 | 0.0908 | - | 0.0811 | 0.9875 | 1.76e-05 | - |
| 3 | 0.0122 | - | 0.0694 | 0.9875 | 0.00e+00 | - |

**最终结果**

- 最优 epoch: 3 | best_val_loss: 0.0694
- 验证集准确率: 0.9875
- 分类报告:

```
              precision    recall  f1-score   support

        通用知识     0.9916    0.9833    0.9874       120
        专业咨询     0.9835    0.9917    0.9876       120

    accuracy                         0.9875       240
   macro avg     0.9875    0.9875    0.9875       240
weighted avg     0.9875    0.9875    0.9875       240
```
- 混淆矩阵: `[[118, 2], [1, 119]]`

### 如何基于这一版迭代到下一版

→ V4（方案 A）：消除标签重叠——专业咨询只保留「只问 AI 课程/大纲/阶段/项目/优势/就业」等必须查课程资料的问题；所有概念/原理/代码/数学/常识（包括 LLM/Transformer/N-gram/BLEU 等概念）归通用知识。

---

<a id="v4"></a>

## V4 — 方案 A（专业咨询=课程咨询，通用知识=概念/原理/常识，1200 条 600/600）

> **标签定义**：专业咨询 = 只问 AI 课程/课程大纲/阶段/项目/课程优势/新增技术/就业方向/学习路径（必须查课程资料）；通用知识 = 所有概念/原理/代码/数学/常识（包含语言模型/Transformer/N-gram/BLEU/ROUGE/困惑度/过拟合/反向传播等 AI 概念）。

### 这个版本做了什么

- 重建 v4 数据集 model_generic_v4.jsonl（1200 条，600/600）：专业咨询 600 = 原保留 36 + 基于《人工智能就业课课程大纲》新生成 564 条课程咨询（data/v4/professional_new_course_grounded.jsonl）；通用知识 600 = 复用 v3 通用知识
- 训练脚本配置切到 v4（finetune_query_classifier.py / finetune_query_classifier_trainer.py 输出到 *_v4）
- Trainer 训练 v4（run-007）：验证集 240 条（120/120），accuracy 0.9958，macro F1 0.9958，混淆矩阵 [[119,1],[0,120]]（专业咨询 120/120 全对）
- 8005 分类服务切换并重启到 v4 模型（health: model_path=/home/user9763/models/bert_query_classifier_trainer_v4）
- 写了标准 A 测试（test_v4_classifier_100.py）与多变人设测试（test_v4_classifier_100_varied.py）两套 100 条模拟评测

### 遇到的问题

- 标准 A 测试 100/100（50 课程咨询 + 50 通用含 AI 概念），但测试问法较直接，偏简单
- 多变人设 100 条测试 0.9300：6 条专业→通用全部是隐晦/省略/不出现「课程/大纲/阶段」关键词的问法（如「按阶段怎么划分」「从基础到实战几步」「学完能干啥工作」「能不能跳过前面」「是不是针对某个垂直行业」）
- 1 条通用→专业误判：TypeScript 类型系统学起来最绕的是哪部分？
- 多变测试里「隐晦/省略/错别字」人设生成返回 0/10（JSONL 格式异常），被普通题补齐，最难问法覆盖不足
- 模型仍偏依赖显式课程关键词，对省略主语的课程咨询表达泛化不足

### 评测结果

- run-007-trainer 验证准确率 0.9958（240 条；混淆矩阵 [[119,1],[0,120]]；macro avg 0.9959/0.9958/0.9958）
- v4 标准模拟 100 条：1.0000（混淆矩阵 [[50,0],[0,50]]）文件：data/v4/sim_real_test_100_report.md
- v4 多变人设模拟 100 条：0.9300（通用 P0.8909/R0.9800/F0.9333；专业 P0.9778/R0.8800/F0.9263；混淆矩阵 [[49,1],[6,44]]；macro F1 0.9298）文件：data/v4/varied_test_100_report.md

### 训练记录（runs）

#### run-007-trainer — 2026-12-29 18:27:55

- **脚本**: `finetune_query_classifier_trainer.py`（模式: trainer）
- **输出模型**: `/home/user9763/models/bert_query_classifier_trainer_v4`

**参数配置**

| 参数 | 值 |
|---|---|
| base_model | `/home/user9763/models/bert-base-chinese` |
| data_path | `/home/user9763/IT/integrated_qa_system/data/model_generic_v4.jsonl` |
| epochs | `3` |
| batch_size | `8` |
| lr | `5e-05` |
| weight_decay | `0.01` |
| warmup_steps | `20` |
| max_length | `128` |
| val_ratio | `0.2` |
| seed | `42` |
| device | `cuda` |
| trainer | `transformers.Trainer` |
| logging_steps | `10` |
| metric_for_best_model | `eval_loss` |

**数据**

- 总样本: 1200 | 类别分布: {'通用知识': 600, '专业咨询': 600}
- 训练集: 960 {'通用知识': 480, '专业咨询': 480} | 验证集: 240 {'通用知识': 120, '专业咨询': 120}

**每轮指标**

| epoch | train_loss | train_acc | val_loss | val_acc | lr | seconds |
|---|---|---|---|---|---|---|
| 1 | 0.1403 | - | 0.0364 | 0.9917 | 3.53e-05 | - |
| 2 | 0.0147 | - | 0.0444 | 0.9917 | 1.76e-05 | - |
| 3 | 0.0045 | - | 0.0313 | 0.9958 | 0.00e+00 | - |

**最终结果**

- 最优 epoch: 3 | best_val_loss: 0.0313
- 验证集准确率: 0.9958
- 分类报告:

```
              precision    recall  f1-score   support

        通用知识     1.0000    0.9917    0.9958       120
        专业咨询     0.9917    1.0000    0.9959       120

    accuracy                         0.9958       240
   macro avg     0.9959    0.9958    0.9958       240
weighted avg     0.9959    0.9958    0.9958       240
```
- 混淆矩阵: `[[119, 1], [0, 120]]`

### 如何基于这一版迭代到下一版

→ V4.1（待做）：不把多变测试集用于训练；按 6 个漏判模式补充隐晦/省略课程关键词的课程咨询训练样本（如「一共几个阶段」「能不能跳过前面」「学完能投啥岗」），并补充技术学习/职业发展类通用知识负样本（如 TypeScript 学习问题）；重训后用同一份多变 100 条测试集复测，目标专业 recall ≥0.95。

---
