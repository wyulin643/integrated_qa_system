# Integrated QA System（EduRAG 综合问答系统）

基于 **BM25 FAQ 检索 + BERT 意图分类 + Query 改写 + 混合向量检索 + 重排序 + 大模型生成 + 对话记忆** 的综合问答系统，面向 AI 学科课程咨询与通用知识问答场景。

- 仓库地址：<https://github.com/wyulin643/integrated_qa_system>
- 大模型：DeepSeek（OpenAI 兼容接口）
- Embedding：bge-m3（本地 8003 服务，dense + sparse）
- Rerank：bge-reranker-large（本地 8004 服务）
- 向量库：Milvus
- FAQ 检索：MySQL + Redis + rank_bm25
- 对话记忆：Redis 短期记忆 + MySQL 长期摘要

---

## 1. 整体流程

```text
用户问题
  │
  ▼
BM25 FAQ 搜索（MySQL faq 表 + Redis 缓存）
  ├─ 命中 → 直接返回 FAQ 答案 → 写入对话记忆
  └─ 未命中
       │
       ▼
  Query 改写（结合对话历史 / 长期摘要，检索前独立改写）
       │
       ▼
  BERT 意图分类（V4：通用知识 / 专业咨询）
       ├─ 通用知识 → 直接调用 LLM 回答 → 写入对话记忆
       └─ 专业咨询
            │
            ▼
       检索策略选择：直接检索 / 假设问题检索（HyDE）/ 子查询检索 / 回溯问题检索
            │
            ▼
       Query 变换（仅 HyDE / 子查询 / 回溯策略内部执行）
            │
            ▼
       Milvus 混合检索（dense + sparse，权重 0.6 : 0.4，TopK=5）
            │
            ▼
       MySQL doc_parents 回表取父文档 → bge-reranker 重排（Top 2）
            │
            ▼
       拼接上下文 + 历史摘要/最近对话 → RAG Prompt → DeepSeek 生成答案
            │
            ▼
       写入对话记忆（Redis 短期 + MySQL 长期摘要）
```

> 术语约定：
> - **Query 改写**：检索前、结合对话历史消解指代和省略，输出 standalone query。
> - **Query 变换**：检索策略内部的单条 query 加工，包括 HyDE、子查询、回溯问题。

---

## 2. 核心模块

### 2.1 FAQ BM25 搜索（`mysql_qa/`）

- 数据：MySQL `subjects_kg.faq`（463 条，Python / JAVA 学科）
- 分词：jieba + 小写
- 算法：`rank_bm25.BM25Okapi`
- 判定：softmax 最高分 ≥ `faq_similarity_threshold`（0.85），且 query 核心词覆盖率 ≥ `faq_min_token_coverage`（0.8）
- 缓存：Redis 缓存 FAQ 原始问题、分词结果和 `answer:{query}` 答案
- 入口：`python -m mysql_qa.main`

### 2.2 BERT 意图分类（`rag_qa/core/query_classifier.py` + `classifier_service/`）

- 模型：`bert-base-chinese` + `BertForSequenceClassification(num_labels=2)`
- 分类：
  - **专业咨询**：AI 课程、大纲、阶段、项目、优势、就业等必须查课程资料的问题
  - **通用知识**：概念、原理、代码、数学、常识（含 LLM / Transformer 等概念）
- 服务化：FastAPI 8005，`POST /classify`，启动时预热模型
- 本地回退：8005 不可用时加载本地模型
- 当前模型：V4（`/home/user9763/models/bert_query_classifier_trainer_v4`）
- 训练日志与版本记录：[logs/training_log.md](logs/training_log.md)、[logs/version_notes.json](logs/version_notes.json)

### 2.3 Query 改写（`rag_qa/core/query_rewriter.py`）

- 发生在分类、策略选择、检索之前；
- 输入：当前 query + 长期摘要 + 最近对话历史；
- 作用：消解「它 / 这个 / 那门课」等指代，补全省略信息；
- 无历史且无摘要时不调用 LLM，直接返回原 query；
- LLM 失败或输出为空时兜底返回原 query。

### 2.4 检索策略与 Query 变换（`strategy_selector.py` + `rag_system.py`）

四种策略：

1. **直接检索**：直接使用 query 进行混合检索
2. **假设问题检索（HyDE）**：LLM 生成假设答案后再检索
3. **子查询检索**：复杂问题拆成多个子问题分别检索后合并去重
4. **回溯问题检索**：复杂问题简化成短问题后再检索

策略选择失败时默认走「直接检索」。

### 2.5 混合检索与重排（`rag_qa/core/vector_store.py`）

- 集合：Milvus `edurag_docs`（当前 2 篇文档 → 18 个父块 → 98 个子块）
- 检索：bge-m3 dense + sparse 混合检索，`WeightedRanker(dense_weight, sparse_weight)`
- 默认权重：`dense_weight=0.6`、`sparse_weight=0.4`（配置在 `config.ini`）
- 父文档回表：MySQL `doc_parents`
- 重排：bge-reranker-large，默认取 Top 2（`CANDIDATE_M = rerank top_n`）

### 2.6 对话记忆（`rag_qa/core/memory.py`）

- **Redis 短期记忆**
  - Key：`chat:history:{user_id}:{session_id}`
  - List，每轮一条 JSON：`{round_id, question, answer, ts}`
  - 最多保留 50 轮，TTL 默认 7 天
- **MySQL 长期摘要**
  - 表：`chat_summary(user_id, session_id, summary, covered_until, ...)`
  - 唯一键：`(user_id, session_id)`
- **压缩规则**
  - 当窗口轮数 > 50 或 token 估算 > 4000 时触发；
  - 对整个窗口做滚动摘要（旧摘要 + 窗口内未摘要过的轮次）；
  - 摘要写入 MySQL 成功后再 `LTRIM` Redis，只保留当前窗口最新一半；
  - 摘要失败/为空时不裁剪 Redis，避免丢历史；
  - `covered_until` 记录已摘要到的 `round_id`，保证幂等。
- 每次生成时读取最近 5 轮、token 预算 1500（可在 `[memory]` 配置）

### 2.7 RAGAS 评估（`scripts/run_ragas_eval.py`）

- 数据集：`data/eval/ragas_eval_dataset.json`（100 条专业咨询样本）
- 金标准：`data/eval/rag_eval_golden_100.json`
  - 原课程 30 条评估问题中 29 条专业咨询 + 71 条基于课程资料生成并通过原文引用核验 / 去重 / 分类器过滤的新问题
- RAGAS 版本：0.2.6
- 裁判 LLM：DeepSeek
- 评估 embedding：本地 8003 bge-m3
- 指标：
  - `faithfulness`（忠实度）
  - `answer_relevancy`（答案相关性）
  - `context_precision`（上下文精确率）
  - `context_recall`（上下文召回率）

最近一次 100 条评估结果（6:4 权重，详情见 [logs/ragas_eval_report.md](logs/ragas_eval_report.md)）：

| 指标 | 平均分 |
|---|---:|
| faithfulness | 0.9636 |
| answer_relevancy | 0.9587 |
| context_precision | 0.9450 |
| context_recall | 0.9800 |

历史数据与实验版本记录见 [logs/experiment_log.md](logs/experiment_log.md)；混合检索权重对比见 [data/eval/experiments/weight_comparison.md](data/eval/experiments/weight_comparison.md)。

---

## 3. 目录结构

```text
integrated_qa_system/
├── base/
│   ├── config.py               # 读取 config.ini + 环境变量
│   └── logger.py               # 日志（控制台 + 滚动文件）
├── classifier_service/         # BERT 分类器 FastAPI 服务（8005）
│   ├── app/main.py
│   └── scripts/start.sh / stop.sh
├── config.example.ini          # 配置模板（复制为 config.ini 使用）
├── data/
│   ├── model_generic_*.jsonl   # V1~V4 分类训练数据
│   ├── v3/ v4/                 # 数据审计、生成与分类测试结果
│   └── eval/                   # RAGAS 100 条数据集与评估结果
├── logs/
│   ├── training_log.md         # 分类器 V1~V4 迭代记录
│   ├── version_notes.json
│   ├── training_log.jsonl
│   └── ragas_eval_report.md    # RAGAS 评估报告
├── mysql_qa/                   # FAQ 检索（BM25 + MySQL + Redis）
│   ├── cache/redis_client.py
│   ├── db/mysql_client.py
│   ├── retrieval/bm25_search.py
│   ├── utils/preprocess.py
│   └── main.py
├── rag_qa/
│   ├── core/
│   │   ├── memory.py           # Redis + MySQL 对话记忆
│   │   ├── prompts.py          # 所有 Prompt 模板
│   │   ├── query_classifier.py # BERT 分类器封装
│   │   ├── query_rewriter.py   # 检索前 Query 改写
│   │   ├── rag_system.py       # RAG 主流程
│   │   ├── strategy_selector.py# 检索策略选择
│   │   └── vector_store.py     # Milvus 混合检索 + rerank
│   └── main.py                 # 交互式问答入口
├── scripts/                    # 训练、数据构建、评估脚本
├── requirements.txt
└── README.md
```

---

## 4. 环境要求与服务

### 4.1 基础中间件

- Python 3.10+（本项目开发环境：conda env `EduRAG`）
- MySQL：`127.0.0.1:3306`，库 `subjects_kg`
  - 表：`faq`、`doc_parents`、`articles`、`conversations`、`chat_summary`
- Redis：`127.0.0.1:6379`
- Milvus：`127.0.0.1:19530`
  - 集合：`edurag_docs`（知识库）、`faq_questions`（EduRAG 原有 FAQ 向量集合）

### 4.2 模型服务

| 服务 | 端口 | 说明 |
|---|---:|---|
| embedding_service | 8003 | bge-m3，`POST /embed` 返回 dense + sparse |
| rerank_service | 8004 | bge-reranker-large，`POST /rerank` |
| classifier_service | 8005 | BERT V4，`POST /classify` |

启动示例（按本机目录调整）：

```bash
# 启动 EduRAG 的 embedding / rerank 服务
/home/user9763/IT/EduRAG/embedding_service/scripts/start.sh
/home/user9763/IT/EduRAG/rerank_service/scripts/start.sh

# 启动本项目的分类器服务（默认加载 v4 模型）
./classifier_service/scripts/start.sh
```

---

## 5. 快速开始

### 5.1 安装依赖

```bash
pip install -r requirements.txt
```

### 5.2 配置

```bash
cp config.example.ini config.ini
```

编辑 `config.ini`：

- `[mysql] password`：填写本机 MySQL 密码；
- 模型文件路径按本机实际路径调整；
- `[llm] api_key` 留空，通过环境变量 `DEEPSEEK_API_KEY` 或 `.env` 提供（也可以在 `config.ini` 中填写，但不要提交到 Git）。

### 5.3 启动问答

```bash
# 完整交互入口：FAQ 优先，未命中走 RAG
python rag_qa/main.py

# 只运行 BM25 FAQ 搜索
python -m mysql_qa.main
```

交互模式可用环境变量指定会话：

```bash
CHAT_USER_ID=local_user CHAT_SESSION_ID=demo_session python rag_qa/main.py
```

### 5.4 构建/重跑 RAGAS 评估

```bash
# 1) 用当前链路对 100 条金标准生成 answer + contexts
python scripts/build_rag_eval_dataset.py --golden data/eval/rag_eval_golden_100.json

# 2) 运行 RAGAS 评估
python scripts/run_ragas_eval.py
```

输出：

- `data/eval/rag_eval_run_details.json`：逐样本运行明细
- `data/eval/ragas_eval_dataset.json`：RAGAS 输入数据集
- `data/eval/ragas_eval_results.json`：逐样本 + 平均分结果
- `data/eval/ragas_eval_per_sample.csv`
- `logs/ragas_eval_report.md`

---

## 6. 分类器训练与迭代记录

训练脚本：

- `scripts/finetune_query_classifier.py`：手动 PyTorch 训练循环
- `scripts/finetune_query_classifier_trainer.py`：HuggingFace Trainer 版本
- `scripts/training_logger.py`：自动写入训练日志并重建 Markdown

V1 → V4 的版本变化、遇到的问题、评估结果和下一步计划见 [logs/training_log.md](logs/training_log.md)。

分类器 V4 评估概览：

- 验证集 accuracy：0.9958
- 标准 100 条模拟测试：1.0000
- 多变人设 100 条测试：0.9300（隐晦/省略课程问法仍有漏判，计划在 V4.1 补数据）

---

## 7. 数据说明

- `data/v3/`：按 ai_data 文档重新审计原始数据、生成文档依据专业咨询数据；
- `data/v4/`：方案 A（专业咨询 = AI 课程咨询；通用知识 = 概念/原理/代码/常识）的数据与测试结果；
- `data/eval/`：
  - `rag_eval_golden_30.json`：原项目 30 条金标准副本；
  - `rag_eval_golden_100.json`：扩展后的 100 条专业咨询金标准；
  - `ragas_eval_dataset.json`：100 条 RAGAS 评估输入；
  - `ragas_eval_results.json`：最近一次评估结果。

课程原始资料（`LLM基础知识.pdf`、`人工智能就业课课程大纲.docx/.md`、`JP学科知识问答.csv`）位于本地课程资料目录，不随仓库提交大文件模型；本仓库保留处理后的数据与评估产物。

---

## 8. 备注

- `config.ini`、`.env`、`*.log`、`*.pid`、`__pycache__/` 已加入 `.gitignore`，不会提交到 GitHub；
- 本地配置请提交 `config.example.ini`，不要提交真实密码或 API Key；
- 修改检索权重、切块、Prompt 或策略后，建议重新构建 100 条评估数据并重跑 RAGAS，保证同一基线可比。
