# 项目进度与待办日志

> 用途：记录项目各模块完成状态、每日完成事项和下一步计划。
> 相关日志：
> - 实验与数据版本：[logs/experiment_log.md](experiment_log.md)
> - 分类器训练明细：[logs/training_log.md](training_log.md)
> - RAGAS 评估报告：[logs/ragas_eval_report.md](ragas_eval_report.md)

---

## 1. 模块进度总表

| 模块 | 状态 | 说明 | 关联文件 |
|---|---|---|---|
| 基础配置 / 日志 | ✅ 已完成 | 读取 `config.ini` + 环境变量；双输出日志 | `base/config.py`、`base/logger.py` |
| BM25 FAQ 搜索 | ✅ 已完成 | MySQL `faq` 463 条 + Redis + jieba + BM25；softmax 0.85 + 核心词覆盖率 0.80 | `mysql_qa/` |
| BERT 意图分类 | ✅ 已完成 | V4 模型，FastAPI 8005 服务 + 本地回退 | `rag_qa/core/query_classifier.py`、`classifier_service/` |
| Query 改写 | ✅ 已完成 | 检索前结合 `summary + history`，消解指代/补全省略 | `rag_qa/core/query_rewriter.py` |
| Query 变换 / 策略选择 | ✅ 已完成 | 直接检索 / HyDE / 子查询 / 回溯问题 | `rag_qa/core/strategy_selector.py`、`rag_system.py` |
| 混合检索 + rerank | ✅ 已完成 | Milvus dense+sparse（6:4），MySQL 父块回表，bge-reranker Top 2 | `rag_qa/core/vector_store.py` |
| 对话记忆 | ✅ 已完成 | Redis 短期（50 轮）+ MySQL `chat_summary` 滚动摘要，保留最新一半 | `rag_qa/core/memory.py` |
| RAGAS 评估 | ✅ 已完成 | 100 条金标准；RAGAS 0.2.6 + DeepSeek + bge-m3；已做 6:4 / 7:3 权重实验 | `scripts/run_ragas_eval.py`、`data/eval/` |
| 分类器训练与实验日志 | ✅ 已完成 | V1~V4 训练记录、100 条标准/多变测试、实验总日志 | `logs/training_log.md`、`logs/experiment_log.md` |
| FastAPI 基础接口 | ✅ 已完成（待提交） | `/health`、`/api/sources`、`/api/create_session`、`/api/query`、会话历史接口；8006 端口 | `app.py`、`rag_qa/service.py` |
| FastAPI 教学 | 🚧 进行中 | 第 1 节最小应用已完成；后续按请求参数 → 响应/异常 → 依赖/生命周期 → 流式/测试推进 | `/home/user9763/IT/EduStudy/fastapi_demo/` |
| WebSocket 流式接口 | ❌ 待做 | 原项目 `/api/stream` 的逐 token 流式输出 | 计划放入 `app.py` |
| 文档处理与知识入库 | ❌ 待做 | 文档加载、OCR、中文切分、写入 MySQL + Milvus | 原项目 `document_processor.py`、`edu_document_loaders/`、`edu_text_spliter/` |
| 前端聊天页面 | ❌ 待做 | 原项目 `static/index.html`、`static/src/App.jsx` | 暂无 |
| 会话历史归档 | 🚧 部分完成 | Redis/摘要查询与清空接口已有；原项目 `conversations` 表归档未接 | `rag_qa/core/memory.py`、`app.py` |
| FAQ CSV 导入脚本 | ❌ 待做 | 当前只有 `faq` 表读取，缺少 CSV 重建/导入 | `mysql_qa/db/mysql_client.py` |
| 未使用数据盘点 | ✅ 已完成 | 发现 `完整数据.txt` 1342 条未使用分类数据、Milvus `faq_questions` 463 条闲置向量 | `logs/experiment_log.md` |

---

## 2. 今日完成（2026-12-30）

| 事项 | 结果 / 指标 | 产物 |
|---|---|---|
| Query 改写实现与接入 | 多轮「那学制呢？」可改写为「AI学科的学制是多少？」 | `rag_qa/core/query_rewriter.py`、`prompts.py`、`rag_system.py` |
| BM25 FAQ 实现与主流程接入 | FAQ 命中、未命中、缓存均验证；增加核心词覆盖率防误命中 | `mysql_qa/`、`rag_qa/main.py` |
| 对话记忆 | Redis 短期 + MySQL 长期摘要；压缩/幂等/失败不裁剪测试通过 | `rag_qa/core/memory.py`、`config.ini [memory]` |
| RAGAS 评估体系 | 30 → 100 条金标准；RAGAS 4 指标跑通 100/100 有效样本 | `scripts/build_rag_eval_dataset.py`、`scripts/run_ragas_eval.py` |
| 混合检索权重实验 | 6:4（当前）RAGAS：0.9636 / 0.9587 / 0.9450 / 0.9800；7:3：0.9325 / 0.9604 / 0.9450 / 0.9800 | `data/eval/experiments/` |
| 项目工程化 | 初始化 Git、`.gitignore`、`config.example.ini`、README、实验日志；推送 GitHub | GitHub `wyulin643/integrated_qa_system`，远端 `cf887db` |
| FastAPI 问答接口 | 6 个接口 curl 实测通过（FAQ/通用/RAG/多轮/历史/删除） | `app.py`、`rag_qa/service.py` |
| FastAPI 教学 | 完成第 1 节最小应用 demo | `/home/user9763/IT/EduStudy/fastapi_demo/demo01_hello.py` |

---

## 3. 明日计划（2026-12-31）

| 优先级 | 任务 | 验收标准 | 状态 |
|---|---|---|---|
| P0 | 继续 FastAPI 教学第 2~4 节 | 能独立写路径参数、查询参数、POST JSON + Pydantic、`response_model`、`HTTPException`、`Depends`/`lifespan` | 待做 |
| P0 | FastAPI 代码 review + 提交 | `app.py`、`rag_qa/service.py` 提交并更新 README API 说明 | 待做 |
| P0 | 增加 WebSocket `/api/stream` 流式输出 | 客户端可逐 token 收到回答；模拟原项目 `new_main` 流式体验 | 待做 |
| P1 | `top_k=5 → 10/20` 检索实验 | 重新跑 100 条 RAGAS，对比 context_precision/recall（重点看 id=43） | 待做 |
| P1 | rerank 分数阈值 / 相对截断实验 | context_precision 提升且 context_recall 不明显下降 | 待做 |
| P1 | 策略选择优化（减少 HyDE 跑偏） | id=24 类问题检索命中正确阶段内容 | 待做 |
| P1 | 收紧 `rag_prompt` 提升 faithfulness | 100 条 RAGAS faithfulness 提升，answer_relevancy 不下降 | 待做 |
| P2 | 实现文档处理与入库流程 | 可加载 PDF/DOCX/MD/PPT/图片，切分后写入 MySQL + Milvus | 待做 |
| P2 | 前端页面 / `conversations` 归档 / FAQ CSV 导入 / V4.1 分类数据审核 | 按后续排期推进 | 待做 |

---

## 4. 每日记录模板

```markdown
## YYYY-MM-DD

### 今日完成
| 事项 | 结果 / 指标 | 产物 / commit |
|---|---|---|

### 明日计划
| 优先级 | 任务 | 验收标准 | 状态 |
|---|---|---|---|
```

---

## 5. 当前运行状态

- 本地服务：MySQL 3306、Redis 6379、Milvus 19530、embedding 8003、rerank 8004、classifier 8005 均已启动；
- FastAPI 问答服务：`http://127.0.0.1:8006`，PID 在 `logs/api.pid`，Swagger：`http://127.0.0.1:8006/docs`；
- 当前检索权重：`dense_weight=0.6`、`sparse_weight=0.4`（6:4）；
- 待提交文件：`app.py`、`rag_qa/service.py`、`logs/project_progress.md`。
