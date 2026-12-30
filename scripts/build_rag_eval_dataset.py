# 该脚本用于: 构建 RAGAS 评估数据集.
# 输入: 30 条金标准问题 (question + ground_truth), 默认来自原项目 rag_evaluate_data.json
# 处理: 用当前项目真实链路 (query 改写 -> 分类 -> 策略选择 -> 检索 -> 生成) 逐条跑出 answer + contexts
# 输出:
#   1) data/eval/rag_eval_golden_30.json      金标准问题副本 (id, question, ground_truth)
#   2) data/eval/rag_eval_run_details.json    完整运行明细 (含分类/策略/改写后问题/元数据/耗时等)
#   3) data/eval/ragas_eval_dataset.json      RAGAS 可直接使用的数据集 (question/answer/contexts/ground_truth)

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from openai import OpenAI

from base.config import config as conf
from base.logger import logger
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.vector_store import VectorStore

# 默认金标准来源: 原项目 30 条评估问题 (question + ground_truth)
DEFAULT_GOLDEN_SOURCE = Path(
    "/home/user9763/IT/integrated_qa_system_original/rag_qa/rag_assessment/rag_evaluate_data.json"
)
EVAL_DIR = _PROJECT_ROOT / "data" / "eval"
GOLDEN_COPY_PATH = EVAL_DIR / "rag_eval_golden_30.json"
DETAILS_PATH = EVAL_DIR / "rag_eval_run_details.json"
RAGAS_DATASET_PATH = EVAL_DIR / "ragas_eval_dataset.json"


def load_or_create_golden(golden_path: str | None = None) -> list[dict]:
    """加载金标准问题; 若指向原项目文件, 只保留必要字段并复制到本项目 data/eval."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    if golden_path:
        path = Path(golden_path)
        if not path.exists():
            raise FileNotFoundError(f"找不到指定的金标准文件: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        source = DEFAULT_GOLDEN_SOURCE
        if source.exists():
            raw = json.loads(source.read_text(encoding="utf-8"))
            # 默认 30 条金标准复制到 data/eval (保留原格式, 只留必要字段)
            golden_30 = [
                {
                    "id": idx,
                    "question": str(item["question"]),
                    "ground_truth": str(item.get("ground_truth", "")),
                }
                for idx, item in enumerate(raw, start=1)
            ]
            GOLDEN_COPY_PATH.write_text(
                json.dumps(golden_30, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            logger.info(f"已从 {source} 加载 {len(golden_30)} 条金标准, 并保存到 {GOLDEN_COPY_PATH}")
            return golden_30
        if GOLDEN_COPY_PATH.exists():
            raw = json.loads(GOLDEN_COPY_PATH.read_text(encoding="utf-8"))
            logger.info(f"使用本地金标准副本 {GOLDEN_COPY_PATH}, 共 {len(raw)} 条")
        else:
            raise FileNotFoundError(
                f"找不到金标准文件: {source} 和 {GOLDEN_COPY_PATH} 都不存在"
            )

    # 保留 id/question/ground_truth 以及可选的来源元信息 (origin/source_parent_id/source_quote 等)
    golden = []
    for idx, item in enumerate(raw, start=1):
        entry = {
            "id": int(item.get("id", idx)),
            "question": str(item["question"]),
            "ground_truth": str(item.get("ground_truth", "")),
        }
        for key in ("origin", "original_id", "source_parent_id", "source_article_id", "source_quote"):
            if key in item:
                entry[key] = item[key]
        golden.append(entry)
    logger.info(f"加载金标准 {len(golden)} 条")
    return golden


def make_call_llm():
    """构造 DeepSeek LLM 调用函数 (与 rag_qa/main.py 保持一致, 关闭思考过程)."""
    client = OpenAI(api_key=conf.LLM_API_KEY, base_url=conf.LLM_BASE_URL)

    def call_llm(prompt: str) -> str:
        try:
            extra_body = {"thinking": {"type": conf.LLM_THINKING}} if conf.LLM_THINKING else None
            completion = client.chat.completions.create(
                model=conf.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手."},
                    {"role": "user", "content": prompt},
                ],
                temperature=conf.LLM_TEMPERATURE,
                extra_body=extra_body,
            )
            if completion.choices and completion.choices[0].message:
                return completion.choices[0].message.content
            logger.error("LLM API 调用返回无效响应或空消息")
            return "错误: LLM返回无效响应"
        except Exception as e:
            logger.error(f"LLM API 调用失败: {e}")
            return f"错误: 调用LLM失败 - {e}"

    return call_llm


def build_stats(items: list[dict], total_golden: int) -> dict:
    """统计构建结果与 RAGAS 入选/排除情况."""
    ragas_included = [
        item for item in items
        if item.get("category") == "专业咨询" and item.get("contexts")
    ]
    excluded = [
        {
            "id": item["id"],
            "question": item["question"],
            "reason": (
                "类别不是专业咨询" if item.get("category") != "专业咨询"
                else "专业咨询但没有检索到上下文"
            ),
        }
        for item in items
        if not (item.get("category") == "专业咨询" and item.get("contexts"))
    ]
    return {
        "total_golden": total_golden,
        "completed": len(items),
        "ragas_included": len(ragas_included),
        "excluded_count": len(excluded),
        "excluded": excluded,
        "by_category": dict(Counter(item.get("category") for item in items)),
        "by_strategy": dict(
            Counter(item.get("strategy") or "无(通用知识)" for item in items)
        ),
    }


def write_details(items: list[dict], golden: list[dict], source_filter: str) -> dict:
    """写入完整运行明细 (先写临时文件再替换, 避免中途损坏)."""
    items_sorted = sorted(items, key=lambda x: x["id"])
    payload = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "llm_model": conf.LLM_MODEL,
        "source_filter": source_filter,
        "stats": build_stats(items_sorted, len(golden)),
        "items": items_sorted,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = DETAILS_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(DETAILS_PATH)
    return payload


def build_ragas_dataset(details_payload: dict) -> list[dict]:
    """把明细转换为 RAGAS 评估数据集: 只保留专业咨询且有检索上下文的样本."""
    ragas_records = []
    for item in details_payload["items"]:
        if item.get("category") != "专业咨询" or not item.get("contexts"):
            continue
        ragas_records.append(
            {
                "question": item["question"],
                "answer": item["answer"],
                "contexts": item["contexts"],
                "ground_truth": item["ground_truth"],
            }
        )
    return ragas_records


def main():
    parser = argparse.ArgumentParser(description="Build RAGAS evaluation dataset from current RAG pipeline")
    parser.add_argument("--golden", type=str, default=None, help="金标准 JSON 路径")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条 (调试用)")
    parser.add_argument("--resume", action="store_true", help="复用已有 details 中已完成的条目")
    parser.add_argument("--source-filter", type=str, default="ai", help="检索来源过滤条件")
    parser.add_argument("--sleep", type=float, default=0.2, help="每条之间等待秒数")
    args = parser.parse_args()

    golden = load_or_create_golden(args.golden)
    golden_display = args.golden if args.golden else str(GOLDEN_COPY_PATH)
    if args.limit:
        golden = golden[: args.limit]

    # 读取已完成条目 (resume 模式)
    completed_by_question: dict[str, dict] = {}
    if args.resume and DETAILS_PATH.exists():
        old = json.loads(DETAILS_PATH.read_text(encoding="utf-8"))
        for item in old.get("items", []):
            completed_by_question[item["question"]] = item
        logger.info(f"resume: 已有 {len(completed_by_question)} 条结果可复用")

    # 初始化当前项目真实链路
    logger.info("初始化 VectorStore 与 RAGSystem ...")
    vector_store = VectorStore(
        collection_name=conf.MILVUS_COLLECTION_NAME,
        host=conf.MILVUS_HOST,
        port=conf.MILVUS_PORT,
        database=conf.MILVUS_DATABASE_NAME,
    )
    rag_system = RAGSystem(vector_store, make_call_llm())

    items_by_id: dict[int, dict] = {}
    for idx, entry in enumerate(golden, start=1):
        item_id = int(entry.get("id", idx))
        question = entry["question"]
        ground_truth = entry["ground_truth"]

        if question in completed_by_question:
            items_by_id[item_id] = completed_by_question[question]
            print(f"[{idx}/{len(golden)}] SKIP (resume): {question}")
            continue

        start_time = time.time()
        print(f"[{idx}/{len(golden)}] 运行: {question}")
        try:
            result = rag_system.generate_answer(
                question,
                source_filter=args.source_filter,
                return_details=True,
            )
            latency = time.time() - start_time
            item = {
                "id": item_id,
                "question": question,
                "ground_truth": ground_truth,
                "answer": result.get("answer", ""),
                "contexts": result.get("contexts", []),
                "context_metadata": result.get("context_metadata", []),
                "category": result.get("category"),
                "strategy": result.get("strategy"),
                "rewritten_query": result.get("rewritten_query"),
                "latency_sec": round(latency, 3),
            }
            for key in ("origin", "original_id", "source_parent_id", "source_article_id", "source_quote"):
                if key in entry:
                    item[key] = entry[key]
        except Exception as e:
            latency = time.time() - start_time
            logger.error(f"评估样本运行失败: {question} -> {e}")
            item = {
                "id": item_id,
                "question": question,
                "ground_truth": ground_truth,
                "answer": "",
                "contexts": [],
                "context_metadata": [],
                "category": None,
                "strategy": None,
                "rewritten_query": question,
                "latency_sec": round(latency, 3),
                "error": str(e),
            }

        items_by_id[item_id] = item
        # 每跑完一条就保存明细, 防止中途超时/中断丢进度
        write_details(list(items_by_id.values()), golden, args.source_filter)
        print(
            f"    -> category={item['category']} strategy={item['strategy']} "
            f"contexts={len(item['contexts'])} latency={item['latency_sec']}s"
        )
        if args.sleep > 0:
            time.sleep(args.sleep)

    details_payload = write_details(list(items_by_id.values()), golden, args.source_filter)
    ragas_records = build_ragas_dataset(details_payload)
    RAGAS_DATASET_PATH.write_text(
        json.dumps(ragas_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stats = details_payload["stats"]
    print("\n========== 评估数据集构建完成 ==========")
    print(f"金标准总数: {stats['total_golden']}")
    print(f"已完成: {stats['completed']}")
    print(f"RAGAS 入选: {stats['ragas_included']}")
    print(f"排除: {stats['excluded_count']} -> {stats['excluded']}")
    print(f"分类分布: {stats['by_category']}")
    print(f"策略分布: {stats['by_strategy']}")
    print(f"金标准文件: {golden_display}")
    print(f"运行明细: {DETAILS_PATH}")
    print(f"RAGAS 数据集: {RAGAS_DATASET_PATH}")


if __name__ == "__main__":
    main()
