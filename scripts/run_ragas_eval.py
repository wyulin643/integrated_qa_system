# 该脚本用于: 使用 RAGAS 0.2.6 评估当前项目的 RAG 效果.
# 参考原项目 rag_qa/rag_assessment/rag_as.py 的 4 个核心指标:
#   生成部分: faithfulness(忠实度), answer_relevancy(答案相关性)
#   检索部分: context_precision(上下文精确率), context_recall(上下文召回率)
# 适配本机环境:
#   - 裁判 LLM: DeepSeek (OpenAI 兼容接口, 关闭 thinking)
#   - 评估 embedding: 本地 8003 bge-m3 服务 (/embed 返回 dense) 包装成 LangChain Embeddings
#   - 评估数据集: data/eval/ragas_eval_dataset.json (由 build_rag_eval_dataset.py 生成)

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import requests
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

from base.config import config as conf
from base.logger import logger

DEFAULT_DATASET = _PROJECT_ROOT / "data" / "eval" / "ragas_eval_dataset.json"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "data" / "eval"
REPORT_PATH = _PROJECT_ROOT / "logs" / "ragas_eval_report.md"

# RAGAS 指标列名 -> 我们报告里统一使用的名称
METRIC_COLUMN_MAP = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
}
TARGET_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


class BgeM3ApiEmbeddings(Embeddings):
    """把本地 8003 bge-m3 /embed 服务包装成 LangChain Embeddings, 供 RAGAS 计算语义相似度."""

    def __init__(self, base_url: str, endpoint: str = "/embed", timeout: int = 60):
        self.url = base_url.rstrip("/") + "/" + endpoint.lstrip("/")
        self.timeout = timeout

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = requests.post(self.url, json={"texts": list(texts)}, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            dense = data.get("dense")
            if not isinstance(dense, list) or len(dense) != len(texts):
                raise ValueError(
                    f"embedding 服务返回格式异常: 期望 {len(texts)} 条 dense, "
                    f"实际 keys={list(data.keys())}"
                )
            return dense
        except Exception as e:
            logger.error(f"调用 bge-m3 embedding 服务失败: {e}")
            raise

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # 分批请求, 避免一次传入过多文本
        results: list[list[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            results.extend(self._embed(texts[i : i + batch_size]))
        return results

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def build_ragas_llm():
    """构建 RAGAS 裁判 LLM: DeepSeek (ChatOpenAI 兼容) -> RAGAS wrapper."""
    extra_body = {"thinking": {"type": conf.LLM_THINKING}} if conf.LLM_THINKING else None
    chat_llm = ChatOpenAI(
        model=conf.LLM_MODEL,
        api_key=conf.LLM_API_KEY,
        base_url=conf.LLM_BASE_URL,
        temperature=0,
        max_tokens=conf.LLM_MAX_TOKENS,
        timeout=180,
        max_retries=3,
        extra_body=extra_body,
    )
    return LangchainLLMWrapper(chat_llm)


def build_ragas_embeddings():
    """构建 RAGAS 评估 embedding: 本机 8003 bge-m3 服务."""
    api_embeddings = BgeM3ApiEmbeddings(
        base_url=conf.EMBEDDING_BASE_URL,
        endpoint=conf.EMBEDDING_ENDPOINT,
    )
    return LangchainEmbeddingsWrapper(api_embeddings)


def load_eval_records(dataset_path: Path, limit: int | None = None) -> list[dict]:
    """读取 RAGAS 评估数据集; 若不存在, 提示先构建."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"找不到评估数据集: {dataset_path}\n"
            "请先运行: python scripts/build_rag_eval_dataset.py"
        )
    records = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit:
        records = records[:limit]
    return records


def load_golden_id_map() -> dict[str, int]:
    """从运行明细中加载 question -> 原始金标准 id 的映射 (排除通用知识样本后顺序会变)."""
    details_path = DEFAULT_OUTPUT_DIR / "rag_eval_run_details.json"
    if not details_path.exists():
        return {}
    try:
        details = json.loads(details_path.read_text(encoding="utf-8"))
        return {item["question"]: int(item["id"]) for item in details.get("items", [])}
    except Exception as e:
        logger.warning(f"加载 golden id 映射失败: {e}")
        return {}


def normalize_answer_punctuation(answer: str) -> str:
    """
    兼容 RAGAS Faithfulness 的句子切分:
    它只保留以 . 。 ! ！ 结尾的句子, 纯列表/无标点回答会生成 0 条陈述.
    这里仅给缺少句末标点的非空行补一个句号, 不改变答案内容.
    """
    if not isinstance(answer, str) or not answer.strip():
        return answer
    normalized_lines = []
    for line in answer.splitlines():
        stripped = line.rstrip()
        if stripped.strip() and not stripped.strip().endswith((".", "。", "!", "！")):
            line = stripped + "。"
        normalized_lines.append(line)
    return "\n".join(normalized_lines)


def build_ragas_dataset(records: list[dict]) -> EvaluationDataset:
    """把本地数据集转换成 RAGAS 0.2.x 的 EvaluationDataset 格式."""
    samples = []
    for item in records:
        samples.append(
            {
                "user_input": item["question"],
                "response": normalize_answer_punctuation(item["answer"]),
                "retrieved_contexts": item["contexts"],
                "reference": item["ground_truth"],
            }
        )
    return EvaluationDataset.from_list(samples)


def run_evaluation(records: list[dict], workers: int = 4, timeout: int = 180, max_retries: int = 3):
    """执行 RAGAS 评估, 返回 EvaluationResult."""
    ragas_llm = build_ragas_llm()
    ragas_embeddings = build_ragas_embeddings()

    metrics = [
        Faithfulness(llm=ragas_llm),
        ResponseRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
        LLMContextPrecisionWithReference(llm=ragas_llm),
        LLMContextRecall(llm=ragas_llm),
    ]
    dataset = build_ragas_dataset(records)
    run_config = RunConfig(
        timeout=timeout,
        max_retries=max_retries,
        max_wait=10,
        max_workers=workers,
    )
    logger.info(f"开始 RAGAS 评估: 样本数={len(records)}, workers={workers}, 裁判模型={conf.LLM_MODEL}")
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=run_config,
        show_progress=True,
        raise_exceptions=False,
    )
    return result


def extract_scores(result, records: list[dict], golden_id_map: dict[str, int] | None = None) -> tuple[list[dict], dict]:
    """从 EvaluationResult 中提取逐样本得分和平均分."""
    golden_id_map = golden_id_map or {}
    df = result.to_pandas()
    # 统一指标列名 (RAGAS 的 context_precision 指标列名是 llm_context_precision_with_reference)
    rename_map = {}
    for col in df.columns:
        if col in METRIC_COLUMN_MAP:
            rename_map[col] = METRIC_COLUMN_MAP[col]
    df = df.rename(columns=rename_map)
    print("RAGAS 结果列:", list(df.columns))

    per_sample = []
    for idx, item in enumerate(records):
        row = df.iloc[idx] if idx < len(df) else {}
        record = {
            "id": golden_id_map.get(item["question"], idx + 1),
            "ragas_index": idx + 1,
            "question": item["question"],
            "ground_truth": item.get("ground_truth", ""),
        }
        for metric_name in TARGET_METRICS:
            value = row.get(metric_name) if hasattr(row, "get") else None
            try:
                record[metric_name] = None if value is None or value != value else round(float(value), 4)
            except (TypeError, ValueError):
                record[metric_name] = None
        per_sample.append(record)

    averages = {}
    for metric_name in TARGET_METRICS:
        values = [r[metric_name] for r in per_sample if r[metric_name] is not None]
        averages[metric_name] = round(sum(values) / len(values), 4) if values else None
    averages["valid_counts"] = {
        metric_name: sum(1 for r in per_sample if r[metric_name] is not None)
        for metric_name in TARGET_METRICS
    }
    return per_sample, averages


def write_outputs(
    per_sample: list[dict],
    averages: dict,
    records: list[dict],
    dataset_path: Path,
    output_dir: Path,
):
    """保存 JSON / CSV / Markdown 报告."""
    output_dir.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "llm_model": conf.LLM_MODEL,
        "embedding_service": f"{conf.EMBEDDING_BASE_URL}{conf.EMBEDDING_ENDPOINT}",
        "dataset": str(dataset_path),
        "sample_count": len(records),
        "answer_normalization": "行尾无标点时补句号, 兼容 RAGAS Faithfulness 句子切分",
        "metrics": averages,
        "per_sample": per_sample,
    }
    json_path = output_dir / "ragas_eval_results.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_dir / "ragas_eval_per_sample.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "ragas_index", "question", "ground_truth", *TARGET_METRICS],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(per_sample)

    # Markdown 报告: 总体平均分 + 逐样本得分表
    lines = [
        "# RAGAS 评估报告",
        "",
        f"- 评估时间: {summary['evaluated_at']}",
        f"- 裁判 LLM: `{conf.LLM_MODEL}`",
        f"- 评估 embedding: `{summary['embedding_service']}`",
        f"- 数据集: `{dataset_path}`",
        f"- 样本数: {len(records)}",
        "",
        "## 指标平均分",
        "",
        "| 指标 | 平均分 | 有效样本数 |",
        "|---|---|---|",
    ]
    for metric_name in TARGET_METRICS:
        avg = averages.get(metric_name)
        cnt = averages.get("valid_counts", {}).get(metric_name, 0)
        lines.append(f"| {metric_name} | {avg if avg is not None else 'N/A'} | {cnt} |")
    lines += [
        "",
        "## 逐样本得分",
        "",
        "| ID | 问题 | faithfulness | answer_relevancy | context_precision | context_recall |",
        "|---|---|---|---|---|---|",
    ]
    for r in per_sample:
        q = str(r["question"]).replace("|", "\\|")
        lines.append(
            f"| {r['id']} | {q} | {r['faithfulness']} | {r['answer_relevancy']} | "
            f"{r['context_precision']} | {r['context_recall']} |"
        )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"结果 JSON: {json_path}")
    print(f"逐样本 CSV: {csv_path}")
    print(f"评估报告: {REPORT_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation on current RAG dataset")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET), help="RAGAS 数据集路径")
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 条 (调试用)")
    parser.add_argument("--ids", type=str, default=None, help="只评估指定金标准 id, 逗号分隔, 如 7,8,12")
    parser.add_argument("--workers", type=int, default=4, help="RAGAS 并发 worker 数")
    parser.add_argument("--timeout", type=int, default=180, help="单次 LLM 调用超时秒数")
    parser.add_argument("--max-retries", type=int, default=3, help="单次 LLM 调用最大重试次数")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="输出目录")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    golden_id_map = load_golden_id_map()
    records = load_eval_records(dataset_path, limit=None)
    if args.ids:
        wanted_ids = {int(x.strip()) for x in args.ids.split(",") if x.strip()}
        records = [r for r in records if golden_id_map.get(r["question"]) in wanted_ids]
    if args.limit:
        records = records[: args.limit]

    result = run_evaluation(
        records,
        workers=args.workers,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    per_sample, averages = extract_scores(result, records, golden_id_map=golden_id_map)
    print("\n========== RAGAS 评估结果 ==========")
    for metric_name in TARGET_METRICS:
        print(f"{metric_name}: {averages.get(metric_name)}")
    print("有效样本数:", averages.get("valid_counts"))
    write_outputs(per_sample, averages, records, dataset_path, Path(args.output_dir))


if __name__ == "__main__":
    main()
