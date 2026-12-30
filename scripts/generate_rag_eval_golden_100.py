# 该脚本用于: 把 RAGAS 金标准从 29 条专业咨询扩展到 100 条.
# 做法:
#   1. 读取原 30 条金标准, 过滤保留被 V4 分类器判为"专业咨询"的 29 条
#   2. 从 MySQL doc_parents 读取课程资料原文 (人工智能就业课课程大纲 + LLM基础知识)
#   3. 让 DeepSeek 基于每段原文生成候选问答 (question + ground_truth + source_quote)
#   4. 过滤: source_quote 必须能在原文中核对到 / 去重 / V4 分类器必须是"专业咨询"
#   5. 按资料块轮流选取, 补足到 100 条, 输出 rag_eval_golden_100.json

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pymysql
import requests
from openai import OpenAI

from base.config import config as conf
from base.logger import logger

EVAL_DIR = _PROJECT_ROOT / "data" / "eval"
GOLDEN_30_PATH = EVAL_DIR / "rag_eval_golden_30.json"
GOLDEN_100_PATH = EVAL_DIR / "rag_eval_golden_100.json"
REPORT_PATH = EVAL_DIR / "rag_eval_golden_100_report.json"
TARGET_TOTAL = 100

STOPWORDS_FOR_DEDUP = set("的 了 是 在 有 和 与 及 或 吗 呢 什么 哪些 怎么 如何 请问 一下".split())


def normalize_text(text: str) -> str:
    """去空白和常见标点并转小写, 用于去重/引用核验."""
    text = str(text).lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，,。.;；:：、（）()【】\[\]《》<>\"'“”‘’!！?？\-—_/\\|]", "", text)
    return text


def bigrams(text: str) -> set[str]:
    n = len(text)
    return {text[i : i + 2] for i in range(max(0, n - 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_professional(question: str) -> bool:
    """调用 8005 分类服务判断是否专业咨询."""
    url = conf.CLASSIFIER_BASE_URL.rstrip("/") + "/" + conf.CLASSIFIER_ENDPOINT.lstrip("/")
    try:
        resp = requests.post(url, json={"query": question}, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        return data.get("category") == "专业咨询"
    except Exception as e:
        logger.error(f"分类服务调用失败: {question} -> {e}")
        return False


def build_llm_client():
    return OpenAI(api_key=conf.LLM_API_KEY, base_url=conf.LLM_BASE_URL)


def call_deepseek_json(client: OpenAI, prompt: str) -> dict:
    """调用 DeepSeek 生成 JSON, 失败返回空 dict."""
    try:
        extra_body = {"thinking": {"type": conf.LLM_THINKING}} if conf.LLM_THINKING else None
        completion = client.chat.completions.create(
            model=conf.LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "你是严谨的 RAG 评估数据集构建助手，只输出合法 JSON，不要输出解释。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=3000,
            extra_body=extra_body,
        )
        text = completion.choices[0].message.content if completion.choices else ""
        return parse_json_object(text)
    except Exception as e:
        logger.error(f"DeepSeek 生成失败: {e}")
        return {}


def parse_json_object(text: str) -> dict:
    """从模型输出中提取 JSON 对象."""
    if not text:
        return {}
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError as e:
        logger.warning(f"JSON 解析失败: {e}")
        return {}


def load_chunks() -> list[dict]:
    """从 MySQL doc_parents 读取知识库原文块 (按 article_id, seq)."""
    conn = pymysql.connect(
        host=conf.MYSQL_HOST,
        port=conf.MYSQL_PORT,
        user=conf.MYSQL_USER,
        password=conf.MYSQL_PASSWORD,
        database=conf.MYSQL_DATABASE,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT dp.parent_id, dp.article_id, dp.seq, dp.text, a.title
                FROM doc_parents dp
                LEFT JOIN articles a ON a.id = dp.article_id
                ORDER BY dp.article_id, dp.seq
                """
            )
            rows = cur.fetchall()
        return [
            {
                "parent_id": r[0],
                "article_id": r[1],
                "seq": r[2],
                "text": r[3],
                "title": r[4] or "",
            }
            for r in rows
        ]
    finally:
        conn.close()


def build_generation_prompt(chunk: dict, existing_questions: list[str], n: int) -> str:
    existing_text = "\n".join(f"- {q}" for q in existing_questions[-40:])
    return f"""请仅根据下面这段「课程资料原文」，生成 {n} 个用户咨询 AI 学科课程时可能会问的问题，并为每个问题写出简短标准答案。

严格要求：
1. 问题必须是真实用户咨询课程时可能问的（例如课程包含什么、第几阶段学什么、项目做什么、课程优势/岗位/技术要点等），不要只问通用概念（如“什么是Transformer”）。
2. ground_truth 必须严格来自原文，简洁准确（短语或 1-2 句话，不超过 150 字），不要编造原文没有的信息。
3. source_quote 必须是从原文中「原样连续复制」的片段（约 15-100 字），不能改写、不能加省略号。
4. 不要与下面已有问题重复或语义近似；问题之间也要尽量覆盖原文的不同信息点。
5. 只输出合法 JSON，格式为：{{"items":[{{"question":"...","ground_truth":"...","source_quote":"..."}}]}}

已有问题（禁止重复）：
{existing_text}

课程资料原文（{chunk['parent_id']} / {chunk['title']}）：
{chunk['text']}
"""


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 加载原 30 条, 过滤保留专业咨询
    if not GOLDEN_30_PATH.exists():
        raise FileNotFoundError(f"缺少原金标准文件: {GOLDEN_30_PATH}")
    original = json.loads(GOLDEN_30_PATH.read_text(encoding="utf-8"))
    kept_original = []
    rejected_original = []
    for item in original:
        if is_professional(item["question"]):
            kept_original.append(
                {
                    "id": len(kept_original) + 1,
                    "question": item["question"],
                    "ground_truth": item["ground_truth"],
                    "origin": "original_30",
                    "original_id": item.get("id"),
                }
            )
        else:
            rejected_original.append(item["question"])
    print(f"原金标准 {len(original)} 条 -> 保留专业咨询 {len(kept_original)} 条, 排除 {len(rejected_original)} 条")
    for q in rejected_original:
        print("  排除:", q)

    needed = TARGET_TOTAL - len(kept_original)
    if needed <= 0:
        GOLDEN_100_PATH.write_text(json.dumps(kept_original, ensure_ascii=False, indent=2), encoding="utf-8")
        print("无需生成新问题")
        return

    # 2. 读取知识库原文块
    chunks = load_chunks()
    print(f"读取知识库父块 {len(chunks)} 个")

    client = build_llm_client()
    existing_question_norms = [normalize_text(x["question"]) for x in kept_original]
    existing_bigrams = [bigrams(n) for n in existing_question_norms]
    existing_questions = [x["question"] for x in kept_original]

    accepted_by_chunk: dict[str, list[dict]] = {c["parent_id"]: [] for c in chunks}
    rejected_stats = {
        "parse_failed": 0,
        "quote_not_found": 0,
        "duplicate": 0,
        "not_professional": 0,
        "invalid_field": 0,
    }

    # 每块生成数量: 课程大纲块多生成一些, LLM基础知块少一些
    for chunk in chunks:
        if chunk["article_id"] == 2:
            n_generate = 14 if len(chunk["text"]) > 600 else 4
        else:
            n_generate = 5 if len(chunk["text"]) > 600 else 3

        prompt = build_generation_prompt(chunk, existing_questions, n_generate)
        print(f"生成 {chunk['parent_id']} ({chunk['title']}): 请求 {n_generate} 条 ...")
        data = call_deepseek_json(client, prompt)
        items = data.get("items", [])
        if not isinstance(items, list) or not items:
            rejected_stats["parse_failed"] += 1
            print("  -> 解析失败/空结果")
            continue

        chunk_norm = normalize_text(chunk["text"])
        chunk_accepted = 0
        for raw_item in items:
            if not isinstance(raw_item, dict):
                rejected_stats["invalid_field"] += 1
                continue
            question = str(raw_item.get("question", "")).strip()
            ground_truth = str(raw_item.get("ground_truth", "")).strip()
            source_quote = str(raw_item.get("source_quote", "")).strip()
            if not question or not ground_truth or not source_quote:
                rejected_stats["invalid_field"] += 1
                continue
            if not (6 <= len(question) <= 100) or len(ground_truth) > 260:
                rejected_stats["invalid_field"] += 1
                continue

            # 1) source_quote 必须能在原文中找到
            quote_norm = normalize_text(source_quote)
            if len(quote_norm) < 6 or quote_norm not in chunk_norm:
                rejected_stats["quote_not_found"] += 1
                continue

            # 2) 问题去重 (与已有问题 + 本次已通过问题)
            q_norm = normalize_text(question)
            q_bigrams = bigrams(q_norm)
            is_dup = False
            for old_norm, old_bg in zip(existing_question_norms, existing_bigrams):
                if q_norm == old_norm or jaccard(q_bigrams, old_bg) >= 0.75:
                    is_dup = True
                    break
            if is_dup:
                rejected_stats["duplicate"] += 1
                continue

            # 3) 分类器必须是专业咨询 (会走 RAG 检索)
            if not is_professional(question):
                rejected_stats["not_professional"] += 1
                continue

            existing_question_norms.append(q_norm)
            existing_bigrams.append(q_bigrams)
            existing_questions.append(question)
            accepted_by_chunk[chunk["parent_id"]].append(
                {
                    "question": question,
                    "ground_truth": ground_truth,
                    "source_parent_id": chunk["parent_id"],
                    "source_article_id": chunk["article_id"],
                    "source_quote": source_quote,
                }
            )
            chunk_accepted += 1
        print(f"  -> 通过 {chunk_accepted} / {len(items)}")
        time.sleep(0.2)

    # 3. 按块轮流选取, 保证资料覆盖均匀, 补足 needed 条
    selected_new = []
    pointers = {c["parent_id"]: 0 for c in chunks}
    while len(selected_new) < needed:
        added_in_round = False
        for chunk in chunks:
            pid = chunk["parent_id"]
            pool = accepted_by_chunk[pid]
            idx = pointers[pid]
            if idx < len(pool):
                selected_new.append(pool[idx])
                pointers[pid] += 1
                added_in_round = True
                if len(selected_new) >= needed:
                    break
        if not added_in_round:
            break

    print(
        f"新问题候选: 选中 {len(selected_new)} / 需要 {needed}; "
        f"拒绝统计={rejected_stats}"
    )
    if len(selected_new) < needed:
        print(f"警告: 有效新问题不足, 当前总数 {len(kept_original) + len(selected_new)}")
    else:
        selected_new = selected_new[:needed]

    golden_100 = list(kept_original)
    for item in selected_new:
        golden_100.append(
            {
                "id": len(golden_100) + 1,
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "origin": "generated",
                **{
                    k: item[k]
                    for k in ("source_parent_id", "source_article_id", "source_quote")
                    if k in item
                },
            }
        )

    GOLDEN_100_PATH.write_text(
        json.dumps(golden_100, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "total": len(golden_100),
        "original_professional": len(kept_original),
        "generated": len(selected_new),
        "rejected_original_generic": rejected_original,
        "rejected_stats": rejected_stats,
        "accepted_per_chunk": {k: len(v) for k, v in accepted_by_chunk.items()},
        "selected_per_chunk": {
            c["parent_id"]: pointers[c["parent_id"]] for c in chunks
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入: {GOLDEN_100_PATH}")
    print(f"构建报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
