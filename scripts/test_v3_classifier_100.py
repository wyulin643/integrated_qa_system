"""模拟真实用户提问 100 条, 调用 8005 分类服务(已切换到 v3 模型)做端到端评测.

流程:
  1. 用 DeepSeek 生成 100 条「模拟真实」测试集: 50 专业咨询 + 50 通用知识 (独立于训练数据, 不写入训练)
  2. 逐条 POST http://127.0.0.1:8005/classify
  3. 统计 accuracy / precision / recall / f1 / 混淆矩阵, 列出错例
输出:
  - data/v3/sim_real_test_100.jsonl
  - data/v3/sim_real_test_100_results.csv
  - data/v3/sim_real_test_100_report.md
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import sys
import time

import requests
from sklearn.metrics import classification_report, confusion_matrix

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from openai import OpenAI

from base.config import config

OUT_DIR = os.path.join(_PROJECT_ROOT, "data", "v3")
TEST_JSONL = os.path.join(OUT_DIR, "sim_real_test_100.jsonl")
RESULTS_CSV = os.path.join(OUT_DIR, "sim_real_test_100_results.csv")
REPORT_MD = os.path.join(OUT_DIR, "sim_real_test_100_report.md")
CLASSIFY_URL = config.CLASSIFIER_BASE_URL.rstrip("/") + config.CLASSIFIER_ENDPOINT
LABEL_NAMES = ["通用知识", "专业咨询"]

PER_CLASS = 50
BATCH = 25
MAX_RETRIES = 8

PRO_SYSTEM = """你是测试集构造助手，需要生成逼真的中文用户查询用于评测分类器。
【专业咨询】定义：问的是 AI 学科课程（人工智能就业课课程大纲：课程定位/优势/新增技术/九个阶段课程内容/项目/就业方向）或 LLM 基础知识（LLM背景、语言模型定义、N-gram、神经网络语言模型、Transformer预训练与微调、大语言模型/Scaling Law/能力涌现、BLEU/ROUGE/困惑度）相关内容，需要查这两份文档。
要求：
1. 只输出 JSONL，每行 {"query": "...", "label": "专业咨询"}，不要任何解释或代码块。
2. 像真实用户一样提问：长短句、口语化、正式/随意混合，不要全是考试题。
3. 不要问学费、报名、优惠、校区、师资、班主任、试听、上课时间、周期、就业推荐服务等培训服务问题。
4. 每条都不同、不要互相改写；覆盖多个知识点的不同问法。"""

GEN_SYSTEM = """你是测试集构造助手，需要生成逼真的中文用户查询用于评测分类器。
【通用知识】定义：数学计算、编程代码（Python/Java/SQL/前端等）、通用计算机/IT概念（操作系统、网络、数据库、数据结构等）、其他学科的学习路线/职业发展建议、职场/生活常识等；大模型可以直接回答、不需要查 AI 课程或 LLM 基础知识文档。
要求：
1. 只输出 JSONL，每行 {"query": "...", "label": "通用知识"}，不要任何解释或代码块。
2. 像真实用户一样提问：长短句、口语化、正式/随意混合，不要全是考试题。
3. 不要问 AI 课程内容/大纲/优势/项目，也不要问大模型/语言模型/N-gram/Transformer/BLEU/ROUGE/困惑度等 LLM 基础知识（那属于专业咨询）。
4. 每条都不同、不要互相改写；题目类型和主题尽量分散。"""

PRO_HINTS = [
    "课程定位/优势/新增技术/就业方向",
    "课程九个阶段分别学什么/解决什么问题/培养什么能力",
    "NLP项目1/项目2/大模型开发项目的具体内容",
    "LLM定义/语言模型发展三阶段/代表模型",
    "语言模型定义/概率/链式法则/预测下一个词",
    "N-gram/马尔可夫假设/unigram/bigram/trigram/优缺点",
    "神经网络语言模型结构/softmax/优缺点",
    "Transformer/预训练/微调/BERT/GPT/T5",
    "大语言模型/Scaling Law/GPT-3/能力涌现/few-shot",
    "BLEU/ROUGE/困惑度PPL的定义、计算、区别",
]

GEN_HINTS = [
    "数学计算题",
    "Python/Java/SQL/前端代码生成与纠错",
    "操作系统/网络/数据库/数据结构概念",
    "测试/大数据/运维等方向的学习路线和职业问题",
    "职场沟通、学习方法等通用问题",
    "生活/科学常识",
]


def extract_json_objects(text: str) -> list[dict]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:jsonl?|json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            m = re.search(r"\{.*\}", line)
            if not m:
                continue
            line = m.group(0)
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def generate_queries(client: OpenAI, label: str, system_prompt: str, hints: list[str], count: int) -> list[str]:
    """按 hints 均匀分配生成数量, 保证测试集覆盖各主题(避免只落在前几个主题)."""
    results: list[str] = []
    seen: set[str] = set()
    per_hint = count // len(hints)
    extra = count - per_hint * len(hints)
    for hint_idx, hint in enumerate(hints):
        need = per_hint + (1 if hint_idx < extra else 0)
        got = 0
        attempts = 0
        while got < need and attempts < 5:
            attempts += 1
            prompt = (
                f"请围绕「{hint}」生成 {need - got + 5} 条用户查询。\n"
                f"最近生成的（不要重复）：{results[-10:]}\n"
                f"只输出 JSONL，label 为「{label}」。"
            )
            try:
                resp = client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
                    temperature=0.9,
                    max_tokens=2500,
                    extra_body={"thinking": {"type": config.LLM_THINKING}} if config.LLM_THINKING else None,
                )
                content = resp.choices[0].message.content or ""
            except Exception as e:
                print(f"  [{label}] 生成失败: {e}")
                time.sleep(2)
                continue
            for obj in extract_json_objects(content):
                if obj.get("label") != label:
                    continue
                q = str(obj.get("query", "")).strip()
                if q and q not in seen:
                    seen.add(q)
                    results.append(q)
                    got += 1
                    if got >= need:
                        break
        print(f"  [{label}] 主题「{hint[:18]}...」生成 {got}/{need}")
    print(f"[{label}] 生成 {len(results)}/{count} 条")
    return results[:count]


def main() -> None:
    random.seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)
    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)

    # 检查分类服务是否为 v3
    health = requests.get(config.CLASSIFIER_BASE_URL.rstrip("/") + "/health", timeout=5).json()
    print("分类服务状态:", health)
    if "v3" not in health.get("model_path", ""):
        raise RuntimeError(f"分类服务当前不是 v3 模型: {health.get('model_path')}")

    # 1. 生成 100 条模拟真实测试查询 (50/50)
    pro_queries = generate_queries(client, "专业咨询", PRO_SYSTEM, PRO_HINTS, PER_CLASS)
    gen_queries = generate_queries(client, "通用知识", GEN_SYSTEM, GEN_HINTS, PER_CLASS)
    test_rows = [{"query": q, "expected_label": "专业咨询"} for q in pro_queries] + [
        {"query": q, "expected_label": "通用知识"} for q in gen_queries
    ]
    random.shuffle(test_rows)
    with open(TEST_JSONL, "w", encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"测试集写出: {TEST_JSONL} ({len(test_rows)} 条)")

    # 2. 逐条调用 8005 /classify
    results = []
    for i, row in enumerate(test_rows, 1):
        resp = requests.post(CLASSIFY_URL, json={"query": row["query"]}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        pred = data["category"]
        results.append(
            {
                "id": i,
                "query": row["query"],
                "expected_label": row["expected_label"],
                "pred_label": pred,
                "score": data.get("score"),
                "correct": pred == row["expected_label"],
            }
        )
    print(f"完成 {len(results)} 条调用")

    # 3. 统计指标
    y_true = [1 if r["expected_label"] == "专业咨询" else 0 for r in results]
    y_pred = [1 if r["pred_label"] == "专业咨询" else 0 for r in results]
    report_text = classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4)
    cm = confusion_matrix(y_true, y_pred).tolist()
    acc = sum(r["correct"] for r in results) / len(results)
    print(f"\n模拟 100 条评测准确率: {acc:.4f} ({sum(r['correct'] for r in results)}/{len(results)})")
    print("分类报告:")
    print(report_text)
    print("混淆矩阵:", cm)

    errors = [r for r in results if not r["correct"]]
    print(f"\n错误 {len(errors)} 条:")
    for r in errors:
        print(f"  [{r['expected_label']} -> {r['pred_label']} p={r['score']}] {r['query']}")

    # 4. 写出 CSV 和 md
    with open(RESULTS_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "query", "expected_label", "pred_label", "score", "correct"]
        )
        writer.writeheader()
        writer.writerows(results)

    lines = [
        "# v3 分类器模拟真实 100 条评测报告",
        "",
        f"- 模型: `{health.get('model_path')}`",
        f"- 测试集: `{TEST_JSONL}` (50 专业咨询 + 50 通用知识, DeepSeek 模拟生成)",
        f"- 准确率: {acc:.4f} ({sum(r['correct'] for r in results)}/{len(results)})",
        f"- 混淆矩阵 (行=真实, 列=预测, 顺序: 通用知识, 专业咨询): `{cm}`",
        "",
        "## 分类报告",
        "",
        "```",
        report_text.rstrip(),
        "```",
        "",
        f"## 错例 ({len(errors)} 条)",
        "",
    ]
    if errors:
        lines.append("| expected | predicted | score | query |")
        lines.append("|---|---|---:|---|")
        for r in errors:
            lines.append(f"| {r['expected_label']} | {r['pred_label']} | {r['score']} | {r['query']} |")
    else:
        lines.append("无")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n写出: {RESULTS_CSV}")
    print(f"写出: {REPORT_MD}")


if __name__ == "__main__":
    main()
