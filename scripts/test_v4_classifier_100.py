"""方案 A: 模拟真实 100 条评测 v4 分类服务(8005).

定义:
  专业咨询 = 只问 AI 课程/大纲/阶段/项目/优势/就业等课程信息
  通用知识 = 概念/原理/代码/数学/常识(包括 语言模型/Transformer/N-gram/BLEU/过拟合 等 AI 概念)

测试集构成: 50 专业咨询(按课程大纲主题均匀生成) + 50 通用知识(按主题均匀生成, 其中 20 条为 AI/LLM 概念题)
输出:
  - data/v4/sim_real_test_100.jsonl
  - data/v4/sim_real_test_100_results.csv
  - data/v4/sim_real_test_100_report.md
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

OUT_DIR = os.path.join(_PROJECT_ROOT, "data", "v4")
TEST_JSONL = os.path.join(OUT_DIR, "sim_real_test_100.jsonl")
RESULTS_CSV = os.path.join(OUT_DIR, "sim_real_test_100_results.csv")
REPORT_MD = os.path.join(OUT_DIR, "sim_real_test_100_report.md")
CLASSIFY_URL = config.CLASSIFIER_BASE_URL.rstrip("/") + config.CLASSIFIER_ENDPOINT
LABEL_NAMES = ["通用知识", "专业咨询"]
PER_CLASS = 50

PRO_SYSTEM = """你是测试集构造助手，请生成真实的用户查询，用于评测课程咨询分类器。
【专业咨询】只包括：问《人工智能就业课课程大纲》这门课本身——课程整体结构、九个部分的课程内容/模块、项目内容、课程优势、新增/升级技术、培养目标、就业方向、学习路径等课程信息（必须查课程资料才能准确回答）。
要求：
1. 只输出 JSONL，每行 {"query": "...", "label": "专业咨询"}，不要任何解释或代码块。
2. 必须围绕课程本身来问（例如“第一部分学什么”“NLP项目2用的什么图数据库”“课程新增了哪些技术”“课程优势有哪些”“学完能做什么岗位”）。
3. 不要出纯概念/原理题（如“什么是Transformer/语言模型/N-gram/BLEU/过拟合”）；但可以问“课程里第几部分讲注意力机制”“课程会讲Transformer吗”。
4. 不要问学费、报名、优惠、校区、师资、老师、上课时间、试听、退费等培训服务问题。
5. 口语化/正式、长短句混合，每条不同、不要改写已有问题。"""

GEN_SYSTEM = """你是测试集构造助手，请生成真实的用户查询，用于评测分类器。
【通用知识】包括：数学计算、编程代码、操作系统/网络/数据库/数据结构等通用计算机概念、其他学科学习/职业建议、职场生活常识，以及所有 AI/机器学习/LLM 概念原理题（例如 什么是语言模型、Transformer 原理、N-gram、BLEU/ROUGE、困惑度、预训练和微调区别、过拟合、反向传播 等）。
要求：
1. 只输出 JSONL，每行 {"query": "...", "label": "通用知识"}，不要任何解释或代码块。
2. 不要问某门课程/课程大纲/课程优势/课程阶段/项目安排等课程咨询问题。
3. 口语化/正式、长短句混合，每条不同、不要改写已有问题。"""

PRO_HINTS = [
    "课程整体结构/九个部分/赠送内容/V6.0",
    "课程定位与培养目标",
    "课程优势一~四/大厂合作/垂直行业大模型",
    "课程新增与升级技术",
    "第一部分 大模型语言基础内容/模块/聊天机器人实战",
    "第二部分 大模型语言进阶内容/模块",
    "第三部分 数据处理与统计分析内容/项目",
    "第四部分 机器学习课程内容",
    "第五部分 深度学习基础课程内容",
    "第六部分 NLP自然语言处理基础课程内容",
    "第七部分 NLP项目1内容/技术",
    "第八部分 NLP项目2/知识图谱/Neo4j",
    "第九部分 大模型开发基础与项目/RAG/AIAgent",
    "就业方向/岗位/学习路径",
]

GEN_HINTS = [
    "数学计算题",
    "Python/Java/SQL/前端代码",
    "操作系统/网络/数据库/数据结构概念",
    "机器学习/深度学习概念（过拟合、反向传播、梯度等）",
    "LLM/语言模型/Transformer/N-gram概念",
    "BLEU/ROUGE/困惑度评估指标概念",
    "测试/大数据/运维等方向的学习路线和职业问题",
    "职场沟通/学习方法/行业常识",
    "生活/科学常识",
]

# 通用知识里给 AI/LLM 概念类额外配额(让 50 条里 20 条是 AI 概念题, 检验「概念题=通用知识」)
GEN_AI_HINTS = [
    "语言模型/LLM定义与发展阶段概念",
    "N-gram/马尔可夫假设概念",
    "Transformer/预训练/微调/BERT/GPT概念",
    "BLEU/ROUGE/困惑度评估指标概念",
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


def generate_per_hint(client: OpenAI, label: str, system_prompt: str, hints_with_counts: list[tuple[str, int]],
                      seen: set[str]) -> list[str]:
    results: list[str] = []
    for hint, need in hints_with_counts:
        got = 0
        attempts = 0
        while got < need and attempts < 5:
            attempts += 1
            prompt = (
                f"请围绕「{hint}」生成 {need - got + 4} 条用户查询。\n"
                f"最近生成的（不要重复）：{results[-8:]}\n"
                f"只输出 JSONL，label 为「{label}」。"
            )
            try:
                resp = client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
                    temperature=0.9,
                    max_tokens=2200,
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
        print(f"  [{label}] 「{hint[:16]}...」 {got}/{need}")
    return results


def main() -> None:
    random.seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)
    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)

    health = requests.get(config.CLASSIFIER_BASE_URL.rstrip("/") + "/health", timeout=5).json()
    print("分类服务状态:", health)
    if "v4" not in health.get("model_path", ""):
        raise RuntimeError(f"分类服务当前不是 v4 模型: {health.get('model_path')}")

    seen: set[str] = set()
    # 专业咨询: 14 个主题, 前 8 个各 4 条 + 后 6 个各 3 条 = 32+18=50
    pro_plan = [(h, 4 if i < 8 else 3) for i, h in enumerate(PRO_HINTS)]
    pro_queries = generate_per_hint(client, "专业咨询", PRO_SYSTEM, pro_plan, seen)

    # 通用知识: 50 条 = 9 个常规主题(前5个5条, 后4个4条=25+16=41) + 4 个AI概念主题(3,2,2,2=9) -> 41+9=50
    gen_plan = []
    for i, h in enumerate(GEN_HINTS):
        gen_plan.append((h, 5 if i < 5 else 4))
    for i, h in enumerate(GEN_AI_HINTS):
        gen_plan.append((h, 3 if i == 0 else 2))
    gen_queries = generate_per_hint(client, "通用知识", GEN_SYSTEM, gen_plan, seen)

    test_rows = [{"query": q, "expected_label": "专业咨询"} for q in pro_queries] + [
        {"query": q, "expected_label": "通用知识"} for q in gen_queries
    ]
    random.shuffle(test_rows)
    with open(TEST_JSONL, "w", encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"测试集写出: {TEST_JSONL} ({len(test_rows)} 条)")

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

    y_true = [1 if r["expected_label"] == "专业咨询" else 0 for r in results]
    y_pred = [1 if r["pred_label"] == "专业咨询" else 0 for r in results]
    report_text = classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4)
    cm = confusion_matrix(y_true, y_pred).tolist()
    acc = sum(r["correct"] for r in results) / len(results)
    errors = [r for r in results if not r["correct"]]
    print(f"\n方案A 模拟 100 条评测准确率: {acc:.4f} ({sum(r['correct'] for r in results)}/{len(results)})")
    print("分类报告:")
    print(report_text)
    print("混淆矩阵:", cm)
    print(f"\n错误 {len(errors)} 条:")
    for r in errors:
        print(f"  [{r['expected_label']} -> {r['pred_label']} p={r['score']}] {r['query']}")

    with open(RESULTS_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "query", "expected_label", "pred_label", "score", "correct"])
        writer.writeheader()
        writer.writerows(results)

    lines = [
        "# v4 分类器（方案 A）模拟真实 100 条评测报告",
        "",
        f"- 模型: `{health.get('model_path')}`",
        f"- 测试集: `{TEST_JSONL}` (50 课程咨询类专业咨询 + 50 通用知识)",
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
