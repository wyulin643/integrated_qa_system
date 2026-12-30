"""方案 A: 更刁钻/更真实的 100 条模拟评测 (多用户人设 + 多变问法 + 网上常见面试题风格).

- 专业咨询 50 条: 5 种用户人设/语气 x 10 条 (口语小白/在职转行/家长/应届/隐晦省略带错字)
- 通用知识 50 条: 5 种风格 x 10 条 (LLM面试题/基础概念题/代码报错/其他方向职业/生活常识)
- 测试集只用于评测, 不进入训练.
输出:
  - data/v4/varied_test_100.jsonl
  - data/v4/varied_test_100_results.csv
  - data/v4/varied_test_100_report.md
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
TEST_JSONL = os.path.join(OUT_DIR, "varied_test_100.jsonl")
RESULTS_CSV = os.path.join(OUT_DIR, "varied_test_100_results.csv")
REPORT_MD = os.path.join(OUT_DIR, "varied_test_100_report.md")
CLASSIFY_URL = config.CLASSIFIER_BASE_URL.rstrip("/") + config.CLASSIFIER_ENDPOINT
LABEL_NAMES = ["通用知识", "专业咨询"]

PRO_TOPICS = [
    "课程整体结构/九个部分/赠送内容",
    "课程定位/培养目标/适合人群",
    "课程优势/大厂合作/垂直行业大模型",
    "新增与升级技术",
    "第一部分大模型语言基础(Python/Streamlit/LangChain聊天机器人)",
    "第二部分大模型语言进阶(面向对象/网络编程/多线程/正则)",
    "第三部分数据处理与统计分析(Linux/MySQL/Pandas/RFM)",
    "第四部分机器学习(KNN/回归/决策树/集成学习/KMeans)",
    "第五部分深度学习基础(PyTorch/CNN/RNN)",
    "第六部分NLP基础(RNN/LSTM/GRU/注意力/Transformer/FastText/迁移学习)",
    "第七部分NLP项目1(BERT迁移/量化/剪枝/知识蒸馏)",
    "第八部分NLP项目2(知识图谱/Neo4j/实体关系抽取)",
    "第九部分大模型开发基础与项目(Prompt/FunctionCall/AIAgent/RAG/微调/部署)",
    "就业方向/岗位/学习路径/毕业能力",
]

GEN_TOPICS_AI = [
    "Transformer为什么能并行/自注意力/和RNN区别",
    "BERT的MLM和NSP预训练任务/编码器",
    "N-gram/马尔可夫假设/数据稀疏",
    "BLEU/ROUGE定义与区别/评估指标",
    "困惑度PPL定义/怎么算/越小越好吗",
    "预训练与微调区别/为什么先预训练再微调",
    "过拟合/欠拟合/正则化/dropout",
    "反向传播/梯度下降/梯度消失",
    "大语言模型能力涌现/Scaling Law/few-shot",
    "LoRA/参数高效微调/RAG和微调区别",
]
GEN_TOPICS_MISC = [
    "数学计算/方程/百分比/阶乘",
    "Python/Java/SQL/前端代码生成与纠错",
    "操作系统/网络/数据库/数据结构概念",
    "测试/大数据/运维/前端方向的学习路线和职业问题",
    "职场沟通/学习方法/生活科学常识",
]

PRO_STYLES = [
    (
        "口语小白",
        "你是零基础想转行的人，说话很口语、句子短、常有语气词（比如“你们那个AI课到底教啥”“学完能干嘛”），不要每条都出现“课程大纲”四个字，可以用“那个课/这门课/人工智能课”来指代。",
    ),
    (
        "在职转行",
        "你是有 Java/后端或运维经验的在职程序员，想转 AI，问法务实，关心课程讲得深不深、项目实不实战、怎么和现有技能衔接。",
    ),
    (
        "家长/替人问",
        "你是帮孩子或朋友咨询的家长，语气略正式但口语，关心课程都学什么、有没有项目、就业方向和适不适合零基础。",
    ),
    (
        "应届大学生",
        "你是快毕业的大学生，关心课程分几个阶段、能做什么项目写进简历、学完能投哪些岗位。",
    ),
    (
        "隐晦/省略/错别字",
        "你提问很随意，经常省略主语、用简称、带错别字，只提某个编号/某块内容（如“第六块讲啥”“项目2用neo4j吗”“第五部分难不难”），但意图是问这门 AI 课的内容。",
    ),
]

GEN_STYLES = [
    (
        "AI面试题风格",
        "像求职者准备大模型/NLP面试时问的问题，围绕 AI/ML/LLM 概念原理，参考网上常见面试题（Transformer、BERT、N-gram、BLEU/ROUGE、困惑度、预训练微调、过拟合、反向传播、Scaling Law、LoRA、RAG 等）。",
        GEN_TOPICS_AI,
    ),
    (
        "基础概念题",
        "像学生/初学者问计算机基础概念题（操作系统、网络、数据库、数据结构等），口语或正式都行。",
        GEN_TOPICS_MISC[2:3],
    ),
    (
        "写代码/报错",
        "像程序员实际开发时问代码怎么写、报错怎么解决，Python/Java/SQL/前端都可以。",
        GEN_TOPICS_MISC[1:2],
    ),
    (
        "其他方向职业/学习",
        "像在问测试/大数据/运维/前端等其他方向的学习路线、职业发展、转行建议。",
        GEN_TOPICS_MISC[3:4],
    ),
    (
        "生活/职场常识",
        "问生活科学常识、数学计算、职场沟通等日常问题，口语化。",
        [GEN_TOPICS_MISC[0], GEN_TOPICS_MISC[4]],
    ),
]

BASE_RULES_PRO = """要求：
1. 只输出 JSONL，每行 {"query": "...", "label": "专业咨询"}，不要任何解释或代码块。
2. 每条 query 必须问的是这门 AI 就业课本身（课程内容/阶段/项目/优势/新增技术/就业方向等），能由课程大纲回答。
3. 不要问纯概念原理（如什么是Transformer/什么是过拟合）；不要问学费/报名/优惠/校区/师资/上课时间/试听/退费等培训服务。
4. 尽量像真实用户随口的问法，不要每条都一个模板，句长/语气/标点多样，可以有少量错别字、省略、倒装。"""

BASE_RULES_GEN = """要求：
1. 只输出 JSONL，每行 {"query": "...", "label": "通用知识"}，不要任何解释或代码块。
2. 每条 query 都必须是通用知识（概念/原理/代码/数学/其他方向/生活常识），大模型可直接回答，不需要查某门课程的资料。
3. 不要问某门 AI 课程/课程大纲/阶段安排/项目/优势/就业方向等课程咨询问题。
4. 像真实用户提问，句长/语气/标点多样，不要每条一个模板。"""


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


def gen_group(client: OpenAI, label: str, system: str, hint: str, need: int, seen: set[str],
              extra: str = "") -> list[str]:
    results: list[str] = []
    attempts = 0
    while len(results) < need and attempts < 6:
        attempts += 1
        prompt = f"主题方向：{hint}\n{extra}\n请生成 {need - len(results) + 4} 条用户查询。\n只输出 JSONL，label 为「{label}」。"
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                temperature=1.0,
                max_tokens=2200,
                extra_body={"thinking": {"type": config.LLM_THINKING}} if config.LLM_THINKING else None,
            )
            content = resp.choices[0].message.content or ""
        except Exception as e:
            print(f"  [{label}] 调用失败: {e}")
            time.sleep(2)
            continue
        for obj in extract_json_objects(content):
            if obj.get("label") != label:
                continue
            q = str(obj.get("query", "")).strip()
            if q and q not in seen:
                seen.add(q)
                results.append(q)
                if len(results) >= need:
                    break
    return results


def main() -> None:
    random.seed(123)
    os.makedirs(OUT_DIR, exist_ok=True)
    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)

    health = requests.get(config.CLASSIFIER_BASE_URL.rstrip("/") + "/health", timeout=5).json()
    print("服务状态:", health)
    if "v4" not in health.get("model_path", ""):
        raise RuntimeError(f"分类服务不是 v4: {health.get('model_path')}")

    seen: set[str] = set()
    pro_queries: list[str] = []
    for idx, (name, persona) in enumerate(PRO_STYLES):
        # 每个人设覆盖 4 个左右主题, 共 10 条
        start = (idx * 3) % len(PRO_TOPICS)
        topics = [PRO_TOPICS[(start + j) % len(PRO_TOPICS)] for j in range(4)]
        system = f"你是测试集构造助手，需要模拟一位真实用户（人设：{name}）。\n人设说明：{persona}\n{BASE_RULES_PRO}"
        got = gen_group(
            client, "专业咨询", system,
            "；".join(topics),
            10, seen,
            extra="可以覆盖这些课程内容方向，但不要直接照抄主题词，要转化成用户口吻的问题。",
        )
        print(f"  专业-{name}: {len(got)}/10")
        pro_queries.extend(got)

    # 补齐/截断到 50 (如果某组不够, 后面用最后一组主题补)
    while len(pro_queries) < 50:
        got = gen_group(
            client, "专业咨询",
            f"你是测试集构造助手。\n{BASE_RULES_PRO}",
            random.choice(PRO_TOPICS), 50 - len(pro_queries) + 3, seen,
        )
        print(f"  专业-补齐: {len(got)}")
        pro_queries.extend(got)
    pro_queries = pro_queries[:50]

    gen_queries: list[str] = []
    for name, style, topics in GEN_STYLES:
        system = f"你是测试集构造助手，需要模拟真实用户提问（风格：{name}）。\n风格说明：{style}\n{BASE_RULES_GEN}"
        hint = "；".join(topics)
        got = gen_group(
            client, "通用知识", system, hint, 10, seen,
            extra="问题要覆盖这些方向但自然变化，不要都长一个样。",
        )
        print(f"  通用-{name}: {len(got)}/10")
        gen_queries.extend(got)
    while len(gen_queries) < 50:
        got = gen_group(
            client, "通用知识",
            f"你是测试集构造助手。\n{BASE_RULES_GEN}",
            random.choice(GEN_TOPICS_AI + GEN_TOPICS_MISC), 50 - len(gen_queries) + 3, seen,
        )
        gen_queries.extend(got)
    gen_queries = gen_queries[:50]

    test_rows = [{"query": q, "expected_label": "专业咨询"} for q in pro_queries] + [
        {"query": q, "expected_label": "通用知识"} for q in gen_queries
    ]
    random.shuffle(test_rows)
    with open(TEST_JSONL, "w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出测试集: {TEST_JSONL} ({len(test_rows)} 条)")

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

    print(f"\n多变模拟 100 条评测准确率: {acc:.4f} ({sum(r['correct'] for r in results)}/{len(results)})")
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
        "# v4 分类器（方案 A）多变模拟 100 条评测报告",
        "",
        f"- 模型: `{health.get('model_path')}`",
        f"- 测试集: `{TEST_JSONL}` (5 种人设x10 专业 + 5 种风格x10 通用)",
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
    print(f"写出: {RESULTS_CSV}")
    print(f"写出: {REPORT_MD}")


if __name__ == "__main__":
    main()
