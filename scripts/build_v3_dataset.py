"""构建 v3 数据集：按 ai_data 知识库（课程大纲 + LLM基础知识）重新定义「专业咨询」.

输入:
  - data/model_generic_5000.json (原始 486)
  - data/v3/audit_original_486.csv (LLM 审核表)
  - data/augmented_generic.jsonl (之前生成的通用知识增强数据, 作为通用知识候选)
  - data/v3/ai_data_knowledge_outline.md (知识点依据, 人工参考)

输出:
  - data/v3/audit_original_486_reviewed.csv (人工规则修正后的审核表, 含 final_label)
  - data/v3/professional_new_grounded.jsonl (新生成的文档依据专业咨询问题)
  - data/model_generic_v3.jsonl (最终 v3: 600 专业咨询 / 600 通用知识, 打乱)

审核修正规则(已与用户确认):
  - 原通用知识 129 条全部保留为通用知识 (包括之前被建议剔除的 9 条职业常识、被建议专业的 2 条概念题)
  - 原专业咨询 -> 建议专业咨询 35 条: 保留专业咨询
  - 原专业咨询 -> 建议通用知识 4 条: 「人工智能专业需要学习哪些数学课程？」改为专业咨询; 其余 3 条(Java学习瓶颈/Java Web技术栈/大数据技术栈)改为通用知识
  - 原专业咨询 -> 建议剔除 318 条: 剔除
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from openai import OpenAI

from base.config import config
from generate_augmented_data import Deduper, extract_json_objects

# ==================== 配置区 ====================
ORIGINAL_DATA = os.path.join(_PROJECT_ROOT, "data", "model_generic_5000.json")
AUDIT_CSV = os.path.join(_PROJECT_ROOT, "data", "v3", "audit_original_486.csv")
OLD_AUG_GENERIC = os.path.join(_PROJECT_ROOT, "data", "augmented_generic.jsonl")
OUT_DIR = os.path.join(_PROJECT_ROOT, "data", "v3")
REVIEWED_CSV = os.path.join(OUT_DIR, "audit_original_486_reviewed.csv")
NEW_PROFESSIONAL = os.path.join(OUT_DIR, "professional_new_grounded.jsonl")
OUT_V3 = os.path.join(_PROJECT_ROOT, "data", "model_generic_v3.jsonl")
SUMMARY_MD = os.path.join(OUT_DIR, "v3_summary.md")

TARGET_GENERIC = 600
TARGET_PROFESSIONAL = 600
BATCH_SIZE = 20
MAX_RETRIES = 60
TEMPERATURE = 0.8
MAX_TOKENS = 2400

# 专业咨询主题（来自 ai_data 两份文档）
PROFESSIONAL_TOPICS = [
    "课程定位/介绍：人工智能开发V6.0课程、机器学习+深度学习技术栈、大模型与NLP方向、培养目标",
    "课程优势一~四：热门岗位覆盖、与大厂合作、垂直行业大模型、覆盖NLP/大模型解决方案与技术栈",
    "课程新增与升级技术：新增大模型开发基础与项目；升级机器学习、NLP项目1、NLP项目",
    "第一部分 大模型语言基础：Python基础与语法、流程控制、容器、函数、文件、异常模块包、Streamlit、Langchain、聊天机器人",
    "第二部分 大模型语言进阶：该阶段学什么、解决现实问题、核心竞争力",
    "第三部分 数据处理与统计分析：该阶段学什么、核心内容、能解决什么问题",
    "第四部分 机器学习：该阶段课程内容、可掌握的核心竞争力",
    "第五部分 深度学习基础：课程内容、可解决现实问题、核心竞争力",
    "第六部分 NLP自然语言处理基础：学什么、核心竞争力",
    "第七部分 NLP项目1：项目内容、解决现实问题、核心竞争力",
    "第八部分 NLP项目2：项目内容、项目流程、解决现实问题、核心竞争力",
    "第九部分 大模型开发基础与项目：课程内容、现实问题、核心竞争力",
    "就业与培养方向：大模型方向、NLP方向、毕业后能做什么、岗位与能力",
    "LLM背景与定义：LLM是什么、参数量10B、能处理哪些自然语言任务、代表模型",
    "语言模型发展三个阶段：各阶段特点与代表模型(BERT/GPT/XLNet、BART/T5/GPT-3、ChatGPT/GPT-4等)",
    "语言模型定义：计算句子概率P(S)、链式法则、预测下一个词、四种类型",
    "N-gram模型：马尔可夫假设、unigram/bigram/trigram定义与区别",
    "N-gram概率计算与优缺点：计数计算、极大似然、数据稀疏OOV、参数增长、泛化能力",
    "神经网络语言模型：输入层/隐藏层/输出层、词向量拼接、softmax、优缺点",
    "Transformer预训练语言模型：编码器解码器、GPT/BERT/T5、预训练与微调、优缺点",
    "大语言模型：Scaling Law、GPT-3参数量、Few-shot/上下文学习/能力涌现、LLaMA/PaLM/ERNIE/GLM",
    "语言模型评估指标-BLEU：定义、n-gram匹配度、BLEU-1~4、计算、nltk代码",
    "语言模型评估指标-ROUGE：定义、ROUGE-N/L/W/S、与BLEU区别、召回率、rouge代码",
    "语言模型评估指标-困惑度PPL：定义、公式、意义、Python计算",
    "综合对比：四类语言模型对比、预训练/微调、评估指标对比",
]

SYSTEM_PROMPT = """你是一个中文用户问题生成器。我们的知识库只有两份文档：
A.《人工智能就业课课程大纲》：AI学科定位/优势/新增技术/九个阶段课程内容/项目/就业方向
B.《LLM基础知识》：LLM背景与三阶段、语言模型定义、N-gram、神经网络语言模型、Transformer预训练、大语言模型、BLEU/ROUGE/困惑度评估指标

请根据给定主题，生成真实、多样化的用户查询（标签统一为「专业咨询」）。要求：
1. 只输出 JSONL，每行一个 JSON：{"query": "...", "label": "专业咨询"}，不要任何解释或代码块。
2. query 要围绕给定主题和文档内容，不要生成问学费、报名、优惠、校区、师资、上课时间、班主任、试听、退费、发票等培训服务问题（这些不属于本知识库范围）。
3. 问法要多样：可以是直接提问、口语化、为什么/区别/怎么算/举例/优缺点/学什么等；短句长句都行。
4. 每条问题必须不同，不要互相改写；同一主题最多 20 条，请覆盖主题下尽量多的小知识点。
5. 不要输出「专业咨询」以外的标签。"""


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_reviewed_audit(original_rows: list[dict], audit_rows: list[dict]) -> list[dict]:
    reviewed = []
    for i, (orig, audit) in enumerate(zip(original_rows, audit_rows)):
        query = orig["query"]
        orig_label = orig["label"]
        suggested = audit["suggested_label"]
        if orig_label == "通用知识":
            final = "通用知识"
        else:  # orig_label == 专业咨询
            if suggested == "专业咨询":
                final = "专业咨询"
            elif suggested == "通用知识":
                final = "专业咨询" if "人工智能专业需要学习哪些数学课程" in query else "通用知识"
            else:
                final = "剔除"
        reviewed.append(
            {
                "id": i,
                "query": query,
                "original_label": orig_label,
                "suggested_label": suggested,
                "final_label": final,
                "reason": audit.get("reason", ""),
            }
        )
    return reviewed


def generate_professional(client: OpenAI, deduper: Deduper, target_new: int) -> list[dict]:
    results: list[dict] = []
    attempts = 0
    topic_idx = 0
    while len(results) < target_new and attempts < MAX_RETRIES:
        attempts += 1
        # 每次覆盖 2 个主题, 轮换推进
        topics = [PROFESSIONAL_TOPICS[topic_idx % len(PROFESSIONAL_TOPICS)]]
        topic_idx += 1
        if topic_idx % 2 == 0:
            topics.append(PROFESSIONAL_TOPICS[topic_idx % len(PROFESSIONAL_TOPICS)])
        recent = [r["query"] for r in results[-10:]]
        prompt = (
            f"主题：{topics[0]}\n"
            + (f"主题：{topics[1]}\n" if len(topics) > 1 else "")
            + f"请生成 {BATCH_SIZE} 条标签为「专业咨询」的用户查询。\n"
            + (f"不要和这些已生成的重复或意思相近：{recent}\n" if recent else "")
            + "只输出 JSONL，每行 {\"query\": \"...\", \"label\": \"专业咨询\"}"
        )
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                extra_body={"thinking": {"type": config.LLM_THINKING}} if config.LLM_THINKING else None,
            )
            content = resp.choices[0].message.content or ""
        except Exception as e:
            print(f"  [专业咨询] 第{attempts}次调用失败: {e}")
            time.sleep(2)
            continue

        items = extract_json_objects(content)
        candidates = [
            str(obj.get("query", "")).strip()
            for obj in items
            if obj.get("label") == "专业咨询" and str(obj.get("query", "")).strip()
        ]
        candidates = list(dict.fromkeys(candidates))
        accepted, rejected = deduper.filter_candidates(candidates)
        added = 0
        for q in accepted:
            if len(results) >= target_new:
                break
            results.append({"query": q, "label": "专业咨询"})
            added += 1
        print(
            f"  [专业咨询] 第{attempts}次调用: 解析 {len(items)} 条, 候选 {len(candidates)}, "
            f"去重丢弃 {len(rejected)}, 新增 {added}, 累计 {len(results)}/{target_new}"
        )
    return results[:target_new]


def main() -> None:
    random.seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)

    original_rows = read_jsonl(ORIGINAL_DATA)
    audit_rows = list(csv.DictReader(open(AUDIT_CSV, encoding="utf-8-sig")))
    if len(original_rows) != len(audit_rows):
        raise RuntimeError(f"原始数据 {len(original_rows)} 与审核表 {len(audit_rows)} 条数不一致")
    reviewed = build_reviewed_audit(original_rows, audit_rows)

    # 写修正后的审核表
    with open(REVIEWED_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "query", "original_label", "suggested_label", "final_label", "reason"]
        )
        writer.writeheader()
        writer.writerows(reviewed)

    from collections import Counter
    final_counts = Counter(r["final_label"] for r in reviewed)
    print("审核修正后原数据分布:", dict(final_counts))

    original_professional = [{"query": r["query"], "label": "专业咨询"} for r in reviewed if r["final_label"] == "专业咨询"]
    original_general = [{"query": r["query"], "label": "通用知识"} for r in reviewed if r["final_label"] == "通用知识"]
    excluded = [r for r in reviewed if r["final_label"] == "剔除"]
    write_jsonl(os.path.join(OUT_DIR, "excluded_other_subject_or_service.jsonl"),
                [{"query": r["query"], "original_label": r["original_label"]} for r in excluded])

    # 通用知识: 原数据中的通用知识 + 之前增强生成的通用知识(已去重过) 补到 600
    old_general = read_jsonl(OLD_AUG_GENERIC)
    need_general = TARGET_GENERIC - len(original_general)
    if need_general > len(old_general):
        raise RuntimeError(f"通用知识不够: 需要 {need_general}, 只有旧增强 {len(old_general)}")
    selected_general = old_general[:need_general]
    general_rows = original_general + selected_general
    print(f"通用知识: 原数据 {len(original_general)} + 旧增强选取 {len(selected_general)} = {len(general_rows)}")

    # 专业咨询: 原数据 36 条 + 基于文档新生成 target 条
    need_professional = TARGET_PROFESSIONAL - len(original_professional)
    print(f"专业咨询: 原数据 {len(original_professional)} 条, 还需生成 {need_professional} 条")

    # 初始化去重器: 原始 486 条全部 + 通用知识候选(旧增强)
    deduper = Deduper()
    all_existing_queries = [r["query"] for r in original_rows] + [r["query"] for r in old_general]
    print(f"加载去重向量: {len(all_existing_queries)} 条 ...")
    deduper.add_existing(all_existing_queries)

    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    if need_professional > 0:
        print(f"\n开始生成 {need_professional} 条基于文档的「专业咨询」...")
        new_professional = generate_professional(client, deduper, need_professional)
    else:
        new_professional = []
    write_jsonl(NEW_PROFESSIONAL, new_professional)

    professional_rows = original_professional + new_professional

    # 合并 & 打乱 v3
    v3_rows = professional_rows + general_rows
    random.shuffle(v3_rows)
    write_jsonl(OUT_V3, v3_rows)

    g = sum(1 for r in v3_rows if r["label"] == "通用知识")
    p = sum(1 for r in v3_rows if r["label"] == "专业咨询")
    print(f"\n===== v3 完成: {len(v3_rows)} 条 | 通用知识 {g} | 专业咨询 {p} =====")
    print(f"写出: {OUT_V3}")
    print(f"写出: {NEW_PROFESSIONAL}")
    print(f"写出: {REVIEWED_CSV}")

    # 生成 summary
    lines = [
        "# v3 数据集构建摘要",
        "",
        "## 原始 486 条审核修正结果",
        "",
        "| final_label | 条数 |",
        "|---|---:|",
        f"| 专业咨询 | {final_counts.get('专业咨询', 0)} |",
        f"| 通用知识 | {final_counts.get('通用知识', 0)} |",
        f"| 剔除 | {final_counts.get('剔除', 0)} |",
        "",
        "## v3 组成",
        "",
        f"- 总条数: {len(v3_rows)}",
        f"- 专业咨询: {len(professional_rows)} = 原数据保留 {len(original_professional)} + 文档依据新生成 {len(new_professional)}",
        f"- 通用知识: {len(general_rows)} = 原数据保留 {len(original_general)} + 旧增强复用 {len(selected_general)}",
        f"- 剔除(未进入 v3): {len(excluded)} 条，保存在 `data/v3/excluded_other_subject_or_service.jsonl`",
        "",
        "## 新生成专业咨询样例 (20 条)",
        "",
    ]
    for item in random.sample(new_professional, min(20, len(new_professional))):
        lines.append(f"- {item['query']}")
    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n===== 新生成专业咨询样例 (15 条) =====")
    for item in random.sample(new_professional, min(15, len(new_professional))):
        print(" -", item["query"])


if __name__ == "__main__":
    main()
