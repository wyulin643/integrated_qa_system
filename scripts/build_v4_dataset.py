"""方案 A 数据集 v4:
专业咨询 = 只问 AI 课程/课程大纲/项目/优势/就业等「必须查课程资料」的问题
通用知识 = 所有概念/原理/代码/数学/常识题 (包括 LLM/机器学习/Transformer/N-gram/BLEU 等概念)

构成:
  专业咨询 600 = 原数据保留 36 + 基于课程大纲新生成 564
  通用知识 600 = 直接复用 v3 的 600 条通用知识 (原数据保留 132 + 旧增强 468, 均为概念/通用类)

输出:
  - data/model_generic_v4.jsonl
  - data/v4/professional_new_course_grounded.jsonl
  - data/v4/v4_summary.md
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from collections import Counter

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from openai import OpenAI

from base.config import config
from generate_augmented_data import Deduper, extract_json_objects

ORIGINAL_DATA = os.path.join(_PROJECT_ROOT, "data", "model_generic_5000.json")
REVIEWED_CSV = os.path.join(_PROJECT_ROOT, "data", "v3", "audit_original_486_reviewed.csv")
V3_DATA = os.path.join(_PROJECT_ROOT, "data", "model_generic_v3.jsonl")
OUT_DIR = os.path.join(_PROJECT_ROOT, "data", "v4")
NEW_PROFESSIONAL = os.path.join(OUT_DIR, "professional_new_course_grounded.jsonl")
OUT_V4 = os.path.join(_PROJECT_ROOT, "data", "model_generic_v4.jsonl")
SUMMARY_MD = os.path.join(OUT_DIR, "v4_summary.md")

TARGET_GENERIC = 600
TARGET_PROFESSIONAL = 600
BATCH_SIZE = 20
MAX_RETRIES = 60
TEMPERATURE = 0.8
MAX_TOKENS = 2400

# 课程大纲主题（仅课程内容/项目/优势/阶段/就业，不包含纯概念定义）
COURSE_TOPICS = [
    "课程整体结构：九个部分 + 赠送内容（图像分析基础、多模态大模型综合项目）、V6.0课程",
    "课程定位/学科介绍：AI开发学科、培养目标、机器学习+深度学习技术栈、大模型与NLP方向",
    "课程优势一~四：热门岗位覆盖、大厂合作共建课程、垂直行业大模型赋能、覆盖NLP/大模型解决方案与技术栈",
    "课程新增/升级技术：新增大模型开发基础与项目；升级机器学习、NLP项目1、NLP项目",
    "第一部分 大模型语言基础：Python基础/判断/循环/字符串容器/函数/文件/异常模块包/聊天机器人实战(Streamlit+LangChain)",
    "第一部分案例：Streamlit+LangChain聊天机器人项目介绍、能解决什么现实问题、需掌握的能力",
    "第二部分 大模型语言进阶：面向对象/深浅拷贝/闭包装饰器/网络编程/多线程和生成器/正则表达式",
    "第三部分 数据处理与统计分析：Linux/MySQL/SQL/Numpy/Pandas数据清洗与整理/可视化/RFM项目",
    "第四部分 机器学习：KNN/线性回归/逻辑回归/决策树/集成学习/KMeans/电力负荷预测案例",
    "第五部分 深度学习基础：PyTorch/神经网络基础/CNN/RNN/反向传播课程内容",
    "第六部分 NLP自然语言处理基础：文本处理/词向量/RNN系列/注意力机制/Transformer/Seq2Seq/FastText/迁移学习",
    "第七部分 NLP项目1：基线模型(随机森林/FastText)/BERT迁移学习/模型量化/剪枝/知识蒸馏/项目解决现实问题",
    "第八部分 NLP项目2：知识图谱/Neo4j/实体抽取/关系抽取/知识融合/医疗问答/项目流程",
    "第九部分 大模型开发基础与项目：Prompt工程/FunctionCall/AIAgent/向量知识库/Langchain/RAG/微调/模型部署",
    "各阶段的可解决的现实问题、可掌握的核心竞争力、项目实战、毕业能做什么",
    "学习路径/阶段顺序/课程难度/适合人群/就业方向与岗位",
]

SYSTEM_PROMPT = """你是中文用户问题生成器。根据《人工智能就业课课程大纲》(AI学科)，生成用户咨询「这门课程本身」的问题。
【专业咨询】只包括：问课程大纲、课程内容、阶段安排、项目内容、课程优势、新增/升级技术、培养目标、就业方向、学习路径等课程相关信息（必须查课程资料才能准确回答）。
要求：
1. 只输出 JSONL，每行 {"query": "...", "label": "专业咨询"}，不要任何解释或代码块。
2. 必须围绕「这门课程/课程大纲/第几部分/某个项目/课程优势/就业方向」等来问，例如：『第一部分大模型语言基础学哪些模块？』『NLP项目2用到Neo4j吗？』『课程升级了哪些内容？』。
3. 不要生成纯概念/原理题（例如『什么是Transformer』『N-gram优缺点是什么』『BLEU怎么算』『过拟合怎么解决』），这些属于通用知识，不查课程资料；但可以问『课程里第几阶段讲Transformer』『NLP基础部分会讲注意力机制吗』这类课程内容问题。
4. 不要问学费、报名、优惠、折扣、分期、校区、地址、师资、老师、班主任、试听、退费、发票、上课时间、奖学金等培训服务问题。
5. 像真实用户一样提问：长短句、口语化/正式混合；每条都不同、不要互相改写；覆盖尽量多的阶段/模块/项目/优势。"""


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


def generate_professional(client: OpenAI, deduper: Deduper, target_new: int) -> list[dict]:
    results: list[dict] = []
    attempts = 0
    topic_idx = 0
    while len(results) < target_new and attempts < MAX_RETRIES:
        attempts += 1
        topic = COURSE_TOPICS[topic_idx % len(COURSE_TOPICS)]
        topic_idx += 1
        recent = [r["query"] for r in results[-10:]]
        prompt = (
            f"主题：{topic}\n"
            f"请生成 {BATCH_SIZE} 条标签为「专业咨询」的课程咨询类用户查询。\n"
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
            f"  [专业咨询] 第{attempts}次调用: 解析 {len(items)}, 候选 {len(candidates)}, "
            f"去重丢弃 {len(rejected)}, 新增 {added}, 累计 {len(results)}/{target_new}"
        )
    return results[:target_new]


def main() -> None:
    random.seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)
    original_rows = read_jsonl(ORIGINAL_DATA)
    reviewed = list(csv.DictReader(open(REVIEWED_CSV, encoding="utf-8-sig")))
    if len(original_rows) != len(reviewed):
        raise RuntimeError("原始数据与审核表条数不一致")

    # 方案 A: 原数据保留: 专业咨询 36, 通用知识 132 (其余 318 剔除)
    original_professional = [
        {"query": r["query"], "label": "专业咨询"} for r in reviewed if r["final_label"] == "专业咨询"
    ]
    v3_rows = read_jsonl(V3_DATA)
    v3_general = [r for r in v3_rows if r["label"] == "通用知识"]
    print(
        f"原数据保留: 专业咨询 {len(original_professional)} | v3 通用知识: {len(v3_general)}"
    )
    if len(v3_general) != TARGET_GENERIC:
        print(f"提示: v3 通用知识不是 {TARGET_GENERIC} 条, 当前 {len(v3_general)} 条")

    # 去重器: 原数据 486 + v3 通用知识 600
    deduper = Deduper()
    seed_queries = [r["query"] for r in original_rows] + [r["query"] for r in v3_general]
    print(f"加载去重向量: {len(seed_queries)} 条 ...")
    deduper.add_existing(seed_queries)

    need_professional = TARGET_PROFESSIONAL - len(original_professional)
    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    print(f"\n开始生成 {need_professional} 条课程咨询类「专业咨询」...")
    new_professional = generate_professional(client, deduper, need_professional)
    write_jsonl(NEW_PROFESSIONAL, new_professional)

    professional_rows = original_professional + new_professional
    v4_rows = professional_rows + v3_general
    random.shuffle(v4_rows)
    write_jsonl(OUT_V4, v4_rows)

    g = sum(1 for r in v4_rows if r["label"] == "通用知识")
    p = sum(1 for r in v4_rows if r["label"] == "专业咨询")
    print(f"\n===== v4 完成: {len(v4_rows)} 条 | 通用知识 {g} | 专业咨询 {p} =====")
    print(f"写出: {OUT_V4}")
    print(f"写出: {NEW_PROFESSIONAL}")

    lines = [
        "# v4 数据集构建摘要（方案 A）",
        "",
        "定义：专业咨询 = 只问 AI 课程/大纲/阶段/项目/优势/就业等课程信息；",
        "      通用知识 = 所有概念/原理/代码/数学/常识（含 LLM/Transformer/N-gram/BLEU 等概念）。",
        "",
        f"- 总条数: {len(v4_rows)} | 专业咨询 {p} | 通用知识 {g}",
        f"- 专业咨询组成: 原数据保留 {len(original_professional)} + 课程大纲新生成 {len(new_professional)}",
        f"- 通用知识组成: 复用 v3 通用知识 {len(v3_general)}",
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
