"""审核原始 486 条分类数据，按 ai_data 知识库范围给出建议标签.

原始数据: data/model_generic_5000.json
依据: data/v3/ai_data_knowledge_outline.md (课程大纲 + LLM基础知识 两份文档)

输出:
  - data/v3/audit_original_486.csv   (id, query, original_label, suggested_label, reason)
  - data/v3/audit_original_486.md    (统计摘要 + 全部明细表)

建议标签:
  专业咨询: 问题可由 ai_data 两份文档回答（AI课程内容/大纲/项目/优势 + LLM基础知识）
  通用知识: 数学计算、编程代码、通用计算机概念、常识等，不需要查这两份文档
  剔除: 其他学科培训咨询(Java/测试/大数据/运维/前端/UI等)或培训服务咨询(学费/报名/校区/师资/时间/优惠/试听/就业等)，以及无法归类的闲聊
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from collections import Counter

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from openai import OpenAI

from base.config import config

ORIGINAL_DATA = os.path.join(_PROJECT_ROOT, "data", "model_generic_5000.json")
OUT_DIR = os.path.join(_PROJECT_ROOT, "data", "v3")
OUT_CSV = os.path.join(OUT_DIR, "audit_original_486.csv")
OUT_MD = os.path.join(OUT_DIR, "audit_original_486.md")
BATCH_SIZE = 15
MAX_RETRIES = 3

ALLOWED = {"专业咨询", "通用知识", "剔除"}

SYSTEM_PROMPT = """你是数据集审核员。我们要判断每条用户 query 应该属于哪一类，依据只有知识库 ai_data 里的两份文档：

【知识库范围】
文档A《人工智能就业课课程大纲》：
- 学科定位/课程介绍（人工智能开发V6.0课程、机器学习+深度学习技术栈、大模型/NLP方向）
- 课程优势（热门岗位覆盖、与大厂合作、垂直行业大模型、NLP/大模型解决方案与技术栈）
- 课程新增技术（新增大模型开发基础与项目；升级机器学习、NLP项目1、NLP项目）
- 九个阶段的课程大纲：1大模型语言基础、2大模型语言进阶、3数据处理与统计分析、4机器学习、5深度学习基础、6NLP自然语言处理基础、7NLP项目1、8NLP项目2、9大模型开发基础与项目；每阶段的可解决现实问题/核心竞争力
- 就业/培养方向
文档B《LLM基础知识》：
- LLM背景与定义、参数量>10B、语言模型发展三阶段（BERT/GPT/XLNet → BART/T5/GPT-3 → ChatGPT/GPT-4等）
- 语言模型定义（句子概率、链式法则、预测下一个词）
- N-gram（马尔可夫假设、unigram/bigram/trigram、概率计算、优缺点）
- 神经网络语言模型（输入/隐藏/输出层、softmax、优缺点）
- Transformer预训练语言模型（GPT/BERT/T5、预训练与微调、优缺点）
- 大语言模型（Scaling Law、GPT-3、Few-shot/上下文学习/能力涌现、LLaMA/PaLM/ERNIE/GLM）
- 语言模型评估指标：BLEU、ROUGE、困惑度PPL（定义/公式/计算）

【分类标准】
1. "专业咨询": 这条 query 问的内容可以由上述两份文档回答，例如大语言模型/语言模型/N-gram/神经网络语言模型/Transformer/预训练微调/Scaling Law/能力涌现/BLEU/ROUGE/困惑度/人工智能就业课的课程定位、优势、阶段课程内容、项目等。
2. "通用知识": 数学计算、编程代码(Python/Java/SQL/前端等)、通用计算机基础概念(操作系统/数据库/网络/数据结构等文档未覆盖的内容)、生活常识等，不需要查这两份文档。
3. "剔除": 问其他学科的培训课程或服务（Java/测试/大数据/运维/前端/UI/产品经理/网络安全等课程、大纲、学费），或任何 IT 培训服务相关咨询（学费、报名、优惠、分期、校区地址、住宿、上课时间、周期、师资老师、班主任、试听、就业推荐、简历、证书、退费、发票、招生简章、奖学金等），以及与上述无关的闲聊/不明确内容。

【输出要求】
只输出 JSONL（每行一个 JSON 对象，不要代码块/解释），对象字段：
{"id": <id>, "label": "专业咨询|通用知识|剔除", "reason": "<20字以内简短理由>"}
必须对每个输入 id 输出一行，不要漏掉。"""


def call_batch(client: OpenAI, items: list[dict]) -> dict[int, tuple[str, str]]:
    """对一批样本调用 DeepSeek, 返回 {id: (label, reason)}."""
    lines = [json.dumps({"id": it["id"], "query": it["query"]}, ensure_ascii=False) for it in items]
    user_prompt = "请审核以下查询：\n" + "\n".join(lines)
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=2000,
                extra_body={"thinking": {"type": config.LLM_THINKING}} if config.LLM_THINKING else None,
            )
            content = resp.choices[0].message.content or ""
            text = re.sub(r"^```(?:jsonl?|json)?\s*", "", content.strip())
            text = re.sub(r"\s*```$", "", text)
            result = {}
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
                except json.JSONDecodeError:
                    continue
                if "id" in obj and obj.get("label") in ALLOWED:
                    result[int(obj["id"])] = (obj["label"], str(obj.get("reason", "")))
            if len(result) == len(items):
                return result
            missing = [it["id"] for it in items if it["id"] not in result]
            time.sleep(1)
            items = [it for it in items if it["id"] in missing]
            lines = [json.dumps({"id": it["id"], "query": it["query"]}, ensure_ascii=False) for it in items]
            user_prompt = "请审核以下查询：\n" + "\n".join(lines)
        except Exception as e:
            print(f"  批次调用失败 (尝试 {attempt+1}): {e}")
            time.sleep(2)
    return result


def main() -> None:
    rows = [json.loads(line) for line in open(ORIGINAL_DATA, encoding="utf-8") if line.strip()]
    items = [
        {"id": i, "query": r["query"], "original_label": r["label"]}
        for i, r in enumerate(rows)
    ]
    print(f"待审核: {len(items)} 条")

    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    all_result: dict[int, tuple[str, str]] = {}
    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start : start + BATCH_SIZE]
        res = call_batch(client, batch)
        all_result.update(res)
        print(f"  已审核 {min(start + BATCH_SIZE, len(items))}/{len(items)} (本批返回 {len(res)}/{len(batch)})")

    # 对未返回的兜底标为 剔除(待人工核实)
    os.makedirs(OUT_DIR, exist_ok=True)
    audit_rows = []
    for it in items:
        label, reason = all_result.get(it["id"], ("剔除", "LLM 未返回结果，待人工确认"))
        audit_rows.append(
            {
                "id": it["id"],
                "query": it["query"],
                "original_label": it["original_label"],
                "suggested_label": label,
                "reason": reason,
            }
        )

    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "query", "original_label", "suggested_label", "reason"])
        writer.writeheader()
        writer.writerows(audit_rows)

    # 统计摘要
    pairs = Counter((r["original_label"], r["suggested_label"]) for r in audit_rows)
    summary_lines = [
        "# 原始 486 条数据审核表",
        "",
        f"- 原始数据: `{ORIGINAL_DATA}`",
        "- 审核依据: `data/v3/ai_data_knowledge_outline.md`",
        f"- 明细 CSV: `{OUT_CSV}`",
        "",
        "## 标签迁移统计（原标签 -> 建议标签）",
        "",
        "| 原标签 | 建议标签 | 条数 |",
        "|---|---|---:|",
    ]
    for (old, new), cnt in sorted(pairs.items(), key=lambda x: (x[0][0], -x[1])):
        summary_lines.append(f"| {old} | {new} | {cnt} |")
    summary_lines += [
        "",
        "## 建议标签总数",
        "",
        f"- 专业咨询: {sum(1 for r in audit_rows if r['suggested_label'] == '专业咨询')}",
        f"- 通用知识: {sum(1 for r in audit_rows if r['suggested_label'] == '通用知识')}",
        f"- 剔除: {sum(1 for r in audit_rows if r['suggested_label'] == '剔除')}",
        "",
        "## 明细",
        "",
        "| id | query | 原标签 | 建议标签 | 理由 |",
        "|---:|---|---|---|---|",
    ]
    for r in audit_rows:
        q = r["query"].replace("|", "\\|").replace("\n", " ")
        reason = str(r["reason"]).replace("|", "\\|").replace("\n", " ")
        summary_lines.append(f"| {r['id']} | {q} | {r['original_label']} | {r['suggested_label']} | {reason} |")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print("\n审核完成:")
    for (old, new), cnt in sorted(pairs.items(), key=lambda x: (x[0][0], -x[1])):
        print(f"  {old} -> {new}: {cnt}")
    print(f"写出: {OUT_CSV}")
    print(f"写出: {OUT_MD}")


if __name__ == "__main__":
    main()
