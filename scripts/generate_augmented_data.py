"""用 DeepSeek 生成查询分类的增强数据(带字面+语义去重).

流程:
  1. 读取原始数据 model_generic_5000.json (486 条, 不改动)
  2. 对已存在的 augmented_*.jsonl 做去重清洗(和原数据 + 彼此之间)
     - 字面去重: 字符 bigram Jaccard >= 0.72 或 SequenceMatcher >= 0.85
     - 语义去重: bge-m3 embedding 余弦相似度 >= 0.88 (调本机 8003 /embed)
  3. 用 DeepSeek 继续生成, 直到两类总数各达到 TARGET_TOTAL_*
  4. 写出 augmented_generic.jsonl / augmented_professional.jsonl
     并合并生成 data/model_generic_v2.jsonl (原数据 + 增强数据)

注意: 需要本机 embedding 服务(8003)在运行 (EduRAG/scripts/start.sh embedding).
"""

from __future__ import annotations

import difflib
import json
import os
import random
import re
import sys
import time

import numpy as np
import requests

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from openai import OpenAI

from base.config import config

# ==================== 配置区 ====================
TARGET_TOTAL_GENERIC = 600        # 最终「通用知识」总条数(含原始 129 条)
TARGET_TOTAL_PROFESSIONAL = 600   # 最终「专业咨询」总条数(含原始 357 条)
BATCH_SIZE = 20                   # 每次让模型生成多少条
MAX_RETRIES = 50                  # 每类最多调用多少次
TEMPERATURE = 0.8                 # 生成温度: 高一点更多样
MAX_TOKENS = 2500                 # 单次回复最大 token
EMBED_BATCH_SIZE = 32

# 去重阈值
LEXICAL_JACCARD_THRESHOLD = 0.72
LEXICAL_SEQ_THRESHOLD = 0.85
EMBED_COSINE_THRESHOLD = 0.88

ORIGINAL_DATA = os.path.join(_PROJECT_ROOT, "data", "model_generic_5000.json")
OUT_GENERIC = os.path.join(_PROJECT_ROOT, "data", "augmented_generic.jsonl")
OUT_PROFESSIONAL = os.path.join(_PROJECT_ROOT, "data", "augmented_professional.jsonl")
OUT_V2 = os.path.join(_PROJECT_ROOT, "data", "model_generic_v2.jsonl")

GENERIC_CATEGORIES = [
    "数学计算题（加减乘除、阶乘、百分比、方程等）",
    "代码生成（Python/Java/SQL/前端/C 等写一段代码）",
    "代码纠错与语法解释（报错原因、某语法/关键字怎么用）",
    "计算机概念与原理（操作系统、网络、数据库、机器学习概念等）",
    "技术学习路线/学习建议（某个技术好不好学、先学什么、怎么入门）",
    "带学科词的通用问题（提到 Java/Python/运维/AI/Linux 等，但实际问的是技术概念或学习建议，不是问课程/收费/报名）",
    "职场/行业技术常识（岗位职责区别、技术趋势等，不要健康/生活类）",
]

PROFESSIONAL_CATEGORIES = [
    "课程内容与课程大纲（某学科课程学什么、包含哪些项目）",
    "学费、优惠、分期、价格相关",
    "上课时间、周期、班型（周末班/脱产班/线上课）",
    "校区地址、住宿、交通、试听课",
    "师资介绍、老师背景、班主任服务",
    "报名流程、咨询方式、就业服务、证书、发票、退款",
    "口语化/省略式问法（例如：AI 班多少钱、测试课周末上吗）",
]

# 专业咨询可选学科，让生成时轮换，增加多样性
SUBJECTS = ["AI", "Java", "Python", "前端", "测试", "大数据", "运维", "UI设计", "产品经理", "算法", "网络安全", "云计算"]

SYSTEM_PROMPT = """你是一个中文查询数据生成器。请严格按照定义生成真实、多样化的用户查询语句。

定义：
- 通用知识：数学计算、代码生成/纠错、概念与原理、技术学习路线、IT/职场技术常识等，可由通用大模型直接回答的问题。
- 专业咨询：与 IT 教育培训机构服务相关的查询，如课程详情/大纲、师资、项目内容、培训周期、地点、时间、费用、优惠、报名、试听、就业服务、发票、退款等。

要求：
1. 只输出 JSONL 格式（每行一个 JSON 对象），不要输出其他文字或代码块标记。
2. 每个 JSON 对象只包含两个键："query" 和 "label"，label 必须是 "通用知识" 或 "专业咨询"。
3. 句子要像真实用户提问：长度、语气、标点多样化，可以是口语化、省略句、错别字。
4. 严格避免重复和改写：不要生成与已有问题意思相同或只换几个字的问题；每一条都要换学科/场景/句式。
5. 通用知识类优先围绕 IT/编程/计算机/学习建议；生活健康类常识最多占本批 1/10。
6. 不要输出解释或多余文字。"""


# ==================== 文本/语义去重 ====================
def normalize(query: str) -> str:
    q = re.sub(r"\s+", "", query.lower())
    return re.sub(r"[，。？！,.?!、；;：:（）()\"'“”‘’]", "", q)


def char_ngrams(s: str, n: int = 2) -> set[str]:
    return {s[i : i + n] for i in range(max(0, len(s) - n + 1))}


def jaccard(a: str, b: str) -> float:
    A, B = char_ngrams(a), char_ngrams(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


class Deduper:
    """维护已有 query 的规范化文本和向量, 判断新 query 是否近似重复."""

    def __init__(self):
        self.queries: list[str] = []
        self.norms: list[str] = []
        self.vectors: np.ndarray | None = None
        self.embed_url = config.EMBEDDING_BASE_URL.rstrip("/") + config.EMBEDDING_ENDPOINT

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            resp = requests.post(self.embed_url, json={"texts": batch}, timeout=60)
            resp.raise_for_status()
            for row in resp.json()["dense"]:
                arr = np.asarray(row, dtype=np.float32)
                norm = np.linalg.norm(arr)
                if norm > 0:
                    arr = arr / norm
                out.append(arr)
        return out

    def _add_with_vectors(self, queries: list[str], vectors: list[np.ndarray]) -> None:
        self.queries.extend(queries)
        self.norms.extend(normalize(q) for q in queries)
        if vectors:
            mat = np.vstack(vectors)
            self.vectors = mat if self.vectors is None or len(self.vectors) == 0 else np.vstack([self.vectors, mat])

    def add_existing(self, queries: list[str]) -> None:
        if queries:
            self._add_with_vectors(queries, self._embed(queries))

    def _is_lexical_duplicate(self, norm_q: str, existing_norm: str) -> bool:
        if norm_q == existing_norm:
            return True
        la, lb = len(norm_q), len(existing_norm)
        if min(la, lb) == 0 or max(la, lb) / min(la, lb) > 1.8:
            return False
        if jaccard(norm_q, existing_norm) >= LEXICAL_JACCARD_THRESHOLD:
            return True
        return difflib.SequenceMatcher(None, norm_q, existing_norm).ratio() >= LEXICAL_SEQ_THRESHOLD

    def filter_candidates(self, candidates: list[str]) -> tuple[list[str], list[str]]:
        """返回 (保留下来的新 query 列表, 被判为重复而丢弃的列表); 保留的会加入内部去重集合."""
        if not candidates:
            return [], []
        embs = self._embed(candidates)
        accepted_q: list[str] = []
        accepted_vecs: list[np.ndarray] = []
        rejected: list[str] = []
        accepted_vec_mat: np.ndarray | None = None

        for q, vec in zip(candidates, embs):
            nq = normalize(q)
            is_dup = False
            # 1) 字面相似度
            for n_existing in self.norms:
                if self._is_lexical_duplicate(nq, n_existing):
                    is_dup = True
                    break
            # 2) 语义相似度 (和已有库)
            if not is_dup and self.vectors is not None and len(self.vectors) > 0:
                if float((self.vectors @ vec).max()) >= EMBED_COSINE_THRESHOLD:
                    is_dup = True
            # 3) 语义相似度 (和本批已接受的)
            if not is_dup and accepted_vec_mat is not None:
                if float((accepted_vec_mat @ vec).max()) >= EMBED_COSINE_THRESHOLD:
                    is_dup = True
            if is_dup:
                rejected.append(q)
                continue
            accepted_q.append(q)
            accepted_vecs.append(vec)
            accepted_vec_mat = np.vstack(accepted_vecs)

        self._add_with_vectors(accepted_q, accepted_vecs)
        return accepted_q, rejected


# ==================== 生成 ====================
def extract_json_objects(text: str) -> list[dict]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:jsonl?|json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    items = []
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
                items.append(obj)
        except json.JSONDecodeError:
            continue
    return items


def generate_for_label(
    client: OpenAI,
    deduper: Deduper,
    label: str,
    target_new_count: int,
    categories: list[str],
) -> list[dict]:
    """生成指定标签的 target_new_count 条新 query(已去重)."""
    results: list[dict] = []
    attempts = 0
    while len(results) < target_new_count and attempts < MAX_RETRIES:
        attempts += 1
        chosen = random.sample(categories, k=min(3, len(categories)))
        if label == "通用知识":
            subject_hint = "学科/语言尽量在 Python、Java、C、前端、SQL、Linux、网络、操作系统、数据库、AI 之间轮换。"
        else:
            subject_hint = f"学科尽量在 {'、'.join(random.sample(SUBJECTS, 3))} 之间轮换，场景不要重复。"
        recent = [r["query"] for r in results[-10:]]
        prompt = (
            f"请生成 {BATCH_SIZE} 条标签为「{label}」的用户查询。\n"
            f"可以覆盖这些方向：\n" + "\n".join(f"- {c}" for c in chosen) + "\n"
            f"{subject_hint}\n"
            + (f"不要和这些已生成的查询重复或意思相近：{recent}\n" if recent else "")
            + f"只输出 JSONL，每行一个对象，例如：{{\"query\": \"...\", \"label\": \"{label}\"}}"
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
            print(f"  [{label}] 第{attempts}次调用失败: {e}")
            time.sleep(2)
            continue

        items = extract_json_objects(content)
        candidates = [
            str(obj.get("query", "")).strip()
            for obj in items
            if obj.get("label") == label and str(obj.get("query", "")).strip()
        ]
        # 批内先做精确去重, 再整体做语义/字面去重
        candidates = list(dict.fromkeys(candidates))
        accepted, rejected = deduper.filter_candidates(candidates)
        added = 0
        for q in accepted:
            if len(results) >= target_new_count:
                break
            results.append({"query": q, "label": label})
            added += 1
        print(
            f"  [{label}] 第{attempts}次调用: 解析 {len(items)} 条, 候选 {len(candidates)} 条, "
            f"去重丢弃 {len(rejected)} 条, 新增 {added} 条, 累计 {len(results)}/{target_new_count}"
        )
    return results[:target_new_count]


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    random.seed(42)
    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)

    original_rows = read_jsonl(ORIGINAL_DATA)
    original_queries = [r["query"] for r in original_rows]
    orig_generic = sum(1 for r in original_rows if r["label"] == "通用知识")
    orig_professional = sum(1 for r in original_rows if r["label"] == "专业咨询")
    print(f"原始数据: {len(original_rows)} | 通用知识 {orig_generic} | 专业咨询 {orig_professional}")

    # 1. 去重集合先放入原始数据
    deduper = Deduper()
    deduper.add_existing(original_queries)
    print(f"已加载原始数据向量: {len(original_queries)} 条")

    # 2. 清洗已有的增强数据(如果存在)
    old_generic = read_jsonl(OUT_GENERIC)
    old_professional = read_jsonl(OUT_PROFESSIONAL)
    kept_generic: list[dict] = []
    kept_professional: list[dict] = []

    if old_generic:
        qs = [r["query"] for r in old_generic if r.get("label") == "通用知识"]
        acc, rej = deduper.filter_candidates(qs)
        kept_generic = [{"query": q, "label": "通用知识"} for q in acc]
        print(f"清洗旧增强-通用知识: {len(qs)} -> 保留 {len(acc)} (丢弃 {len(rej)})")
    if old_professional:
        qs = [r["query"] for r in old_professional if r.get("label") == "专业咨询"]
        acc, rej = deduper.filter_candidates(qs)
        kept_professional = [{"query": q, "label": "专业咨询"} for q in acc]
        print(f"清洗旧增强-专业咨询: {len(qs)} -> 保留 {len(acc)} (丢弃 {len(rej)})")

    # 3. 计算还需要生成多少
    have_generic = orig_generic + len(kept_generic)
    have_professional = orig_professional + len(kept_professional)
    need_generic = max(0, TARGET_TOTAL_GENERIC - have_generic)
    need_professional = max(0, TARGET_TOTAL_PROFESSIONAL - have_professional)
    print(f"当前合计: 通用知识 {have_generic} | 专业咨询 {have_professional}")
    print(f"需要新增: 通用知识 {need_generic} | 专业咨询 {need_professional}")

    # 4. 生成新数据
    new_generic: list[dict] = []
    new_professional: list[dict] = []
    if need_generic > 0:
        print(f"\n开始生成 {need_generic} 条「通用知识」...")
        new_generic = generate_for_label(client, deduper, "通用知识", need_generic, GENERIC_CATEGORIES)
    if need_professional > 0:
        print(f"\n开始生成 {need_professional} 条「专业咨询」...")
        new_professional = generate_for_label(
            client, deduper, "专业咨询", need_professional, PROFESSIONAL_CATEGORIES
        )

    # 5. 写回增强数据文件 + 合并 v2
    all_aug_generic = kept_generic + new_generic
    all_aug_professional = kept_professional + new_professional
    write_jsonl(OUT_GENERIC, all_aug_generic)
    write_jsonl(OUT_PROFESSIONAL, all_aug_professional)

    v2_rows = original_rows + all_aug_generic + all_aug_professional
    # v2 洗牌, 避免原始数据和增强数据分块排列
    random.shuffle(v2_rows)
    write_jsonl(OUT_V2, v2_rows)

    print("\n===== 完成 =====")
    print(f"增强-通用知识: {len(all_aug_generic)} 条 (其中新增 {len(new_generic)}) -> {OUT_GENERIC}")
    print(f"增强-专业咨询: {len(all_aug_professional)} 条 (其中新增 {len(new_professional)}) -> {OUT_PROFESSIONAL}")
    g_count = sum(1 for r in v2_rows if r["label"] == "通用知识")
    p_count = sum(1 for r in v2_rows if r["label"] == "专业咨询")
    print(f"v2 合并数据: {len(v2_rows)} 条 | 通用知识 {g_count} | 专业咨询 {p_count} -> {OUT_V2}")

    # 6. 随机抽检打印
    print("\n===== 新增通用知识样例 (10 条) =====")
    for item in random.sample(new_generic, min(10, len(new_generic))) if new_generic else []:
        print(" -", item["query"])
    print("\n===== 新增专业咨询样例 (10 条) =====")
    for item in random.sample(new_professional, min(10, len(new_professional))) if new_professional else []:
        print(" -", item["query"])


if __name__ == "__main__":
    main()
