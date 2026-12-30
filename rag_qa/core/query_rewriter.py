# 该脚本用于: 检索前的 query 改写.
# 结合对话历史, 把带指代/省略的当前问题改写为一个独立可理解、可检索的问题(standalone query).
# 注意: 与检索策略内部的 query 变换(HyDE / 子查询 / 回溯问题)不同, 本模块发生在分类之后、策略选择之前.

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.config import config
from base.logger import logger
from openai import OpenAI
from rag_qa.core.prompts import RAGPrompts

# 最多保留最近多少轮对话历史
MAX_HISTORY_TURNS = 5


def normalize_history(history) -> list[dict]:
    """校验对话历史格式, 只保留有效的 {question, answer} 条目, 并截取最近 MAX_HISTORY_TURNS 轮."""
    if not isinstance(history, list):
        return []
    valid_history = []
    for item in history:
        if isinstance(item, dict) and "question" in item and "answer" in item:
            valid_history.append({"question": str(item["question"]), "answer": str(item["answer"])})
        else:
            logger.warning(f"无效的历史条目, 已忽略: {item}")
    return valid_history[-MAX_HISTORY_TURNS:]


def format_history(history: list[dict]) -> str:
    """把规范化后的对话历史格式化为提示词可用的文本."""
    if not history:
        return ""
    return "\n".join(f"Q: {item['question']}\nA: {item['answer']}" for item in history)


class QueryRewriter:
    """检索前 query 改写器: 结合对话历史消解指代、补全省略, 输出独立问题."""

    def __init__(self):
        # 1. 初始化 OpenAI 兼容客户端 (本机使用 DeepSeek)
        self.client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
        # 2. 获取 query 改写提示模板
        self.rewrite_prompt_template = RAGPrompts.query_rewrite_prompt()

    def _call_llm(self, prompt: str) -> str:
        """调用大模型执行改写, 失败返回空字符串, 由上层兜底回退到原 query."""
        try:
            extra_body = {"thinking": {"type": config.LLM_THINKING}} if config.LLM_THINKING else None
            completion = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个严谨的查询改写助手，只输出改写后的问题。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=config.LLM_TEMPERATURE,
                extra_body=extra_body,
            )
            return completion.choices[0].message.content if completion.choices else ""
        except Exception as e:
            logger.error(f"query 改写调用 LLM 失败: {e}")
            return ""

    @staticmethod
    def _clean_output(text: str) -> str:
        """清理模型输出: 只取第一行非空内容, 去掉常见前缀和成对引号."""
        for line in text.splitlines():
            line = line.strip()
            if line:
                for prefix in ("改写后的问题:", "改写后的问题：", "改写后问题:", "改写后问题：", "问题:", "问题："):
                    if line.startswith(prefix):
                        line = line[len(prefix):].strip()
                        break
                for left, right in (('"', '"'), ("'", "'"), ("“", "”"), ("「", "」")):
                    if line.startswith(left) and line.endswith(right) and len(line) >= 2:
                        line = line[1:-1].strip()
                return line
        return ""

    def rewrite(self, query: str, history: list[dict] | None = None, summary: str = "") -> str:
        """
        结合长期摘要与最近对话历史改写当前问题.
        :param query: 用户当前问题(原始 query)
        :param history: 对话历史, 列表元素为 {'question': ..., 'answer': ...}
        :param summary: 长期对话摘要(可选)
        :return: 改写后的独立问题; 无历史且无摘要/改写失败时返回原 query
        """
        valid_history = normalize_history(history)
        summary = (summary or "").strip()
        if not valid_history and not summary:
            return query

        history_context = format_history(valid_history)
        prompt = self.rewrite_prompt_template.format(
            summary=summary or "（无）",
            history=history_context or "（无）",
            query=query,
        )
        rewritten_query = self._clean_output(self._call_llm(prompt))

        # 兜底: 模型输出为空时回退到原 query
        if not rewritten_query:
            logger.warning(f"query 改写结果为空, 回退原 query: '{query}'")
            return query

        if rewritten_query != query:
            logger.info(f"query 改写: '{query}' -> '{rewritten_query}'")
        return rewritten_query


if __name__ == '__main__':
    rewriter = QueryRewriter()
    # 无历史: 应直接返回原 query, 不调用 LLM
    print("无历史:", rewriter.rewrite("AI学科的课程大纲是什么？"))
    # 有历史: 消解指代
    demo_history = [
        {"question": "AI学科的学费是多少？", "answer": "AI学科相关课程费用请咨询招生老师。"},
    ]
    print("有历史:", rewriter.rewrite("那学制呢？", demo_history))
    print("有摘要:", rewriter.rewrite("那学制呢？", [], summary="用户咨询 AI 学科的学费和学制。"))
