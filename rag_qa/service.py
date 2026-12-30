# 该脚本用于: 业务服务层.
# 把 BM25 FAQ、RAG 问答、对话记忆封装成 IntegratedQAService,
# 供命令行入口(rag_qa/main.py)和 Web API(app.py)共同调用, 避免业务逻辑散落在路由函数里.

from __future__ import annotations

import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from openai import OpenAI

from base.config import config as conf
from base.logger import logger
from mysql_qa import BM25Search, MySQLClient, RedisClient
from rag_qa.core.memory import ConversationMemory
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.vector_store import VectorStore


class IntegratedQAService:
    """完整问答业务: FAQ 优先 -> RAG 兜底 -> 读写对话记忆."""

    def __init__(self):
        # 1. LLM 客户端 (DeepSeek, OpenAI 兼容接口)
        self.client = OpenAI(api_key=conf.LLM_API_KEY, base_url=conf.LLM_BASE_URL)
        if not conf.LLM_API_KEY:
            logger.warning("LLM_API_KEY 为空: 请检查 config.ini [llm] api_key 或 DEEPSEEK_API_KEY 环境变量")

        # 2. 向量库 + RAG 系统
        self.vector_store = VectorStore(
            collection_name=conf.MILVUS_COLLECTION_NAME,
            host=conf.MILVUS_HOST,
            port=conf.MILVUS_PORT,
            database=conf.MILVUS_DATABASE_NAME,
        )
        self.rag_system = RAGSystem(self.vector_store, self.call_llm)

        # 3. BM25 FAQ 搜索 (初始化失败时降级为直接走 RAG)
        self.bm25_search = None
        self.mysql_client = None
        try:
            self.mysql_client = MySQLClient()
            self.redis_client = RedisClient()
            self.bm25_search = BM25Search(self.redis_client, self.mysql_client)
        except Exception as e:
            logger.error(f"初始化 BM25 FAQ 搜索失败, 将跳过 FAQ 直接走 RAG: {e}")

        # 4. 对话记忆 (初始化失败时降级为不使用历史)
        self.memory = None
        try:
            self.memory = ConversationMemory()
        except Exception as e:
            logger.error(f"初始化对话记忆失败, 将不使用历史: {e}")

    def call_llm(self, prompt: str) -> str:
        """调用 DeepSeek 生成答案 (关闭 thinking)."""
        try:
            extra_body = {"thinking": {"type": conf.LLM_THINKING}} if conf.LLM_THINKING else None
            completion = self.client.chat.completions.create(
                model=conf.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手."},
                    {"role": "user", "content": prompt},
                ],
                temperature=conf.LLM_TEMPERATURE,
                extra_body=extra_body,
            )
            if completion.choices and completion.choices[0].message:
                return completion.choices[0].message.content
            logger.error("LLM API 调用返回无效响应或空消息")
            return "错误: LLM返回无效响应"
        except Exception as e:
            logger.error(f"LLM API 调用失败: {e}")
            return f"错误: 调用LLM失败 - {e}"

    def query(
        self,
        query: str,
        source_filter: str | None = None,
        user_id: str = "local_user",
        session_id: str = "default",
    ) -> dict:
        """
        处理一轮问答.
        :return: 包含 answer / route / category / strategy / rewritten_query / session_id / processing_time 的 dict
        """
        start_time = time.time()
        query = (query or "").strip()
        if not query:
            raise ValueError("query 不能为空")

        if source_filter and source_filter not in conf.VALID_SOURCES:
            logger.warning(f"无效的学科类别 '{source_filter}', 将不过滤")
            source_filter = None

        logger.info(
            f"处理 API 查询: '{query}', user_id={user_id}, session_id={session_id}, 学科过滤={source_filter}"
        )

        # 1. 读取对话记忆 (MySQL 长期摘要 + Redis 最近对话)
        summary, history = "", []
        if self.memory is not None:
            try:
                summary, history = self.memory.get_context(user_id, session_id)
            except Exception as e:
                logger.error(f"读取对话记忆失败, 本轮不使用历史: {e}")

        # 2. FAQ 优先: BM25 命中直接返回
        if self.bm25_search is not None:
            try:
                faq_answer, need_rag = self.bm25_search.search(
                    query, threshold=conf.FAQ_SIMILARITY_THRESHOLD
                )
            except Exception as e:
                logger.error(f"BM25 FAQ 搜索异常, 跳过 FAQ 走 RAG: {e}")
                faq_answer, need_rag = None, True

            if faq_answer and not need_rag:
                if self.memory is not None:
                    self.memory.add_round(user_id, session_id, query, str(faq_answer))
                return {
                    "answer": str(faq_answer),
                    "route": "faq",
                    "category": None,
                    "strategy": None,
                    "rewritten_query": query,
                    "session_id": session_id,
                    "processing_time": round(time.time() - start_time, 3),
                }

        # 3. FAQ 未命中 -> 走 RAG 系统
        details = self.rag_system.generate_answer(
            query,
            source_filter=source_filter,
            history=history,
            summary=summary,
            return_details=True,
        )
        answer = str(details.get("answer", ""))
        category = details.get("category")
        route = "generic" if category == "通用知识" else "rag"

        if self.memory is not None:
            try:
                self.memory.add_round(user_id, session_id, query, answer)
            except Exception as e:
                logger.error(f"写入对话记忆失败: {e}")

        return {
            "answer": answer,
            "route": route,
            "category": category,
            "strategy": details.get("strategy"),
            "rewritten_query": details.get("rewritten_query", query),
            "session_id": session_id,
            "processing_time": round(time.time() - start_time, 3),
        }

    def get_history(self, user_id: str, session_id: str) -> dict:
        """读取某个会话的记忆: 长期摘要 + 最近对话."""
        if self.memory is None:
            return {"summary": "", "history": []}
        summary, history = self.memory.get_context(user_id, session_id)
        return {"summary": summary, "history": history}

    def clear_history(self, user_id: str, session_id: str) -> None:
        """清空某个会话的短期历史和长期摘要."""
        if self.memory is not None:
            self.memory.clear(user_id, session_id)

    def close(self):
        """释放数据库连接等资源."""
        if self.mysql_client is not None:
            self.mysql_client.close()
        if self.memory is not None:
            self.memory.close()
