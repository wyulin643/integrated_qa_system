# 该脚本用于: RAG系统的核心逻辑 -> 整合 查询分类(意图识别), 策略选择, 文档检索 和 答案生成.

import os
import sys
import time

# 路径配置: 将 rag_qa 目录和项目根目录加入模块搜索路径
current_dir = os.path.dirname(os.path.abspath(__file__))        # .../integrated_qa_system/rag_qa/core
rag_qa_path = os.path.dirname(current_dir)                      # .../integrated_qa_system/rag_qa
project_root = os.path.dirname(rag_qa_path)                     # .../integrated_qa_system
for _p in (project_root, rag_qa_path):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from base.config import config as conf
from base.logger import logger
from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.query_classifier import QueryClassifier
from rag_qa.core.query_rewriter import QueryRewriter, format_history, normalize_history
from rag_qa.core.strategy_selector import StrategySelector
from rag_qa.core.vector_store import VectorStore


class RAGSystem:
    """封装 RAG 系统的完整流程: 查询分类 -> query 改写 -> 策略选择 -> 文档检索 -> 答案生成."""

    def __init__(self, vector_store, llm):
        """
        :param vector_store: 向量数据库对象 (VectorStore), 提供混合检索 + 重排功能.
        :param llm: 大语言模型调用函数, 接收提示文本返回模型生成的回答.
        """
        # 1. 保存向量数据库对象
        self.vector_store = vector_store
        # 2. 保存大模型调用函数
        self.llm = llm
        # 3. 加载 RAG 提示模板
        self.rag_prompt = RAGPrompts.rag_prompt()
        # 4. 初始化查询分类器 (模型路径来自 config: /home/user9763/models/bert_query_classifier)
        self.query_classifier = QueryClassifier(conf.CLASSIFIER_MODEL_PATH)
        # 5. 初始化策略选择器
        self.strategy_selector = StrategySelector()
        # 6. 初始化检索前 query 改写器
        self.query_rewriter = QueryRewriter()

    # ---------- HyDE: 假设答案检索 ----------
    def _retrieve_with_hyde(self, query, source_filter=None):
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query}')")
        hyde_prompt_template = RAGPrompts.hyde_prompt()
        try:
            # 1. 调用大模型生成假设答案
            hypo_answer = self.llm(hyde_prompt_template.format(query=query)).strip()
            logger.info(f"HyDE 生成的假设答案: '{hypo_answer}'")
            # 2. 用假设答案做混合检索 + 重排
            return self.vector_store.hybrid_search_with_rerank(
                hypo_answer, k=conf.RETRIEVAL_K, source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"HyDE 策略执行失败: {e}")
            return []

    # ---------- 子查询检索 ----------
    def _retrieve_with_subqueries(self, query, source_filter=None):
        logger.info(f"使用子查询策略进行检索 (查询: '{query}')")
        subquery_prompt_template = RAGPrompts.subquery_prompt()
        try:
            # 1. 调用大模型生成子查询列表
            subqueries_text = self.llm(subquery_prompt_template.format(query=query)).strip()
            subqueries = [q.strip() for q in subqueries_text.split("\n") if q.strip()]
            logger.info(f"生成的子查询: {subqueries}")
            if not subqueries:
                logger.warning("未能生成有效的子查询")
                return []

            # 2. 对每个子查询分别检索, 汇总结果
            all_docs = []
            for sub_q in subqueries:
                docs = self.vector_store.hybrid_search_with_rerank(
                    sub_q, k=conf.RETRIEVAL_K, source_filter=source_filter
                )
                all_docs.extend(docs)
                logger.info(f"子查询 '{sub_q}' 检索到 {len(docs)} 个文档")

            # 3. 按文档内容去重
            unique_docs_dict = {doc.page_content: doc for doc in all_docs}
            unique_docs = list(unique_docs_dict.values())
            logger.info(f"所有子查询共检索到 {len(all_docs)} 个文档, 去重后剩 {len(unique_docs)} 个")
            return unique_docs
        except Exception as e:
            logger.error(f"子查询策略执行失败: {e}")
            return []

    # ---------- 回溯问题检索 ----------
    def _retrieve_with_backtracking(self, query, source_filter=None):
        logger.info(f"使用回溯问题策略进行检索 (查询: '{query}')")
        backtrack_prompt_template = RAGPrompts.backtracking_prompt()
        try:
            simplified_query = self.llm(backtrack_prompt_template.format(query=query)).strip()
            logger.info(f"生成的回溯问题: '{simplified_query}'")
            return self.vector_store.hybrid_search_with_rerank(
                simplified_query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"回溯问题策略执行失败: {e}")
            return []

    # ---------- 根据策略检索并筛选最终上下文 ----------
    def retrieve_and_merge(self, query, source_filter=None, strategy=None):
        """
        统一入口: 根据指定策略(或自动选择策略)调用对应检索方法, 筛选最终用于生成答案的上下文文档.
        :return: list[Document]
        """
        # 1. 如果未指定检索策略, 自动选择检索策略
        if not strategy:
            strategy = self.strategy_selector.select_strategy(query)

        # 2. 根据策略调用对应的检索方法
        if strategy == "回溯问题检索":
            ranked_sub_chunks = self._retrieve_with_backtracking(query, source_filter=source_filter)
        elif strategy == "子查询检索":
            ranked_sub_chunks = self._retrieve_with_subqueries(query, source_filter=source_filter)
        elif strategy == "假设问题检索":
            ranked_sub_chunks = self._retrieve_with_hyde(query, source_filter=source_filter)
        else:  # 默认 -> 直接检索
            logger.info(f"使用直接检索策略 (查询: '{query}')")
            ranked_sub_chunks = self.vector_store.hybrid_search_with_rerank(
                query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )

        # 3. 截取前 conf.CANDIDATE_M 个文档(控制上下文长度)
        logger.info(f"策略 {strategy} 检索到 {len(ranked_sub_chunks)} 个候选文档")
        final_context_docs = ranked_sub_chunks[: conf.CANDIDATE_M]
        logger.info(f"最终选取 {len(final_context_docs)} 个文档作为上下文")
        return final_context_docs

    # ---------- 对外核心接口: 生成答案 ----------
    def generate_answer(self, query, source_filter=None, history=None, summary="", return_details=False):
        """
        接收用户查询, 自动完成 'query 改写 -> 查询分类 -> 策略选择 -> 文档检索 -> 答案生成' 全流程.
        :param query: 用户当前问题(原始 query)
        :param source_filter: 检索来源过滤条件, 仅对'专业咨询'生效
        :param history: 最近对话历史(可选), 列表元素为 {'question': ..., 'answer': ...}
        :param summary: 长期对话摘要(可选, 来自 MySQL chat_summary)
        :param return_details: 为 True 时返回包含 answer/contexts/strategy 等字段的 dict(供评估使用)
        :return: 默认返回最终答案文本(str); return_details=True 时返回 dict
        """
        start_time = time.time()
        logger.info(f"开始处理查询: {query}, 学科过滤: {source_filter}")

        # 0. 规范化对话历史, 并把长期摘要 + 最近对话拼成最终生成用的历史文本
        history_list = normalize_history(history)
        history_text = format_history(history_list)
        summary = (summary or "").strip()
        history_context_parts = []
        if summary:
            history_context_parts.append(f"长期对话摘要:\n{summary}")
        if history_text:
            history_context_parts.append(f"最近对话:\n{history_text}")
        history_context = "\n\n".join(history_context_parts)

        # 1. 检索前 query 改写: 结合长期摘要 + 最近对话消解指代/补全省略;
        #    无历史且无摘要时 rewrite 原样返回, 不调用 LLM.
        #    注意: 改写放在分类之前, 否则"那学制呢？"这类省略问法会被误判为通用知识而跳过检索.
        rewritten_query = self.query_rewriter.rewrite(query, history_list, summary=summary)

        # 2. 查询分类: 意图识别 ('通用知识' 或 '专业咨询'), 使用改写后的问题分类
        query_category = self.query_classifier.predict_category(rewritten_query)

        # 3. 通用知识 -> 直接调用 LLM 生成答案, 无需检索
        if query_category == "通用知识":
            logger.info("查询为通用知识, 直接调用LLM生成答案")
            prompt_input = self.rag_prompt.format(
                context="",
                history=history_context,
                question=rewritten_query,
                phone=conf.CUSTOMER_SERVICE_PHONE,
            )
            try:
                answer = self.llm(prompt_input)
            except Exception as e:
                logger.error(f'直接调用LLM失败: {e}')
                answer = f"抱歉,处理您的通用知识问题时出错,请联系人工客服: {conf.CUSTOMER_SERVICE_PHONE}"

            processing_time = time.time() - start_time
            logger.info(f"通用知识查询处理完成, 耗时: {processing_time:.3f}s, 查询问题: {query}")
            if return_details:
                return {
                    "answer": answer,
                    "category": query_category,
                    "strategy": None,
                    "rewritten_query": rewritten_query,
                    "contexts": [],
                    "context_metadata": [],
                }
            return answer

        # 4. 专业咨询 -> 完整 RAG 流程: 策略选择 -> 文档检索 -> 结合上下文生成答案
        logger.info("查询为专业咨询, 执行完整 RAG 流程")
        # 后续策略选择、query 变换、检索、最终生成均使用改写后的问题
        strategy = self.strategy_selector.select_strategy(rewritten_query)
        context_docs = self.retrieve_and_merge(rewritten_query, source_filter=source_filter, strategy=strategy)

        # 构建上下文文本
        if context_docs:
            context = "\n\n".join([doc.page_content for doc in context_docs])
            logger.info(f"构建上下文完成, 包含 {len(context_docs)} 个文档块")
        else:
            context = ""
            logger.info("未检索到相关文档, 上下文为空")

        # 构建 LLM 提示
        prompt_input = self.rag_prompt.format(
            context=context,
            history=history_context,
            question=rewritten_query,
            phone=conf.CUSTOMER_SERVICE_PHONE,
        )
        try:
            answer = self.llm(prompt_input)
        except Exception as e:
            logger.error(f'调用LLM失败: {e}')
            answer = f"抱歉,处理您的 专业咨询 问题时出错,请联系人工客服: {conf.CUSTOMER_SERVICE_PHONE}"

        processing_time = time.time() - start_time
        logger.info(f"查询处理完成, 耗时: {processing_time:.3f}s, 查询问题: {query}")
        if return_details:
            context_metadata = []
            for doc in context_docs:
                meta = getattr(doc, "metadata", {}) or {}
                context_metadata.append(
                    {
                        "source": meta.get("source"),
                        "parent_id": meta.get("parent_id"),
                        "article_id": meta.get("article_id"),
                    }
                )
            return {
                "answer": answer,
                "category": query_category,
                "strategy": strategy,
                "rewritten_query": rewritten_query,
                "contexts": [doc.page_content for doc in context_docs],
                "context_metadata": context_metadata,
            }
        return answer


# 测试代码.
if __name__ == '__main__':
    # 1. 实例化向量数据库
    vector_store = VectorStore()
    # 2. 定义大语言模型调用函数 (DeepSeek, OpenAI 兼容接口)
    llm = StrategySelector().call_llm
    # 3. 创建 RAGSystem 实例
    rag_system = RAGSystem(vector_store, llm)
    # 4. 测试生成答案
    answer = rag_system.generate_answer('AI学科的课程内容是什么', source_filter='ai')
    print(answer)
