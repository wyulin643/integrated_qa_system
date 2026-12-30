# 该脚本用于: 基于 BM25 的 FAQ 搜索.
# 流程: 校验 query -> 查 Redis 答案缓存 -> jieba 分词 -> BM25 打分 -> softmax 归一化
#      -> 最高分 >= 阈值 -> 回 MySQL 查答案 -> 写 Redis 缓存并返回; 否则返回未命中, 交给 RAG.
# 阈值来自 config.ini [retrieval] faq_similarity_threshold = 0.85.

import numpy as np
from rank_bm25 import BM25Okapi

from base.config import config as conf
from base.logger import logger
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.utils.preprocess import content_tokens, preprocess_text

# Redis 缓存键: 原始问题列表 / 分词后问题列表
ORIGINAL_QUESTIONS_KEY = "qa_original_questions"
TOKENIZED_QUESTIONS_KEY = "qa_tokenized_questions"


class BM25Search:
    """封装 FAQ 数据加载、BM25 建索引、相似度计算与答案检索."""

    def __init__(self, redis_client: RedisClient, mysql_client: MySQLClient):
        self.redis_client = redis_client
        self.mysql_client = mysql_client
        self.bm25: BM25Okapi | None = None
        self.questions: list[list[str]] | None = None          # 分词后的问题
        self.original_questions: list[str] | None = None       # 原始问题文本
        self.question_content_sets: list[set[str]] | None = None  # 每个 FAQ 问题的核心词集合
        self._load_data()

    def _load_data(self):
        """优先从 Redis 加载问题列表; 缓存未命中或数据不完整则从 MySQL 加载并写回 Redis."""
        original_questions = self.redis_client.get_data(ORIGINAL_QUESTIONS_KEY)
        tokenized_questions = self.redis_client.get_data(TOKENIZED_QUESTIONS_KEY)

        # 1. 校验缓存: 两个 key 都要有, 且长度一致
        cache_valid = (
            isinstance(original_questions, list)
            and isinstance(tokenized_questions, list)
            and len(original_questions) == len(tokenized_questions) > 0
        )
        if not cache_valid:
            logger.info("Redis 中 FAQ 问题缓存未命中, 从 MySQL 加载...")
            # 2. 从 MySQL 读取启用的问题, 统一成 list[str] (原项目这里混用 tuple 和 str, 已修正)
            rows = self.mysql_client.fetch_questions()
            if not rows:
                logger.warning("未从 MySQL 加载到任何 FAQ 问题, BM25 不可用")
                return

            original_questions = [row[0] for row in rows]
            # 3. 用和查询同一套预处理逻辑分词
            tokenized_questions = [preprocess_text(q) for q in original_questions]

            # 4. 写回 Redis, 下次启动直接读缓存
            self.redis_client.set_data(ORIGINAL_QUESTIONS_KEY, original_questions)
            self.redis_client.set_data(TOKENIZED_QUESTIONS_KEY, tokenized_questions)

        self.original_questions = original_questions
        self.questions = tokenized_questions
        # 预先计算每个 FAQ 问题的核心词集合, 用于后续"核心词覆盖率"校验
        self.question_content_sets = [set(content_tokens(q)) for q in self.original_questions]
        # 5. 初始化 BM25 模型 (Okapi BM25; 由 rank_bm25 根据语料自动统计 idf 和文档平均长度)
        self.bm25 = BM25Okapi(self.questions)
        logger.info(f"BM25 模型初始化成功, FAQ 问题数: {len(self.questions)}")

    @staticmethod
    def _softmax(scores):
        """把 BM25 原始分数转成概率分布, 便于用统一阈值判断."""
        scores = np.asarray(scores, dtype=float)
        if scores.size == 0:
            return scores
        # 减去最大值防止 exp 溢出
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / np.sum(exp_scores)

    def search(
        self,
        query: str,
        threshold: float | None = None,
        min_coverage: float | None = None,
    ) -> tuple[str | None, bool]:
        """
        检索与 query 最相似的 FAQ 问题并返回答案.
        :param query: 用户查询文本
        :param threshold: 相似度阈值; None 时使用 config 中的 FAQ_SIMILARITY_THRESHOLD
        :param min_coverage: query 核心词被 FAQ 问题覆盖的最低比例; None 时使用 config 中的 FAQ_MIN_TOKEN_COVERAGE
        :return: (answer, need_rag)
                 命中: (答案, False)
                 未命中或异常: (None, True)
        """
        if threshold is None:
            threshold = conf.FAQ_SIMILARITY_THRESHOLD
        if min_coverage is None:
            min_coverage = conf.FAQ_MIN_TOKEN_COVERAGE

        # 1. 校验 query
        if not query or not isinstance(query, str) or not query.strip():
            logger.error("无效查询: 查询为空或者非字符串类型")
            return None, True

        # 2. 先查 Redis 答案缓存, 命中直接返回
        cached_answer = self.redis_client.get_answer(query)
        if cached_answer:
            return cached_answer, False

        # 3. BM25 不可用 (例如 MySQL 没数据) 时直接交给 RAG
        if self.bm25 is None or not self.original_questions:
            logger.warning("BM25 模型未初始化, 跳过 FAQ 搜索")
            return None, True

        try:
            # 4. 查询分词 -> 与建索引时使用同一套预处理
            query_tokens = preprocess_text(query)
            if not query_tokens:
                logger.warning(f"查询分词结果为空: '{query}'")
                return None, True

            # 5. 计算 query 和所有 FAQ 问题的 BM25 分数, 并做 softmax 归一化
            scores = self.bm25.get_scores(query_tokens)
            softmax_scores = self._softmax(scores)

            # 6. 找最高分, 并计算 query 核心词被该 FAQ 问题覆盖的比例
            best_idx = int(np.argmax(softmax_scores))
            best_score = float(softmax_scores[best_idx])
            best_question = self.original_questions[best_idx]
            query_content = set(content_tokens(query))
            question_content = self.question_content_sets[best_idx]
            coverage = (
                len(query_content & question_content) / len(query_content)
                if query_content
                else 0.0
            )
            logger.info(
                f"BM25 最高匹配: 分数={best_score:.4f}, 原始分={float(scores[best_idx]):.3f}, "
                f"核心词覆盖率={coverage:.2f}, FAQ 问题='{best_question}'"
            )

            # 7. 分数和核心词覆盖率都达标才算可靠命中 -> 回 MySQL 查答案 -> 写入 Redis 缓存
            if best_score >= threshold and coverage >= min_coverage:
                answer = self.mysql_client.fetch_answer(best_question)
                if answer:
                    self.redis_client.set_answer(query, answer)
                    logger.info(f"FAQ 命中, 相似度: {best_score:.4f}, 覆盖率: {coverage:.2f}, 查询: '{query}'")
                    return answer, False

            # 8. 未达标: 返回未命中, 由上层流程继续走 RAG
            logger.info(
                f"FAQ 未命中, 最高分 {best_score:.4f}(阈值 {threshold:.4f}), "
                f"覆盖率 {coverage:.2f}(门槛 {min_coverage:.2f})"
            )
            return None, True
        except Exception as e:
            logger.error(f"BM25 FAQ 搜索异常: {e}")
            return None, True


if __name__ == "__main__":
    # 测试代码: 需要本机 MySQL / Redis 已启动
    redis_client = RedisClient()
    mysql_client = MySQLClient()
    try:
        bm25_search = BM25Search(redis_client, mysql_client)
        for demo_query in [
            "用上下文管理器实现函数运行时间的计算?",
            "Python好学吗",
        ]:
            answer, need_rag = bm25_search.search(demo_query)
            print(f"query={demo_query!r} -> need_rag={need_rag}, answer={str(answer)[:60]!r}")
    finally:
        mysql_client.close()
