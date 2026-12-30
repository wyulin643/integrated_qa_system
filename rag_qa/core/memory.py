# 该脚本用于: 对话记忆系统 (上下文工程中的 Memory 模块).
# 分工:
#   - Redis 短期记忆: 每个 (user_id, session_id) 一个 List, 保存最近对话原始轮次
#   - MySQL 长期记忆: chat_summary 表, 保存滚动摘要 (按 user_id + session_id 隔离)
# 压缩规则:
#   每轮 RPUSH 后, 若窗口轮数 > max_rounds 或 token 估算 > token_limit:
#     1) 对整个窗口做滚动摘要: 旧摘要 + 窗口内未摘要过的轮次 -> 新摘要
#     2) UPSERT 写 MySQL chat_summary (covered_until 记录已摘要到的 round_id, 保证幂等)
#     3) 成功后 LTRIM Redis, 只保留整个窗口里最新的一半
#   摘要失败或 MySQL 写入失败时, 不裁剪 Redis, 避免丢历史.

import json
import os
import re
import sys
import time

# 路径配置: 保证直接运行本脚本也能导入 base / rag_qa
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pymysql
import redis
from openai import OpenAI

from base.config import config as conf
from base.logger import logger
from rag_qa.core.prompts import RAGPrompts


def estimate_tokens(text: str) -> int:
    """保守估算文本 token 数: 汉字/标点/英文数字串各按约 1 token 计 (不依赖具体模型 tokenizer)."""
    if not text:
        return 0
    text = str(text)
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    english_or_number = len(re.findall(r"[A-Za-z0-9_]+", text))
    symbols = len(re.findall(r"[^\s\u4e00-\u9fffA-Za-z0-9_]", text))
    return chinese + english_or_number + symbols


class ConversationMemory:
    """对话记忆模块: Redis 短期原始对话 + MySQL 长期滚动摘要."""

    def __init__(
        self,
        max_rounds: int | None = None,
        token_limit: int | None = None,
        prompt_rounds: int | None = None,
        prompt_token_limit: int | None = None,
        ttl_days: int | None = None,
        llm=None,
    ):
        # 1. 阈值配置: 默认来自 config.ini [memory], 测试时可传入覆盖
        self.max_rounds = max_rounds if max_rounds is not None else conf.MEMORY_MAX_ROUNDS
        self.token_limit = token_limit if token_limit is not None else conf.MEMORY_TOKEN_LIMIT
        self.prompt_rounds = prompt_rounds if prompt_rounds is not None else conf.MEMORY_PROMPT_ROUNDS
        self.prompt_token_limit = (
            prompt_token_limit if prompt_token_limit is not None else conf.MEMORY_PROMPT_TOKEN_LIMIT
        )
        self.ttl_days = ttl_days if ttl_days is not None else conf.MEMORY_TTL_DAYS

        # 2. 可选: 测试时注入自定义 LLM 摘要函数 (接收 prompt 返回 str)
        self.llm = llm
        self._llm_client = None

        # 3. 连接 Redis
        self.redis = redis.StrictRedis(
            host=conf.REDIS_HOST,
            port=conf.REDIS_PORT,
            password=conf.REDIS_PASSWORD,
            db=conf.REDIS_DB,
            decode_responses=True,
        )
        self.redis.ping()

        # 4. 连接 MySQL 并确保 chat_summary 表存在
        self.conn = pymysql.connect(
            host=conf.MYSQL_HOST,
            port=conf.MYSQL_PORT,
            user=conf.MYSQL_USER,
            password=conf.MYSQL_PASSWORD,
            database=conf.MYSQL_DATABASE,
            charset="utf8mb4",
        )
        self._ensure_summary_table()

        # 5. 长期摘要 Prompt 模板
        self.summary_prompt = RAGPrompts.history_summary_prompt()

    # ---------- Redis key ----------
    @staticmethod
    def history_key(user_id: str, session_id: str) -> str:
        return f"chat:history:{user_id}:{session_id}"

    # ---------- MySQL 表与摘要读写 ----------
    def _ensure_summary_table(self):
        """确保长期摘要表 chat_summary 存在."""
        sql = """
        CREATE TABLE IF NOT EXISTS chat_summary (
            id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY COMMENT '主键',
            user_id VARCHAR(64) NOT NULL COMMENT '用户 ID',
            session_id VARCHAR(36) NOT NULL COMMENT '会话 ID',
            summary LONGTEXT NOT NULL COMMENT '滚动长期摘要',
            covered_until BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT '已摘要到的 round_id',
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
            updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
            UNIQUE KEY uk_user_session (user_id, session_id),
            KEY idx_user (user_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='会话长期摘要表'
        """
        cur = self.conn.cursor()
        try:
            cur.execute(sql)
            self.conn.commit()
        finally:
            cur.close()

    def _get_summary_row(self, user_id: str, session_id: str) -> tuple[str, int]:
        """读取 (summary, covered_until); 不存在返回 ('', 0)."""
        cur = self.conn.cursor()
        try:
            cur.execute(
                "SELECT summary, covered_until FROM chat_summary WHERE user_id = %s AND session_id = %s",
                (user_id, session_id),
            )
            row = cur.fetchone()
            return (row[0] or "", int(row[1] or 0)) if row else ("", 0)
        finally:
            cur.close()

    def _upsert_summary(self, user_id: str, session_id: str, summary: str, covered_until: int):
        """幂等写入长期摘要 (唯一键 user_id + session_id)."""
        cur = self.conn.cursor()
        try:
            cur.execute(
                """
                INSERT INTO chat_summary (user_id, session_id, summary, covered_until)
                VALUES (%s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    summary = VALUES(summary),
                    covered_until = VALUES(covered_until)
                """,
                (user_id, session_id, summary, covered_until),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        finally:
            cur.close()

    # ---------- 短期历史读写 ----------
    def _load_rounds(self, key: str) -> list[dict]:
        """读取 Redis List 中的所有原始轮次, 跳过损坏的 JSON 条目."""
        rounds = []
        for raw in self.redis.lrange(key, 0, -1):
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and "question" in item and "answer" in item:
                rounds.append(item)
        return rounds

    def get_context(self, user_id: str, session_id: str) -> tuple[str, list[dict]]:
        """
        拼 prompt 前读取记忆: MySQL 长期摘要 + Redis 最近若干轮 (受轮数和 token 预算限制).
        :return: (summary, history), history 按时间顺序排列, 元素为 {'question', 'answer'}
        """
        summary, _ = self._get_summary_row(user_id, session_id)
        key = self.history_key(user_id, session_id)

        # 1. 取最近 prompt_rounds 轮
        rounds = []
        if self.prompt_rounds > 0:
            raw_list = self.redis.lrange(key, -self.prompt_rounds, -1)
            for raw in raw_list:
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and "question" in item and "answer" in item:
                    rounds.append(item)

        # 2. 从最新往旧累加 token, 超过 prompt_token_limit 就丢弃更旧的 (至少保留最新 1 轮)
        selected = []
        used_tokens = 0
        for item in reversed(rounds):
            item_tokens = estimate_tokens(item["question"]) + estimate_tokens(item["answer"])
            if selected and used_tokens + item_tokens > self.prompt_token_limit:
                break
            selected.append(item)
            used_tokens += item_tokens
        selected.reverse()

        history = [
            {"question": str(item["question"]), "answer": str(item["answer"])}
            for item in selected
        ]
        return summary, history

    # ---------- 写入 + 触发压缩 ----------
    def add_round(self, user_id: str, session_id: str, question: str, answer: str):
        """一轮问答完成后追加到 Redis, 并在超过窗口阈值时执行摘要 + 裁剪."""
        if not question or answer is None:
            logger.warning("add_round 收到空问题或空答案, 跳过写入")
            return

        key = self.history_key(user_id, session_id)
        # round_id 用微秒时间戳: 单调递增, 且 Redis key 过期重建后也不会和 MySQL covered_until 冲突
        round_id = int(time.time() * 1_000_000)
        item = {
            "round_id": round_id,
            "question": str(question),
            "answer": str(answer),
            "ts": int(time.time()),
        }
        try:
            self.redis.rpush(key, json.dumps(item, ensure_ascii=False))
            if self.ttl_days > 0:
                self.redis.expire(key, self.ttl_days * 86400)

            rounds = self._load_rounds(key)
            total_tokens = sum(
                estimate_tokens(r["question"]) + estimate_tokens(r["answer"]) for r in rounds
            )
            if len(rounds) > self.max_rounds or total_tokens > self.token_limit:
                self._summarize_and_trim(user_id, session_id, key)
        except redis.RedisError as e:
            logger.error(f"Redis 写入对话历史失败: {e}")
        except Exception as e:
            # 摘要/裁剪失败不应影响正常回答
            logger.error(f"对话记忆处理失败: {e}")

    def _default_call_llm(self, prompt: str) -> str:
        """默认摘要 LLM 调用 (DeepSeek, OpenAI 兼容接口); 失败返回空字符串."""
        try:
            if self._llm_client is None:
                self._llm_client = OpenAI(api_key=conf.LLM_API_KEY, base_url=conf.LLM_BASE_URL)
            extra_body = {"thinking": {"type": conf.LLM_THINKING}} if conf.LLM_THINKING else None
            completion = self._llm_client.chat.completions.create(
                model=conf.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个严谨的对话摘要助手，只输出摘要正文。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=conf.LLM_TEMPERATURE,
                max_tokens=conf.LLM_MAX_TOKENS,
                extra_body=extra_body,
            )
            return completion.choices[0].message.content if completion.choices else ""
        except Exception as e:
            logger.error(f"长期摘要调用 LLM 失败: {e}")
            return ""

    def _summarize_and_trim(self, user_id: str, session_id: str, key: str) -> bool:
        """
        触发压缩: 整个窗口做滚动摘要 -> 写 MySQL -> 裁剪 Redis 保留最新一半.
        :return: 是否完成摘要与裁剪 (失败返回 False, Redis 保持原样)
        """
        rounds = self._load_rounds(key)
        n = len(rounds)
        if n == 0:
            return True

        # 保留整个窗口最新的一半; 1 轮时至少保留 1 轮
        keep = max(1, n // 2)

        old_summary, covered_until = self._get_summary_row(user_id, session_id)
        # 窗口内还没进过摘要的轮次 (首次为整个窗口; 后续只压新增轮次, 避免重复摘要)
        uncovered = [
            r for r in rounds
            if int(r.get("round_id", 0)) > covered_until
        ]

        if not uncovered:
            # 之前 MySQL 已写好摘要但裁剪没成功: 这里只补裁剪
            self.redis.ltrim(key, -keep, -1)
            if self.ttl_days > 0:
                self.redis.expire(key, self.ttl_days * 86400)
            return True

        # 1. 拼摘要 prompt 并调用 LLM
        history_text = "\n".join(
            f"Q: {r['question']}\nA: {r['answer']}" for r in uncovered
        )
        prompt = self.summary_prompt.format(
            old_summary=old_summary or "（无）",
            history=history_text,
        )
        new_summary = (self.llm(prompt) if self.llm is not None else self._default_call_llm(prompt)).strip()
        if not new_summary:
            logger.warning("长期摘要结果为空, 保留 Redis 原始历史不裁剪")
            return False

        # 2. 先成功写 MySQL, 再裁剪 Redis (失败时不丢旧对话)
        new_covered_until = max(
            covered_until,
            max(int(r.get("round_id", 0)) for r in uncovered),
        )
        self._upsert_summary(user_id, session_id, new_summary, new_covered_until)

        # 3. LTRIM 只保留最近 keep 轮, 刷新 TTL
        self.redis.ltrim(key, -keep, -1)
        if self.ttl_days > 0:
            self.redis.expire(key, self.ttl_days * 86400)

        logger.info(
            f"对话记忆压缩完成: user_id={user_id}, session_id={session_id}, "
            f"窗口={n}轮, 本次摘要={len(uncovered)}轮, Redis保留最近{keep}轮"
        )
        return True

    def clear(self, user_id: str, session_id: str):
        """清空某个会话的短期历史与长期摘要."""
        self.redis.delete(self.history_key(user_id, session_id))
        cur = self.conn.cursor()
        try:
            cur.execute(
                "DELETE FROM chat_summary WHERE user_id = %s AND session_id = %s",
                (user_id, session_id),
            )
            self.conn.commit()
        finally:
            cur.close()

    def close(self):
        """关闭 MySQL 连接."""
        try:
            self.conn.close()
        except pymysql.MySQLError as e:
            logger.error(f"关闭 Memory MySQL 连接失败: {e}")


if __name__ == "__main__":
    # 简单测试: 需要本机 Redis / MySQL 已启动; 走真实 DeepSeek 摘要
    memory = ConversationMemory()
    test_user = "memory_demo_user"
    test_session = f"demo_{int(time.time())}"
    try:
        memory.clear(test_user, test_session)
        print("第 1 轮后:", memory.get_context(test_user, test_session))
        memory.add_round(test_user, test_session, "AI学科的学费是多少？", "请咨询招生老师。")
        print("写入 1 轮后:", memory.get_context(test_user, test_session))
    finally:
        memory.clear(test_user, test_session)
        memory.close()
