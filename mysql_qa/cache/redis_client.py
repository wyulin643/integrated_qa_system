# 该脚本用于: Redis 缓存.
# 缓存两类数据:
#   1. FAQ 原始问题 / 分词后问题 -> 避免每次启动 BM25 都重新读 MySQL + 分词
#   2. query -> answer           -> 同一个问题命中后直接走缓存

import json

import redis

from base.config import config as conf
from base.logger import logger


class RedisClient:
    """封装 Redis 连接与 JSON 序列化读写."""

    def __init__(self):
        try:
            self.client = redis.StrictRedis(
                host=conf.REDIS_HOST,
                port=conf.REDIS_PORT,
                password=conf.REDIS_PASSWORD,  # 本机 Redis 无密码, config 中为空 -> None
                db=conf.REDIS_DB,
                decode_responses=True,         # 返回 str, 不用手动 decode bytes
            )
            # 主动 ping 一次, 连接有问题时尽早暴露
            self.client.ping()
            logger.info("Redis 连接成功")
        except redis.RedisError as e:
            logger.error(f"Redis 连接失败: {e}")
            raise

    def set_data(self, key: str, value):
        """把 Python 对象序列化为 JSON 字符串存入 Redis."""
        try:
            self.client.set(key, json.dumps(value, ensure_ascii=False))
            logger.info(f"Redis 存储数据成功: {key}")
        except redis.RedisError as e:
            logger.error(f"Redis 存储数据失败: {e}")

    def get_data(self, key: str):
        """读取 Redis 并反序列化 JSON; key 不存在返回 None."""
        try:
            data = self.client.get(key)
            return json.loads(data) if data else None
        except (redis.RedisError, json.JSONDecodeError) as e:
            logger.error(f"Redis 获取数据失败: {e}")
            return None

    def get_answer(self, query: str) -> str | None:
        """按 query 取缓存的 FAQ 答案, key 格式: answer:{query}."""
        answer = self.get_data(f"answer:{query}")
        if answer:
            logger.info(f"从 Redis 命中 FAQ 答案缓存: {query}")
            return answer
        return None

    def set_answer(self, query: str, answer: str):
        """缓存 query -> answer; 用 set_data 保证写入是 JSON 格式, 和 get_answer 的读取一致."""
        self.set_data(f"answer:{query}", answer)


if __name__ == "__main__":
    redis_client = RedisClient()
    redis_client.set_data("demo:key", {"hello": "世界"})
    print(redis_client.get_data("demo:key"))
