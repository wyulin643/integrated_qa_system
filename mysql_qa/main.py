# 该脚本用于: MySQL FAQ 问答系统的交互入口 (BM25 搜索 -> 命中返回答案, 未命中提示走 RAG).
# 运行方式: 在项目根目录执行 python -m mysql_qa.main
# 注意: 这里只是 FAQ 搜索模块的独立入口, 尚未接入 rag_qa/main.py 的完整 RAG 流程.

import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.logger import logger
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.retrieval.bm25_search import BM25Search


class MySQLQASystem:
    """整合 MySQL + Redis + BM25 的 FAQ 问答系统."""

    def __init__(self):
        self.mysql_client = MySQLClient()
        self.redis_client = RedisClient()
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)

    def query(self, query: str) -> str:
        """查询 FAQ; 命中返回答案, 未命中返回提示文本."""
        start_time = time.time()
        logger.info(f"处理查询: {query}")
        answer, need_rag = self.bm25_search.search(query)
        if answer:
            logger.info(f"MySQL FAQ 命中答案, 查询: {query}")
        else:
            logger.info("FAQ 未命中, 需要调用 RAG 系统")
            answer = "FAQ 未命中, 需要调用 RAG 系统"
        logger.info(f"查询处理耗时: {time.time() - start_time:.3f}秒")
        return answer

    def close(self):
        self.mysql_client.close()


def main():
    qa_system = MySQLQASystem()
    try:
        print("\n欢迎使用 MySQL FAQ 问答系统:")
        print("输入查询进行回答, 输入 exit 退出!!!")
        while True:
            query = input("\n请输入查询: ").strip()
            if query.lower() == "exit":
                logger.info("退出 MySQL FAQ 系统")
                print("再见!!!")
                break
            print(f"答案: {qa_system.query(query)}")
    except Exception as e:
        logger.error(f"系统错误: {e}")
    finally:
        qa_system.close()


if __name__ == "__main__":
    main()
