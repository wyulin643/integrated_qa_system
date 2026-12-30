# 该脚本用于: MySQL FAQ 表的基础操作 (读取启用的问题、按问题查答案).
# 本机库: subjects_kg.faq (463 条; 字段: subject_name, question, answer, is_enabled 等).
# 对应原项目的 jpkb 表, 这里适配为当前真实表名 faq.

import pymysql

from base.config import config as conf
from base.logger import logger


class MySQLClient:
    """封装 faq 表的只读查询: 取全部问题给 BM25 建索引, 按问题取答案."""

    def __init__(self):
        try:
            # 1. 建立 MySQL 连接 (连接参数来自 config.ini / 环境变量)
            self.connection = pymysql.connect(
                host=conf.MYSQL_HOST,
                port=conf.MYSQL_PORT,
                user=conf.MYSQL_USER,
                password=conf.MYSQL_PASSWORD,
                database=conf.MYSQL_DATABASE,
                charset="utf8mb4",
            )
            # 2. 创建游标, 用于执行 SQL
            self.cursor = self.connection.cursor()
            logger.info("MySQL 连接成功")
        except pymysql.MySQLError as e:
            logger.error(f"MySQL 连接失败: {e}")
            raise

    def fetch_questions(self) -> list[tuple]:
        """
        查询所有启用状态(enabled=1)的 FAQ 问题.
        :return: [(question,), ...] 格式, 与 pymysql fetchall 默认返回保持一致
        """
        try:
            self.cursor.execute(
                "SELECT question FROM faq WHERE is_enabled = 1 ORDER BY id"
            )
            results = self.cursor.fetchall()
            logger.info(f"从 faq 表查询到 {len(results)} 条启用问题")
            return results
        except pymysql.MySQLError as e:
            logger.error(f"查询 faq 问题失败: {e}")
            return []

    def fetch_answer(self, question: str) -> str | None:
        """
        根据命中的原始问题, 从 faq 表取对应答案.
        :param question: FAQ 表中的原始问题文本
        :return: 答案文本; 未找到返回 None
        """
        try:
            # 使用 %s 占位符传参, 避免 SQL 注入
            self.cursor.execute(
                "SELECT answer FROM faq WHERE question = %s AND is_enabled = 1 LIMIT 1",
                (question,),
            )
            result = self.cursor.fetchone()
            return result[0] if result else None
        except pymysql.MySQLError as e:
            logger.error(f"查询 faq 答案失败: {e}")
            return None

    def close(self):
        """关闭数据库连接, 释放资源."""
        try:
            self.connection.close()
            logger.info("MySQL 连接已关闭")
        except pymysql.MySQLError as e:
            logger.error(f"关闭 MySQL 连接失败: {e}")


if __name__ == "__main__":
    client = MySQLClient()
    try:
        questions = client.fetch_questions()
        print("问题数量:", len(questions))
        if questions:
            first_q = questions[0][0]
            print("第一条问题:", first_q)
            print("对应答案前 80 字:", (client.fetch_answer(first_q) or "")[:80])
    finally:
        client.close()
