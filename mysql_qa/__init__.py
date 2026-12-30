# 该文件用于: 把 mysql_qa 下的组件统一导出, 方便其它模块直接 from mysql_qa import ...

import os
import sys

# 把项目根目录加入模块搜索路径, 保证可导入 base 包
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.retrieval.bm25_search import BM25Search

__all__ = ["MySQLClient", "RedisClient", "BM25Search"]
