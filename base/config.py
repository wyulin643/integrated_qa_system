"""配置管理：读取项目根目录 config.ini，并结合环境变量（如 DeepSeek API Key）。"""

from __future__ import annotations

import configparser
import json
import os
from pathlib import Path

# 项目根目录: .../integrated_qa_system
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.ini"

# 如果环境变量里没有 DEEPSEEK_API_KEY，尝试从同级 EduRAG 项目的 .env 读取
_EDURAG_ENV = PROJECT_ROOT.parent / "EduRAG" / ".env"


def _load_env_file(env_path: Path) -> None:
    """把 .env 文件中的变量加载到 os.environ（不覆盖已有环境变量）。"""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    # 没有 python-dotenv 时手动解析
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_env_file(_EDURAG_ENV)


class Config:
    """集中管理 config.ini 中的配置项，提供属性访问。"""

    def __init__(self, config_file: str | None = None):
        self.PROJECT_ROOT = str(PROJECT_ROOT)
        self.config_file = str(config_file or CONFIG_FILE)
        self.config = configparser.ConfigParser()
        self.config.read(self.config_file, encoding="utf-8")

        # ---------- 路径 ----------
        self.LOG_DIR = self._get("paths", "log_dir", str(PROJECT_ROOT / "logs"))
        self.DATA_DIR = self._get("paths", "data_dir", "/home/user9763/IT/EduData")
        self.EDU_DATA_DIR = self.DATA_DIR
        self.RAG_DATA_DIR = os.path.join(self.DATA_DIR, "rag_qa", "data")

        # ---------- MySQL ----------
        self.MYSQL_HOST = os.getenv("MYSQL_HOST") or self._get("mysql", "host", "127.0.0.1")
        self.MYSQL_PORT = int(os.getenv("MYSQL_PORT") or self._get("mysql", "port", "3306"))
        self.MYSQL_USER = os.getenv("MYSQL_USER") or self._get("mysql", "user", "root")
        self.MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD") or self._get("mysql", "password", "123456")
        self.MYSQL_DATABASE = os.getenv("MYSQL_DATABASE") or self._get("mysql", "database", "subjects_kg")

        # ---------- Redis ----------
        self.REDIS_HOST = os.getenv("REDIS_HOST") or self._get("redis", "host", "127.0.0.1")
        self.REDIS_PORT = int(os.getenv("REDIS_PORT") or self._get("redis", "port", "6379"))
        redis_password = os.getenv("REDIS_PASSWORD", self._get("redis", "password", ""))
        self.REDIS_PASSWORD = redis_password or None  # 空字符串表示无密码
        self.REDIS_DB = int(os.getenv("REDIS_DB") or self._get("redis", "db", "0"))

        # ---------- Milvus ----------
        self.MILVUS_HOST = os.getenv("MILVUS_HOST") or self._get("milvus", "host", "127.0.0.1")
        self.MILVUS_PORT = int(os.getenv("MILVUS_PORT") or self._get("milvus", "port", "19530"))
        self.MILVUS_DATABASE_NAME = os.getenv("MILVUS_DATABASE_NAME") or self._get(
            "milvus", "database_name", "default"
        )
        self.MILVUS_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME") or self._get(
            "milvus", "collection_name", "edurag_docs"
        )
        self.MILVUS_FAQ_COLLECTION = self._get("milvus", "faq_collection", "faq_questions")

        # ---------- LLM（DeepSeek，OpenAI 兼容接口） ----------
        self.LLM_MODEL = os.getenv("DEEPSEEK_MODEL") or self._get("llm", "model", "deepseek-flash")
        self.LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY") or self._get("llm", "api_key", "")
        self.LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL") or self._get(
            "llm", "base_url", "https://api.deepseek.com"
        )
        self.LLM_TEMPERATURE = self.config.getfloat("llm", "temperature", fallback=0.0)
        self.LLM_MAX_TOKENS = self.config.getint("llm", "max_tokens", fallback=1000)
        # 思维链开关: disabled / enabled / 空(不传该参数)
        self.LLM_THINKING = self._get("llm", "thinking", "disabled")

        # ---------- Embedding 服务（bge-m3，dense + sparse） ----------
        self.EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL") or self._get(
            "embedding", "base_url", "http://127.0.0.1:8003"
        )
        self.EMBEDDING_ENDPOINT = self._get("embedding", "endpoint", "/embed")
        self.EMBEDDING_MODEL = self._get("embedding", "model", "BAAI/bge-m3")
        self.EMBEDDING_MODEL_PATH = os.getenv("BGE_M3_MODEL_PATH") or self._get(
            "embedding", "model_path", "/home/user9763/models/bge-m3"
        )
        self.EMBEDDING_DENSE_DIM = self.config.getint("embedding", "dense_dim", fallback=1024)

        # ---------- Rerank 服务（bge-reranker-large） ----------
        self.RERANK_BASE_URL = os.getenv("RERANK_BASE_URL") or self._get(
            "rerank", "base_url", "http://127.0.0.1:8004"
        )
        self.RERANK_ENDPOINT = self._get("rerank", "endpoint", "/rerank")
        self.RERANK_MODEL_PATH = os.getenv("BGE_RERANKER_MODEL_PATH") or self._get(
            "rerank", "model_path", "/home/user9763/models/bge-reranker-large"
        )
        self.RERANK_TOP_N = self.config.getint("rerank", "top_n", fallback=2)

        # ---------- Classifier 服务（BERT 查询分类） ----------
        self.CLASSIFIER_BASE_URL = os.getenv("CLASSIFIER_BASE_URL") or self._get(
            "classifier", "base_url", "http://127.0.0.1:8005"
        )
        self.CLASSIFIER_ENDPOINT = self._get("classifier", "endpoint", "/classify")
        self.CLASSIFIER_PORT = self.config.getint("classifier", "port", fallback=8005)

        # ---------- 检索参数 ----------
        self.RETRIEVAL_K = self.config.getint("retrieval", "top_k", fallback=5)
        self.CANDIDATE_M = self.config.getint("retrieval", "candidate_m", fallback=self.RERANK_TOP_N)
        self.DENSE_WEIGHT = self.config.getfloat("retrieval", "dense_weight", fallback=0.6)
        self.SPARSE_WEIGHT = self.config.getfloat("retrieval", "sparse_weight", fallback=0.4)
        self.FAQ_SIMILARITY_THRESHOLD = self.config.getfloat(
            "retrieval", "faq_similarity_threshold", fallback=0.85
        )
        self.FAQ_MIN_TOKEN_COVERAGE = self.config.getfloat(
            "retrieval", "faq_min_token_coverage", fallback=0.8
        )
        self.PARENT_CHUNK_SIZE = self.config.getint("retrieval", "parent_chunk_size", fallback=1200)
        self.CHILD_CHUNK_SIZE = self.config.getint("retrieval", "child_chunk_size", fallback=300)
        self.CHUNK_OVERLAP = self.config.getint("retrieval", "chunk_overlap", fallback=50)

        # ---------- 对话记忆 (Redis 短期 + MySQL 长期摘要) ----------
        self.MEMORY_MAX_ROUNDS = self.config.getint("memory", "max_rounds", fallback=50)
        self.MEMORY_TOKEN_LIMIT = self.config.getint("memory", "token_limit", fallback=4000)
        self.MEMORY_PROMPT_ROUNDS = self.config.getint("memory", "prompt_rounds", fallback=5)
        self.MEMORY_PROMPT_TOKEN_LIMIT = self.config.getint("memory", "prompt_token_limit", fallback=1500)
        self.MEMORY_TTL_DAYS = self.config.getint("memory", "ttl_days", fallback=7)

        # ---------- 模型根目录（本地模型统一放在 /home/user9763/models） ----------
        self.MODELS_DIR = os.path.dirname(self.EMBEDDING_MODEL_PATH)
        # 本地分类器回退路径: 优先环境变量, 其次 config.ini, 默认 v4 模型 (与 8005 服务一致)
        self.CLASSIFIER_MODEL_PATH = os.getenv("CLASSIFIER_MODEL_PATH") or self._get(
            "classifier",
            "model_path",
            os.path.join(self.MODELS_DIR, "bert_query_classifier_trainer_v4"),
        )
        self.BERT_BASE_PATH = os.path.join(self.MODELS_DIR, "bert-base-chinese")

        # ---------- 应用配置 ----------
        raw_sources = self._get("app", "valid_sources", '["ai"]')
        try:
            self.VALID_SOURCES = json.loads(raw_sources)
        except json.JSONDecodeError:
            self.VALID_SOURCES = ["ai"]
        self.CUSTOMER_SERVICE_PHONE = self._get("app", "customer_service_phone", "13112345678")

        # ---------- 日志 ----------
        log_file = self._get("logger", "log_file", os.path.join(self.LOG_DIR, "app.log"))
        if not os.path.isabs(log_file):
            log_file = os.path.join(self.PROJECT_ROOT, log_file)
        self.LOG_FILE = log_file

    def _get(self, section: str, option: str, fallback: str = "") -> str:
        return self.config.get(section, option, fallback=fallback).strip()


# 全局配置实例：其它模块可直接 from base.config import config
config = Config()


if __name__ == "__main__":
    print("mysql:", config.MYSQL_HOST, config.MYSQL_PORT, config.MYSQL_DATABASE)
    print("redis:", config.REDIS_HOST, config.REDIS_PORT, "password=", config.REDIS_PASSWORD)
    print(
        "milvus:",
        config.MILVUS_HOST,
        config.MILVUS_PORT,
        config.MILVUS_DATABASE_NAME,
        config.MILVUS_COLLECTION_NAME,
    )
    print("llm:", config.LLM_MODEL, config.LLM_BASE_URL, "api_key set:", bool(config.LLM_API_KEY))
    print("embedding:", config.EMBEDDING_BASE_URL, config.EMBEDDING_ENDPOINT)
    print("rerank:", config.RERANK_BASE_URL, config.RERANK_ENDPOINT, config.RERANK_TOP_N)
    print("models_dir:", config.MODELS_DIR)
    print("log_file:", config.LOG_FILE)
