# 该脚本用于: 向量存储和检索.
# 核心流程: 文档向量生成(bge-m3) -> 向量入库(Milvus) -> 混合检索(稠密 + 稀疏向量) -> 结果去重 -> 重排序 -> 返回精准文档.
#
# 说明: 本机适配版与 EduRAG 环境共用:
#   - Embedding: HTTP 调用本机 embedding 服务 (config.ini [embedding], 默认 http://127.0.0.1:8003/embed)
#   - 向量库: Milvus 127.0.0.1:19530, database=default, collection=edurag_docs
#   - Rerank: HTTP 调用本机 rerank 服务 (config.ini [rerank], 默认 http://127.0.0.1:8004/rerank)
#   - 父块全文: 从 MySQL doc_parents 表按 parent_id 回表查询

import hashlib
import os
import sys

import pymysql
import requests
from langchain_core.documents import Document
from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker

# 路径配置: 将项目根目录加入系统路径, 确保可导入 base 包
local_path = os.path.abspath(os.path.dirname(__file__))
rag_qa_path = os.path.abspath(os.path.dirname(local_path))
project_root = os.path.dirname(rag_qa_path)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from base.config import Config
from base.logger import logger

# 全局配置实例
conf = Config()


class VectorStore:
    """封装向量库的核心操作: 集合管理, 文档入库, 混合检索, 结果处理."""

    def __init__(
        self,
        collection_name=conf.MILVUS_COLLECTION_NAME,
        host=conf.MILVUS_HOST,
        port=conf.MILVUS_PORT,
        database=conf.MILVUS_DATABASE_NAME,
    ):
        # 1. 存储 Milvus 的核心设置
        self.collection_name = collection_name
        self.host = host
        self.port = port
        self.database = database
        self.logger = logger

        # 2. 向量化/重排服务地址 (HTTP API)
        self.embed_url = conf.EMBEDDING_BASE_URL.rstrip("/") + conf.EMBEDDING_ENDPOINT
        self.rerank_url = conf.RERANK_BASE_URL.rstrip("/") + conf.RERANK_ENDPOINT

        # 3. bge-m3 稠密向量维度 (默认 1024)
        self.dense_dim = conf.EMBEDDING_DENSE_DIM

        # 4. 初始化 Milvus 客户端, 建立连接
        self.client = MilvusClient(uri=f"http://{self.host}:{self.port}", db_name=self.database)

        # 5. 创建新集合(若不存在) 或 加载已有集合(若存在)
        self._create_or_load_collection()

    # ---------- 集合管理 ----------
    def _create_or_load_collection(self):
        """创建新集合(若不存在) 或 加载已有集合(若存在)."""
        if not self.client.has_collection(self.collection_name):
            # 集合不存在: 创建 Schema (与 EduRAG 的 edurag_docs 集合保持一致)
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field(field_name="article_id", datatype=DataType.INT64)
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=64)
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=1024)
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)

            index_params = self.client.prepare_index_params()
            # 稠密向量: HNSW 索引, 内积 (IP)
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="HNSW",
                metric_type="IP",
                params={"M": 16, "efConstruction": 200},
            )
            # 稀疏向量: 倒排索引, 内积 (IP)
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2},
            )
            self.client.create_collection(
                collection_name=self.collection_name, schema=schema, index_params=index_params
            )
            logger.info(f"已创建集合 {self.collection_name}")
        else:
            logger.info(f"已加载集合 {self.collection_name}")

        # 将集合加载到内存, 确保可立即查询
        self.client.load_collection(self.collection_name)

    # ---------- Embedding 服务调用 ----------
    def _embed_texts(self, texts):
        """调用本机 embedding 服务, 返回 (dense 向量列表, sparse 稀疏向量字典列表)."""
        try:
            resp = requests.post(self.embed_url, json={"texts": texts}, timeout=60)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.error(f"调用 embedding 服务失败 ({self.embed_url}): {e}")
            raise
        dense = [[float(x) for x in row] for row in data["dense"]]
        # JSON 里的 key 是字符串, 转回 int 作为 Milvus SPARSE_FLOAT_VECTOR 的索引
        sparse = [{int(k): float(v) for k, v in item.items()} for item in data["sparse"]]
        return dense, sparse

    # ---------- 文档入库 ----------
    def add_documents(self, documents):
        """将文档(子块)向量化并插入 Milvus (upsert)."""
        if not documents:
            return
        texts = [doc.page_content for doc in documents]
        dense_list, sparse_list = self._embed_texts(texts)

        data = []
        for i, doc in enumerate(documents):
            text_hash = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
            metadata = doc.metadata or {}
            data.append(
                {
                    "id": text_hash,
                    "article_id": int(metadata.get("article_id", 0) or 0),
                    "parent_id": str(metadata.get("parent_id", "unknown")),
                    "text": doc.page_content,
                    "dense_vector": dense_list[i],
                    "sparse_vector": sparse_list[i],
                    "source": str(metadata.get("source", "unknown")),
                }
            )

        self.client.upsert(collection_name=self.collection_name, data=data)
        logger.info(f"已插入/更新 {len(data)} 条数据到集合 {self.collection_name}")

    # ---------- 混合检索 + 重排序 ----------
    def hybrid_search_with_rerank(self, query, k=conf.RETRIEVAL_K, source_filter=None):
        """
        混合检索(稠密 + 稀疏向量) + 结果重排序, 返回精准父文档.
        :param query: 用户查询文本
        :param k: 混合检索返回的 TopK 子块数量
        :param source_filter: 学科过滤条件, 例如 'ai', 默认 None 不过滤
        :return: 重排序后的 Top-M 个父文档列表
        """
        # 1. 调用 embedding 服务, 获取查询的稠密向量和稀疏向量
        dense_list, sparse_list = self._embed_texts([query])
        dense_query_vector = dense_list[0]
        sparse_query_vector = sparse_list[0]

        # 2. 构建过滤表达式: 按学科过滤
        filter_expr = f"source == '{source_filter}'" if source_filter else ""

        # 3. 稠密向量检索请求 (HNSW 索引, ef 控制检索精度)
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=k,
            expr=filter_expr,
        )
        # 4. 稀疏向量检索请求 (关键词/词权重匹配)
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=filter_expr,
        )

        # 5. 加权排序器: 权重来自 config.ini [retrieval] dense_weight / sparse_weight
        ranker = WeightedRanker(conf.DENSE_WEIGHT, conf.SPARSE_WEIGHT)

        # 6. 执行混合检索, 返回 Top-K 子块
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=ranker,
            limit=k,
            output_fields=["text", "parent_id", "article_id", "source"],
        )[0]

        # 7. 将检索结果转换为 LangChain Document 对象
        sub_chunks = [self._doc_from_hit(hit) for hit in results]

        # 8. 从子块中提取去重的父文档 (父块全文从 MySQL doc_parents 回表查询)
        parent_docs = self._get_unique_parent_docs(sub_chunks)

        # 9. 父文档数量 < 2 时跳过重排序
        if len(parent_docs) < 2:
            return parent_docs[: conf.CANDIDATE_M]

        # 10. 调用 rerank 服务重排序
        ranked_parent_docs = self._rerank_docs(query, parent_docs)
        return ranked_parent_docs[: conf.CANDIDATE_M]

    # ---------- 结果处理 ----------
    def _rerank_docs(self, query, docs):
        """调用本机 rerank 服务对候选父文档重排序, 失败时退回原顺序."""
        texts = [doc.page_content for doc in docs]
        try:
            resp = requests.post(
                self.rerank_url,
                json={"query": query, "documents": texts, "top_n": conf.CANDIDATE_M},
                timeout=60,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            return [docs[int(item["index"])] for item in results]
        except Exception as e:
            logger.error(f"调用 rerank 服务失败 ({self.rerank_url}): {e}")
            return docs[: conf.CANDIDATE_M]

    def _fetch_parent_texts(self, parent_ids):
        """按 parent_id 列表从 MySQL doc_parents 表查询父块全文."""
        if not parent_ids:
            return {}
        conn = None
        try:
            conn = pymysql.connect(
                host=conf.MYSQL_HOST,
                port=conf.MYSQL_PORT,
                user=conf.MYSQL_USER,
                password=conf.MYSQL_PASSWORD,
                database=conf.MYSQL_DATABASE,
                charset="utf8mb4",
                cursorclass=pymysql.cursors.DictCursor,
            )
            with conn.cursor() as cur:
                placeholders = ",".join(["%s"] * len(parent_ids))
                cur.execute(
                    f"SELECT parent_id, text FROM doc_parents WHERE parent_id IN ({placeholders})",
                    parent_ids,
                )
                return {row["parent_id"]: row["text"] for row in cur.fetchall()}
        except Exception as e:
            logger.error(f"查询父块(doc_parents)失败: {e}")
            return {}
        finally:
            if conn is not None:
                conn.close()

    def _get_unique_parent_docs(self, sub_chunks):
        """从子块列表中提取去重的父文档 (优先使用 MySQL 中的父块全文)."""
        parent_ids = []
        for chunk in sub_chunks:
            pid = chunk.metadata.get("parent_id")
            if pid and pid not in parent_ids:
                parent_ids.append(pid)
        parent_texts = self._fetch_parent_texts(parent_ids)

        parent_contents = set()
        unique_docs = []
        for chunk in sub_chunks:
            pid = chunk.metadata.get("parent_id")
            parent_content = parent_texts.get(pid) or chunk.page_content
            if parent_content and parent_content not in parent_contents:
                metadata = dict(chunk.metadata)
                metadata["parent_content"] = parent_content
                unique_docs.append(Document(page_content=parent_content, metadata=metadata))
                parent_contents.add(parent_content)
        return unique_docs

    def _doc_from_hit(self, hit):
        """将 Milvus 检索结果 hit 转换为 LangChain Document 对象."""
        entity = hit.get("entity", hit) if isinstance(hit, dict) else hit
        return Document(
            page_content=entity.get("text", ""),
            metadata={
                "parent_id": entity.get("parent_id"),
                "article_id": entity.get("article_id"),
                "source": entity.get("source"),
            },
        )


# 测试代码.
if __name__ == '__main__':
    vector_store = VectorStore()
    query = 'AI学科的课程内容是什么'
    results = vector_store.hybrid_search_with_rerank(query, source_filter='ai')
    print(f'results数量: {len(results)}')
    for i, doc in enumerate(results, 1):
        print(f'--- 结果{i} (source={doc.metadata.get("source")}, parent_id={doc.metadata.get("parent_id")}) ---')
        print(doc.page_content[:200])
