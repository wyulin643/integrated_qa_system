# 该脚本用于: 基于 FastAPI 的问答系统 HTTP 接口.
# 启动方式:
#   python app.py
#   或 uvicorn app:app --host 0.0.0.0 --port 8006 --reload
# 启动后访问 http://127.0.0.1:8006/docs 查看 Swagger 接口文档.
#
# 分层说明:
#   - 本文件(app.py): 只负责 HTTP 路由、请求参数校验、异常转换;
#   - rag_qa/service.py: 负责真正的问答业务(FAQ -> RAG -> 记忆), 方便命令行和 Web 共用.

from __future__ import annotations

import os
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Literal, Optional

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from base.config import config as conf
from base.logger import logger
from rag_qa.service import IntegratedQAService


# ---------- Pydantic 模型: 定义请求体和响应体的字段与校验 ----------
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户问题")
    source_filter: Optional[str] = Field(default=None, description="学科过滤, 例如 ai; 不传则不过滤")
    user_id: str = Field(default="local_user", description="用户 ID, 用于隔离记忆")
    session_id: Optional[str] = Field(default=None, description="会话 ID; 不传则自动生成")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="最终回答")
    route: Literal["faq", "generic", "rag"] = Field(..., description="命中路径")
    category: Optional[str] = Field(default=None, description="BERT 分类结果")
    strategy: Optional[str] = Field(default=None, description="检索策略(仅专业咨询)")
    rewritten_query: Optional[str] = Field(default=None, description="query 改写后的问题")
    session_id: str = Field(..., description="本次会话 ID")
    processing_time: float = Field(..., description="处理耗时(秒)")


# ---------- 服务生命周期: 启动时初始化, 关闭时释放资源 ----------
service: Optional[IntegratedQAService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    logger.info("正在初始化 IntegratedQAService ...")
    service = IntegratedQAService()
    logger.info("IntegratedQAService 初始化完成")
    try:
        yield
    finally:
        if service is not None:
            service.close()
        logger.info("IntegratedQAService 已关闭")


# ---------- FastAPI 应用与中间件 ----------
app = FastAPI(
    title="Integrated QA System API",
    description="EduRAG 综合问答系统接口：BM25 FAQ + BERT 分类 + RAG + 对话记忆",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_service() -> IntegratedQAService:
    """获取已初始化的业务服务; 未初始化时返回 503."""
    if service is None:
        raise HTTPException(status_code=503, detail="问答服务尚未初始化完成")
    return service


# ---------- 路由 ----------
@app.get("/", summary="根路径")
def root():
    return {
        "name": "Integrated QA System API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", summary="健康检查")
def health():
    return {"status": "healthy"}


@app.get("/api/sources", summary="获取支持的学科列表")
def get_sources():
    return {"sources": conf.VALID_SOURCES}


@app.post("/api/create_session", summary="创建会话 ID")
def create_session():
    return {"session_id": str(uuid.uuid4())}


@app.post("/api/query", response_model=QueryResponse, summary="完整问答接口")
def query(request: QueryRequest):
    """
    完整问答流程:
    BM25 FAQ 命中直接返回; 未命中进入 RAG(query 改写 -> 分类 -> 检索 -> 生成), 并读写对话记忆.
    """
    qa_service = get_service()
    session_id = request.session_id or str(uuid.uuid4())
    try:
        result = qa_service.query(
            query=request.query,
            source_filter=request.source_filter,
            user_id=request.user_id,
            session_id=session_id,
        )
        return QueryResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"API /api/query 处理失败: {e}")
        raise HTTPException(status_code=500, detail=f"问答处理失败: {e}")


@app.get("/api/history/{session_id}", summary="获取会话记忆")
def get_history(
    session_id: str,
    user_id: str = Query(default="local_user", description="用户 ID"),
):
    qa_service = get_service()
    try:
        history = qa_service.get_history(user_id=user_id, session_id=session_id)
        return {"user_id": user_id, "session_id": session_id, **history}
    except Exception as e:
        logger.error(f"API 获取会话历史失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取历史失败: {e}")


@app.delete("/api/history/{session_id}", summary="清空会话记忆")
def clear_history(
    session_id: str,
    user_id: str = Query(default="local_user", description="用户 ID"),
):
    qa_service = get_service()
    try:
        qa_service.clear_history(user_id=user_id, session_id=session_id)
        return {"status": "success", "message": "会话记忆已清除", "session_id": session_id}
    except Exception as e:
        logger.error(f"API 清空会话历史失败: {e}")
        raise HTTPException(status_code=500, detail=f"清空历史失败: {e}")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8006"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
