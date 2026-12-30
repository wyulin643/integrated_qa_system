"""查询分类器服务 (BERT 二分类: 通用知识 / 专业咨询), FastAPI, 默认端口 8005.

- 启动时加载 /home/user9763/models/bert_query_classifier 到 GPU(不可用则 CPU)
- 启动时先用一句「预热」文本空跑一次前向, 把 CUDA 预热掉, 之后请求都是毫秒级
- 接口:
  - GET  /health   健康检查
  - POST /classify 入参 {"query": "..."} -> {"query", "category", "label", "score"}
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import BertForSequenceClassification, BertTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("classifier_service")

MODEL_PATH = os.getenv("CLASSIFIER_MODEL_PATH", "/home/user9763/models/bert_query_classifier_trainer_v4")

_state: dict = {"model": None, "tokenizer": None, "device": None, "warmed_up": False}
_infer_lock = threading.Lock()  # 串行化 GPU 推理, 避免并发前向冲突
LABEL_MAP = {0: "通用知识", 1: "专业咨询"}


def _load_model() -> None:
    if _state["model"] is not None:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    _state.update({"model": model, "tokenizer": tokenizer, "device": device})
    logger.info("模型加载完成: %s (device=%s, %.2fs)", MODEL_PATH, device, time.perf_counter() - t0)


def _predict(query: str) -> dict:
    model = _state["model"]
    tokenizer = _state["tokenizer"]
    device = _state["device"]
    encoding = tokenizer(query, truncation=True, padding=True, max_length=128, return_tensors="pt")
    encoding = {k: v.to(device) for k, v in encoding.items()}
    with _infer_lock:
        with torch.no_grad():
            logits = model(**encoding).logits
            probs = torch.softmax(logits, dim=1)[0]
            label = int(torch.argmax(probs).item())
            score = float(probs[label].item())
    return {"query": query, "category": LABEL_MAP.get(label, "通用知识"), "label": label, "score": round(score, 4)}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_model()
    # 预热: 空跑一次前向, 消除首次请求的 CUDA 初始化开销
    t0 = time.perf_counter()
    _predict("预热")
    _state["warmed_up"] = True
    logger.info("模型预热完成 (%.2fs), 服务启动", time.perf_counter() - t0)
    yield
    logger.info("分类器服务停止")


app = FastAPI(title="Integrated QA Classifier Service", version="0.1.0", lifespan=lifespan)


class ClassifyRequest(BaseModel):
    query: str = Field(..., min_length=1)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "classifier",
        "model_path": MODEL_PATH,
        "device": str(_state["device"]),
        "loaded": _state["model"] is not None,
        "warmed_up": _state["warmed_up"],
    }


@app.post("/classify")
def classify(req: ClassifyRequest) -> dict:
    try:
        return _predict(req.query)
    except Exception as e:  # noqa: BLE001
        logger.exception("分类失败: %s", e)
        raise HTTPException(status_code=500, detail=f"classify failed: {e}") from e
