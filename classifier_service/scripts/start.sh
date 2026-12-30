#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVICE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="$(cd "$SERVICE_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/home/user9763/miniconda3/envs/EduRAG/bin/python}"
HOST="${CLASSIFIER_HOST:-0.0.0.0}"
PORT="${CLASSIFIER_PORT:-8005}"
# 默认使用 v4 模型（方案 A: 专业咨询=课程咨询, 通用知识=概念/原理/代码/常识）
export CLASSIFIER_MODEL_PATH="${CLASSIFIER_MODEL_PATH:-/home/user9763/models/bert_query_classifier_trainer_v4}"
LOG_DIR="$PROJECT_DIR/logs"
LOG_FILE="$LOG_DIR/classifier.log"
PID_FILE="$LOG_DIR/classifier.pid"

mkdir -p "$LOG_DIR"

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[classifier] 已在运行 (PID $(cat "$PID_FILE"))"
  exit 0
fi

cd "$SERVICE_DIR"
nohup "$PYTHON_BIN" -m uvicorn app.main:app --host "$HOST" --port "$PORT" >> "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "[classifier] 启动中 ... 日志: $LOG_FILE"

for _ in $(seq 1 120); do
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "[classifier] 服务就绪 (http://127.0.0.1:$PORT)"
    exit 0
  fi
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "[classifier] 进程已退出，最近日志:" >&2
    tail -n 20 "$LOG_FILE" >&2 2>/dev/null || true
    exit 1
  fi
  sleep 0.5
done

echo "[classifier] 等待就绪超时（60s），请查看 $LOG_FILE" >&2
exit 1
