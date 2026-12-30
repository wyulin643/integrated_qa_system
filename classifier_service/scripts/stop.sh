#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVICE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="$(cd "$SERVICE_DIR/.." && pwd)"
PID_FILE="$PROJECT_DIR/logs/classifier.pid"

if [ -f "$PID_FILE" ]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    for _ in $(seq 1 20); do
      kill -0 "$PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -0 "$PID" 2>/dev/null && kill -9 "$PID" || true
    echo "[classifier] 已停止 (PID $PID)"
  else
    echo "[classifier] 未运行（清理过期 PID 文件）"
  fi
  rm -f "$PID_FILE"
else
  echo "[classifier] 未运行"
fi
