"""训练实验日志工具.

每次训练结束调用 append_training_log(entry):
  1. 往 logs/training_log.jsonl 追加一行 JSON (机器可读, 含 version 字段)
  2. 根据 jsonl + logs/version_notes.json 重新生成 logs/training_log.md (按 V1/V2/V3/V4... 分版本)
"""

from __future__ import annotations

import datetime
import json
import os
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_DIR / "logs"
JSONL_PATH = LOG_DIR / "training_log.jsonl"
MD_PATH = LOG_DIR / "training_log.md"
VERSION_NOTES_PATH = LOG_DIR / "version_notes.json"


def _read_entries() -> list[dict]:
    if not JSONL_PATH.exists():
        return []
    entries = []
    for line in JSONL_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def _next_run_index() -> int:
    max_idx = 0
    for entry in _read_entries():
        m = re.match(r"run-(\d+)", str(entry.get("run_id", "")))
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def infer_version(entry: dict) -> str:
    """根据 entry.version 或 config.data_path 推断版本号, 如 V1/V2/V3/V4."""
    if entry.get("version"):
        return str(entry["version"])
    data_path = str(entry.get("config", {}).get("data_path", ""))
    name = os.path.basename(data_path)
    m = re.search(r"model_generic_v(\d+)", name)
    if m:
        return f"V{m.group(1)}"
    if "model_generic_5000" in name:
        return "V1"
    return "未分类"


def _load_version_notes() -> dict:
    if not VERSION_NOTES_PATH.exists():
        return {}
    try:
        return json.loads(VERSION_NOTES_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def append_training_log(entry: dict) -> dict:
    """追加一条训练记录并重建 markdown 日志, 返回补全 run_id/timestamp/version 后的 entry."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not entry.get("run_id"):
        mode = entry.get("mode", "run")
        entry["run_id"] = f"run-{_next_run_index():03d}-{mode}"
    if not entry.get("timestamp"):
        entry["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry["version"] = infer_version(entry)

    with JSONL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    _rebuild_markdown(_read_entries())
    return entry


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _version_sort_key(version: str) -> tuple[int, str]:
    m = re.match(r"V(\d+)", version)
    return (int(m.group(1)) if m else 9999, version)


def _render_run(e: dict) -> list[str]:
    lines: list[str] = []
    lines.append(f"#### {e.get('run_id', '')} — {e.get('timestamp', '')}")
    lines.append("")
    lines.append(f"- **脚本**: `{e.get('script', '')}`（模式: {e.get('mode', '')}）")
    lines.append(f"- **输出模型**: `{e.get('output_dir', '')}`")

    cfg = e.get("config", {})
    if cfg:
        lines.append("")
        lines.append("**参数配置**")
        lines.append("")
        lines.append("| 参数 | 值 |")
        lines.append("|---|---|")
        for k, v in cfg.items():
            lines.append(f"| {k} | `{v}` |")

    data = e.get("data", {})
    if data:
        lines.append("")
        lines.append("**数据**")
        lines.append("")
        lines.append(f"- 总样本: {data.get('total')} | 类别分布: {data.get('label_counts')}")
        lines.append(
            f"- 训练集: {data.get('train_size')} {data.get('train_label_counts')} | "
            f"验证集: {data.get('val_size')} {data.get('val_label_counts')}"
        )

    history = e.get("history", [])
    if history:
        lines.append("")
        lines.append("**每轮指标**")
        lines.append("")
        lines.append("| epoch | train_loss | train_acc | val_loss | val_acc | lr | seconds |")
        lines.append("|---|---|---|---|---|---|---|")
        for h in history:
            lr_val = h.get("lr")
            lr_str = f"{lr_val:.2e}" if isinstance(lr_val, (int, float)) else "-"
            lines.append(
                f"| {h.get('epoch', '-')} | {_fmt(h.get('train_loss'))} | {_fmt(h.get('train_acc'))} "
                f"| {_fmt(h.get('val_loss'))} | {_fmt(h.get('val_acc'))} | {lr_str} "
                f"| {_fmt(h.get('seconds'))} |"
            )

    lines.append("")
    lines.append("**最终结果**")
    lines.append("")
    lines.append(f"- 最优 epoch: {_fmt(e.get('best_epoch'))} | best_val_loss: {_fmt(e.get('best_val_loss'))}")
    result = e.get("result", {})
    lines.append(f"- 验证集准确率: {_fmt(result.get('accuracy'))}")
    if result.get("classification_report_text"):
        lines.append("- 分类报告:")
        lines.append("")
        lines.append("```")
        lines.append(result["classification_report_text"].rstrip())
        lines.append("```")
    if result.get("confusion_matrix") is not None:
        lines.append(f"- 混淆矩阵: `{result.get('confusion_matrix')}`")
    if e.get("notes"):
        lines.append(f"- 备注: {e['notes']}")
    lines.append("")
    return lines


def _rebuild_markdown(entries: list[dict]) -> None:
    notes_map = _load_version_notes()
    grouped: dict[str, list[dict]] = {}
    for e in entries:
        v = infer_version(e)
        grouped.setdefault(v, []).append(e)

    lines = [
        "# 训练实验日志（按版本 V1 → V2 → V3 → V4 ...）",
        "",
        "> 数据来源: `logs/training_log.jsonl`（每次训练自动追加） + `logs/version_notes.json`（版本说明）；本文件自动重新生成。",
        "",
        "## 版本目录",
        "",
    ]
    for v in sorted(grouped, key=_version_sort_key):
        note = notes_map.get(v, {})
        title = note.get("title", f"{v}（未填写版本说明）")
        lines.append(f"- [{title}](#{v.lower()})")
    lines.append("")
    lines.append("---")
    lines.append("")

    for v in sorted(grouped, key=_version_sort_key):
        note = notes_map.get(v, {})
        title = note.get("title", f"{v}（未填写版本说明）")
        lines.append(f'<a id="{v.lower()}"></a>')
        lines.append("")
        lines.append(f"## {title}")
        lines.append("")
        if note.get("definition"):
            lines.append(f"> **标签定义**：{note['definition']}")
            lines.append("")

        if note.get("done"):
            lines.append("### 这个版本做了什么")
            lines.append("")
            for item in note["done"]:
                lines.append(f"- {item}")
            lines.append("")

        if note.get("problems"):
            lines.append("### 遇到的问题")
            lines.append("")
            for item in note["problems"]:
                lines.append(f"- {item}")
            lines.append("")

        if note.get("evaluations"):
            lines.append("### 评测结果")
            lines.append("")
            for item in note["evaluations"]:
                lines.append(f"- {item}")
            lines.append("")

        lines.append("### 训练记录（runs）")
        lines.append("")
        for e in grouped[v]:
            lines.extend(_render_run(e))

        if note.get("next"):
            lines.append("### 如何基于这一版迭代到下一版")
            lines.append("")
            lines.append(note["next"])
            lines.append("")
        lines.append("---")
        lines.append("")

    MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def build_training_entry(
    *,
    script: str,
    mode: str,
    output_dir: str,
    config: dict,
    total: int,
    label_counts: dict,
    train_size: int,
    train_label_counts: dict,
    val_size: int,
    val_label_counts: dict,
    history: list[dict],
    best_epoch: int | None,
    best_val_loss: float | None,
    accuracy: float,
    report_text: str,
    report_dict: dict,
    confusion_matrix: list[list[int]],
    notes: str = "",
    version: str | None = None,
) -> dict:
    """组装一条标准训练日志记录（训练脚本直接调用它即可）."""
    entry = {
        "script": script,
        "mode": mode,
        "output_dir": output_dir,
        "config": config,
        "data": {
            "total": total,
            "label_counts": label_counts,
            "train_size": train_size,
            "train_label_counts": train_label_counts,
            "val_size": val_size,
            "val_label_counts": val_label_counts,
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "result": {
            "accuracy": round(float(accuracy), 4),
            "classification_report_text": report_text,
            "classification_report": report_dict,
            "confusion_matrix": confusion_matrix,
        },
        "notes": notes,
    }
    if version:
        entry["version"] = version
    return entry
