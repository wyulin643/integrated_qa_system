"""查询分类 BERT 微调脚本（HuggingFace Trainer 版本）.

与手动版脚本的区别: 训练循环、反向传播、优化器更新、每个 epoch 的评估/保存
都由 transformers.Trainer 自动完成, 我们只负责:
    数据 -> 模型 -> TrainingArguments -> Trainer.train()

任务: 二分类 —— 判断用户查询是「通用知识」还是「专业咨询」.
用法: 修改下方「配置区」后直接运行:
    python scripts/finetune_query_classifier_trainer.py
"""

from __future__ import annotations

import json
import math
import os
import random

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,
    Trainer,
    TrainingArguments,
)

from training_logger import append_training_log, build_training_entry


LABEL_MAP = {"通用知识": 0, "专业咨询": 1}
LABEL_NAMES = ["通用知识", "专业咨询"]

# ==================== 配置区 ====================
BASE_MODEL = "/home/user9763/models/bert-base-chinese"                              # 基础预训练 BERT 目录
DATA_PATH = "/home/user9763/IT/integrated_qa_system/data/model_generic_v4.jsonl"   # 训练数据 jsonl (v4 方案A: 专业咨询=课程咨询, 通用知识=概念/原理/代码/常识)
OUTPUT_DIR = "/home/user9763/models/bert_query_classifier_trainer_v4"              # 最终模型保存目录 (v4)
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")                            # Trainer 中间检查点目录
EPOCHS = 3                # 训练轮数
BATCH_SIZE = 8            # 每个设备上的训练/验证 batch 大小
LR = 5e-5                 # 学习率
WEIGHT_DECAY = 0.01       # 权重衰减
WARMUP_STEPS = 20         # 学习率预热步数
MAX_LENGTH = 128          # 分词最大长度
VAL_RATIO = 0.2           # 验证集比例
SEED = 42                 # 随机种子
DEVICE = "cuda"           # "auto" / "cuda" / "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl_data(data_path: str) -> tuple[list[str], list[int]]:
    """读取 jsonl: 每行 {"query": "...", "label": "通用知识"/"专业咨询"}."""
    texts, labels = [], []
    with open(data_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            label = item["label"]
            if label not in LABEL_MAP:
                raise ValueError(f"第 {line_no} 行未知标签: {label}")
            texts.append(item["query"])
            labels.append(LABEL_MAP[label])
    return texts, labels


def load_base_classifier(base_model_dir: str, num_labels: int = 2) -> BertForSequenceClassification:
    """从 bert-base-chinese 加载主干权重到二分类模型(分类头随机初始化).

    原项目的 pytorch_model.bin 是旧版 pickle 格式, 且 LayerNorm 权重名是 gamma/beta;
    这里手动 torch.load(weights_only=False) 并映射成 weight/bias.
    """
    config = BertConfig.from_pretrained(base_model_dir, num_labels=num_labels)
    model = BertForSequenceClassification(config)
    weights_file = os.path.join(base_model_dir, "pytorch_model.bin")
    state_dict = torch.load(weights_file, map_location="cpu", weights_only=False)
    state_dict = {
        (k[:-6] + ".weight" if k.endswith(".gamma") else k[:-5] + ".bias" if k.endswith(".beta") else k): v
        for k, v in state_dict.items()
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        f"加载基础模型: {base_model_dir} | 随机初始化分类头: "
        f"{[k for k in missing if k.startswith('classifier.')]} | 其他缺失: "
        f"{[k for k in missing if not k.startswith('classifier.')]} | 忽略键: {len(unexpected)}"
    )
    return model



class QueryDataset(Dataset):
    """每条样本返回 input_ids / attention_mask / labels, 可直接交给 Trainer 的 DataLoader."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer: BertTokenizer, max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def compute_metrics(eval_pred) -> dict[str, float]:
    """Trainer 每个 epoch 评估时调用的指标函数: 计算准确率."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": float((predictions == labels).mean())}


def main() -> None:
    set_seed(SEED)

    # 1. 设备: Trainer 会根据 TrainingArguments 中有无 GPU/use_cpu 自动选择;
    #    这里只用 DEVICE 决定是否禁用 GPU
    use_cuda = DEVICE == "cuda" or (DEVICE == "auto" and torch.cuda.is_available())
    print(f"device: {'cuda' if use_cuda else 'cpu'}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 2. 读取数据 + 分层划分
    texts, labels = load_jsonl_data(DATA_PATH)
    print(f"数据集总数: {len(texts)} | 通用知识: {labels.count(0)} | 专业咨询: {labels.count(1)}")
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=VAL_RATIO, random_state=SEED, stratify=labels
    )
    print(f"训练集: {len(train_texts)} | 验证集: {len(val_texts)}")

    # 3. 分词器 + Dataset
    tokenizer = BertTokenizer.from_pretrained(BASE_MODEL)
    train_dataset = QueryDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    val_dataset = QueryDataset(val_texts, val_labels, tokenizer, MAX_LENGTH)

    # 4. 模型
    model = load_base_classifier(BASE_MODEL, num_labels=2)

    # 5. Trainer 的「训练说明书」: 等价于手动版里的 optimizer/scheduler/循环/评估/保存 相关配置
    training_args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,          # 中间 checkpoint 保存目录
        num_train_epochs=EPOCHS,            # 训练轮数
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,          # 线性 warmup 步数
        logging_steps=10,                   # 每 10 步打印一次日志
        evaluation_strategy="epoch",        # 每个 epoch 结束验证
        save_strategy="epoch",              # 每个 epoch 结束保存
        load_best_model_at_end=True,        # 训练结束加载最优模型
        save_total_limit=1,                 # 最多保留 1 个 checkpoint
        metric_for_best_model="eval_loss",  # 以验证集 loss 最小为最优
        fp16=False,
        seed=SEED,
        report_to="none",                   # 不上报 wandb 等
        use_cpu=not use_cuda,
    )

    # 6. 组装 Trainer 并开始训练 (训练循环/反向传播/优化器/调度器/评估/保存都在内部)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # 7. 保存最优模型+分词器到最终目录 (Trainer 已根据 eval_loss 加载最优模型)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"最优模型已保存到 {OUTPUT_DIR}")

    # 8. 最终评估: 输出分类报告和混淆矩阵
    predictions = trainer.predict(val_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=-1)
    accuracy = float(predictions.metrics["test_accuracy"])
    report_text = classification_report(val_labels, pred_labels, target_names=LABEL_NAMES, digits=4)
    report_dict = classification_report(
        val_labels, pred_labels, target_names=LABEL_NAMES, digits=4, output_dict=True
    )
    cm = confusion_matrix(val_labels, pred_labels).tolist()
    print(f"最优模型验证集准确率: {accuracy:.4f}")
    print("分类报告:")
    print(report_text)
    print("混淆矩阵:")
    print(cm)

    # 9. 写入训练日志 (logs/training_log.jsonl + training_log.md)
    #    从 trainer.state.log_history 里解析每个 epoch 的评估指标和训练 loss
    eval_by_epoch: dict[int, dict] = {}
    train_losses_by_epoch: dict[int, list[float]] = {}
    lr_by_epoch: dict[int, float] = {}
    for rec in trainer.state.log_history:
        if "eval_loss" in rec:
            ep = int(round(rec.get("epoch", 0)))
            eval_by_epoch[ep] = rec
        elif "loss" in rec:
            ep = max(1, math.ceil(rec.get("epoch", 1)))
            train_losses_by_epoch.setdefault(ep, []).append(rec["loss"])
            if "learning_rate" in rec:
                lr_by_epoch[ep] = rec["learning_rate"]

    history = []
    for ep in sorted(eval_by_epoch):
        rec = eval_by_epoch[ep]
        losses = train_losses_by_epoch.get(ep, [])
        history.append(
            {
                "epoch": ep,
                "train_loss": round(sum(losses) / len(losses), 4) if losses else None,
                "train_acc": None,  # Trainer 默认不记录训练集准确率
                "val_loss": round(float(rec["eval_loss"]), 4),
                "val_acc": round(float(rec.get("eval_accuracy", 0.0)), 4),
                "lr": lr_by_epoch.get(ep),
                "seconds": None,
            }
        )
    best_epoch = min(eval_by_epoch, key=lambda ep: eval_by_epoch[ep]["eval_loss"]) if eval_by_epoch else None
    best_val_loss = eval_by_epoch[best_epoch]["eval_loss"] if best_epoch is not None else None

    entry = build_training_entry(
        script="finetune_query_classifier_trainer.py",
        mode="trainer",
        output_dir=OUTPUT_DIR,
        config={
            "base_model": BASE_MODEL,
            "data_path": DATA_PATH,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "warmup_steps": WARMUP_STEPS,
            "max_length": MAX_LENGTH,
            "val_ratio": VAL_RATIO,
            "seed": SEED,
            "device": "cuda" if use_cuda else "cpu",
            "trainer": "transformers.Trainer",
            "logging_steps": 10,
            "metric_for_best_model": "eval_loss",
        },
        total=len(texts),
        label_counts={"通用知识": labels.count(0), "专业咨询": labels.count(1)},
        train_size=len(train_texts),
        train_label_counts={"通用知识": train_labels.count(0), "专业咨询": train_labels.count(1)},
        val_size=len(val_texts),
        val_label_counts={"通用知识": val_labels.count(0), "专业咨询": val_labels.count(1)},
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        accuracy=accuracy,
        report_text=report_text,
        report_dict=report_dict,
        confusion_matrix=cm,
    )
    append_training_log(entry)
    print(f"训练日志已写入: logs/training_log.jsonl ({entry['run_id']})")


if __name__ == "__main__":
    main()
