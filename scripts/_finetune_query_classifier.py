"""查询分类 BERT 微调脚本（手动 PyTorch 训练循环，不使用 HF Trainer）.

任务: 二分类 —— 判断用户查询是「通用知识」还是「专业咨询」.
流程:
    读取 jsonl 数据 -> 分层划分训练/验证集 -> 分词编码 -> DataLoader
    -> BertForSequenceClassification(base=bert-base-chinese, num_labels=2)
    -> 手写训练循环(前向/反向/优化器/学习率调度/梯度裁剪)
    -> 每个 epoch 验证集评估 -> 保存验证 loss 最优的模型
    -> 加载最优模型输出分类报告/混淆矩阵

用法:
    直接修改下方「配置区」里的参数，然后运行:
    python scripts/_finetune_query_classifier.py
"""

from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,
    get_linear_schedule_with_warmup,
)

LABEL_MAP = {"通用知识": 0, "专业咨询": 1}
LABEL_NAMES = ["通用知识", "专业咨询"]

# ==================== 配置区（想改参数直接改这里，不需要命令行） ====================
BASE_MODEL = "/home/user9763/models/bert-base-chinese"                              # 基础预训练 BERT 目录
DATA_PATH = "/home/user9763/IT/integrated_qa_system/data/model_generic_5000.json"   # 训练数据 jsonl
OUTPUT_DIR = "/home/user9763/models/bert_query_classifier_manual"                   # 微调后模型保存目录
EPOCHS = 3                # 训练轮数
BATCH_SIZE = 8            # 每个 batch 的训练/验证样本数
LR = 5e-5                 # 学习率
WEIGHT_DECAY = 0.01       # 权重衰减(防过拟合)
WARMUP_STEPS = 20         # 学习率预热步数
MAX_LENGTH = 128          # 分词最大长度
VAL_RATIO = 0.2           # 验证集比例
SEED = 42                 # 随机种子
MAX_GRAD_NORM = 1.0       # 梯度裁剪阈值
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
    """从基础 BERT 目录加载主干权重到 BertForSequenceClassification(分类头随机初始化).

    说明: 原项目拷来的基础模型里只有旧版 pickle 格式的 pytorch_model.bin,
    当前 torch 2.10 + transformers 4.45 默认 weights_only=True 读不了旧格式;
    这里手动用 weights_only=False 加载(本地可信文件), strict=False 忽略预训练头(cls.*),
    新初始化的 classifier.* (2 分类头) 会被保留.
    """
    config = BertConfig.from_pretrained(base_model_dir, num_labels=num_labels)
    model = BertForSequenceClassification(config)
    weights_file = os.path.join(base_model_dir, "pytorch_model.bin")
    state_dict = torch.load(weights_file, map_location="cpu", weights_only=False)
    # 这份 bert-base-chinese 是旧 TF 转换格式: LayerNorm 权重名是 gamma/beta, 映射成 PyTorch 的 weight/bias
    state_dict = {
        (k[:-6] + ".weight" if k.endswith(".gamma") else k[:-5] + ".bias" if k.endswith(".beta") else k): v
        for k, v in state_dict.items()
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    real_missing = [k for k in missing if not k.startswith("classifier.")]
    print(
        f"加载基础模型: {base_model_dir} | 预期随机初始化分类头: "
        f"{[k for k in missing if k.startswith('classifier.')]} | 其他缺失: {real_missing} | 忽略键: {len(unexpected)}"
    )
    return model


class QueryDataset(Dataset):
    """把文本和标签封装成 PyTorch Dataset: 每条样本返回 input_ids / attention_mask / labels."""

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


@torch.no_grad()
def evaluate(model, dataloader, device) -> tuple[float, float, list[int], list[int]]:
    """在验证集上评估: 返回 (平均 loss, accuracy, 真实标签列表, 预测标签列表)."""
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    all_labels, all_preds = [], []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)                       # 带 labels 时 outputs.loss 自动为交叉熵
        loss = outputs.loss
        logits = outputs.logits

        total_loss += loss.item() * batch["labels"].size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == batch["labels"]).sum().item()
        total += batch["labels"].size(0)
        all_labels.extend(batch["labels"].cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    return total_loss / max(total, 1), correct / max(total, 1), all_labels, all_preds


def main() -> None:
    set_seed(SEED)

    # 1. 选择设备
    if DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(DEVICE)
    print(f"device: {device}")

    # 2. 读取数据并分层划分训练/验证集 (保持两类比例一致)
    texts, labels = load_jsonl_data(DATA_PATH)
    print(f"数据集总数: {len(texts)} | 通用知识: {labels.count(0)} | 专业咨询: {labels.count(1)}")
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=VAL_RATIO, random_state=SEED, stratify=labels
    )
    print(f"训练集: {len(train_texts)} | 验证集: {len(val_texts)}")

    # 3. 分词器 + Dataset + DataLoader
    tokenizer = BertTokenizer.from_pretrained(BASE_MODEL)
    train_dataset = QueryDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    val_dataset = QueryDataset(val_texts, val_labels, tokenizer, MAX_LENGTH)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 4. 模型: 在 bert-base-chinese 主干上接 2 分类头
    model = load_base_classifier(BASE_MODEL, num_labels=2)
    model.to(device)

    # 5. 优化器 + 学习率调度器 (线性 warmup + 线性衰减)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = min(WARMUP_STEPS, total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # 6. 手写训练循环
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        start = time.perf_counter()

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad()                      # 1) 清空上一步梯度
            outputs = model(**batch)                   # 2) 前向: 带 labels 自动算交叉熵 loss
            loss = outputs.loss
            loss.backward()                            # 3) 反向传播, 计算梯度
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)  # 4) 梯度裁剪防爆炸
            optimizer.step()                           # 5) 更新参数
            scheduler.step()                           # 6) 更新学习率

            train_loss_sum += loss.item() * batch["labels"].size(0)
            preds = torch.argmax(outputs.logits, dim=1)
            train_correct += (preds == batch["labels"]).sum().item()
            train_total += batch["labels"].size(0)

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # 每个 epoch 结束在验证集上评估
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device)
        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.perf_counter() - start
        print(
            f"Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={lr_now:.2e} | {elapsed:.1f}s"
        )

        # 保存验证 loss 最低的模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            print(f"  -> 保存最优模型到 {OUTPUT_DIR} (val_loss={val_loss:.4f})")

    # 7. 加载最优模型, 输出分类报告和混淆矩阵
    print("\n加载最优模型进行最终评估 ...")
    best_model = BertForSequenceClassification.from_pretrained(OUTPUT_DIR)
    best_model.to(device)
    _, val_acc, true_labels, pred_labels = evaluate(best_model, val_loader, device)
    print(f"最优模型验证集准确率: {val_acc:.4f}")
    print("分类报告:")
    print(classification_report(true_labels, pred_labels, target_names=LABEL_NAMES, digits=4))
    print("混淆矩阵:")
    print(confusion_matrix(true_labels, pred_labels))


if __name__ == "__main__":
    main()
