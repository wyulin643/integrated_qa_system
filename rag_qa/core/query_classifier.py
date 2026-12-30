# 该脚本用于: 基于BERT模型实现查询分类器, 将用户查询分为'通用知识'和'专业咨询'两大类.
# 核心流程: 加载预训练BERT模型 -> 数据预处理 -> 模型训练 -> 模型评估 -> 预测查询类别
# 应用场景: 在RAG系统中, 可根据分类结果决定是否需要检索专业文档.
# 本机适配: 分类模型放在 /home/user9763/models/bert_query_classifier (从原项目拷入).

# 导包
import json
import os
import sys

# 路径配置: 定位项目目录并加入系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))   # .../integrated_qa_system/rag_qa/core
rag_qa_path = os.path.dirname(current_dir)                 # .../integrated_qa_system/rag_qa
project_root = os.path.dirname(rag_qa_path)                # .../integrated_qa_system
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import requests
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from base.config import config
from base.logger import logger


class QueryClassifier:
    def __init__(self, model_path=None, use_api=None):
        # 1. 模型路径: 默认读取 config 中的 /home/user9763/models/bert_query_classifier
        self.model_path = model_path or config.CLASSIFIER_MODEL_PATH

        # 2. 分类器服务 API 地址 (config.ini [classifier]), 优先走 API
        self.api_url = config.CLASSIFIER_BASE_URL.rstrip("/") + config.CLASSIFIER_ENDPOINT
        self.use_api = bool(config.CLASSIFIER_BASE_URL) if use_api is None else use_api

        # 3. 分词器与模型: 懒加载, 只有不用 API 或 API 调用失败走本地兜底时才加载
        self.tokenizer = None
        self.model = None

        # 4. 运行时设备: 默认有 GPU 用 GPU, 可通过环境变量 CLASSIFIER_DEVICE=cpu 强制 CPU
        device_name = os.getenv("CLASSIFIER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device_name)

        # 5. 标签映射: 通用知识 -> 0, 专业咨询 -> 1
        self.label_map = {"通用知识": 0, "专业咨询": 1}

        # 6. 如果指定不用 API, 才在初始化时加载本地模型
        if not self.use_api:
            self._load_local_model()

    def _load_local_model(self):
        """懒加载本地 BERT 分词器与模型 (供 API 不可用兜底 或 本地训练/评估使用)."""
        # 1. 分词器: 优先从分类模型目录加载(内含 vocab.txt), 否则用 bert-base-chinese
        if self.tokenizer is None:
            tokenizer_path = self.model_path
            if not os.path.exists(os.path.join(tokenizer_path, "vocab.txt")):
                tokenizer_path = config.BERT_BASE_PATH
            self.tokenizer = BertTokenizer.from_pretrained(tokenizer_path)
        # 2. 模型
        if self.model is None:
            logger.info(f'使用设备: {self.device}')
            self.load_model()

    def load_model(self):
        """加载模型: 优先从 self.model_path 加载, 不存在则初始化基于 bert-base-chinese 的新模型."""
        if os.path.exists(os.path.join(self.model_path, "config.json")):
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            logger.info(f"加载模型: {self.model_path}")
        else:
            self.model = BertForSequenceClassification.from_pretrained(
                config.BERT_BASE_PATH, num_labels=2
            )
            self.model.to(self.device)
            logger.info("初始化新 BERT 模型")

    def save_model(self):
        """将训练好的模型和分词器保存到本地."""
        self.model.save_pretrained(self.model_path)
        self.tokenizer.save_pretrained(self.model_path)
        logger.info(f"保存模型至: {self.model_path}")

    def preprocess_data(self, texts, labels):
        """文本分词、截断、填充, 并将标签转换为数字."""
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        )
        return encodings, [self.label_map[label] for label in labels]

    def create_dataset(self, encodings, labels):
        """自定义 Dataset 类, 封装编码和标签."""
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                super().__init__()
                self.encodings = encodings
                self.labels = labels

            def __getitem__(self, idx):
                item = {key: val[idx] for key, val in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

            def __len__(self):
                return len(self.labels)

        return Dataset(encodings, labels)

    def train_model(self, data_file=None):
        """训练 BERT 分类模型, 区分查询为'通用知识'和'专业咨询'."""
        # 1. 默认数据集路径: 项目下 rag_qa/classify_data/model_generic_5000.json
        self._load_local_model()
        if data_file is None:
            data_file = os.path.join(project_root, "rag_qa", "classify_data", "model_generic_5000.json")
        if not os.path.exists(data_file):
            logger.error(f"数据集文件 {data_file} 不存在")
            raise FileNotFoundError(f"数据集文件 {data_file} 不存在")

        # 2. 加载数据集 (jsonl: 每行一个 {"query": ..., "label": ...})
        with open(data_file, "r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f if line.strip()]

        texts = [item["query"] for item in data]
        labels = [item["label"] for item in data]

        # 3. 划分训练集和测试集
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )

        # 4. 数据预处理
        train_encodings, train_labels = self.preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self.preprocess_data(val_texts, val_labels)
        train_dataset = self.create_dataset(train_encodings, train_labels)
        val_dataset = self.create_dataset(val_encodings, val_labels)

        # 5. 训练参数
        training_args = TrainingArguments(
            output_dir="./bert_results",
            num_train_epochs=3,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=20,
            weight_decay=0.01,
            logging_dir="./bert_logs",
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            save_total_limit=1,
            metric_for_best_model="eval_loss",
            fp16=False,
        )

        # 6. 初始化 Trainer 并训练
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics,
        )
        logger.info("开始训练 BERT 模型...")
        trainer.train()
        self.save_model()

        # 7. 评估模型
        self.evaluate_model(val_texts, val_labels)

    def compute_metrics(self, eval_pred):
        """计算准确率."""
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = (predictions == labels).mean()
        return {"accuracy": accuracy}

    def evaluate_model(self, texts, labels):
        """在给定文本和标签上评估模型, 输出分类报告和混淆矩阵."""
        encodings = self.tokenizer(
            texts, truncation=True, padding=True, max_length=128, return_tensors="pt"
        )
        dataset = self.create_dataset(encodings, labels)
        trainer = Trainer(model=self.model)
        predictions = trainer.predict(dataset)
        pred_labels = np.argmax(predictions.predictions, axis=-1)

        logger.info("分类报告:")
        logger.info(classification_report(true_labels := labels, pred_labels, target_names=["通用知识", "专业咨询"]))
        logger.info("混淆矩阵:")
        logger.info(confusion_matrix(true_labels, pred_labels))

    def predict_category(self, query):
        """对单个查询文本进行分类预测 -> '通用知识' 或 '专业咨询' (优先调用 8005 分类器服务)."""
        # 1. 优先调用分类器服务 API (服务启动时已完成模型加载和预热)
        if self.use_api:
            try:
                resp = requests.post(self.api_url, json={"query": query}, timeout=10)
                resp.raise_for_status()
                return resp.json().get("category", "通用知识")
            except Exception as e:
                logger.warning(f"调用分类器服务失败 ({self.api_url}): {e}, 回退本地模型")
                self.use_api = False

        # 2. 本地模型兜底 (首次使用时才加载)
        if self.model is None or self.tokenizer is None:
            self._load_local_model()
        if self.model is None:
            logger.error("模型未训练或加载!")
            return '通用知识'

        encoding = self.tokenizer(
            query, truncation=True, padding=True, max_length=128, return_tensors="pt"
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**encoding)
            prediction = torch.argmax(outputs.logits, dim=1).item()

        return '专业咨询' if prediction == 1 else '通用知识'


# 测试代码.
if __name__ == '__main__':
    query_classify = QueryClassifier()

    # 训练模型(需要数据集):
    # query_classify.train_model()

    # 示例预测
    result = query_classify.predict_category('大数据分析师需要考取哪些证书')
    print(result)
