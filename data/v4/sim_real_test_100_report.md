# v4 分类器（方案 A）模拟真实 100 条评测报告

- 模型: `/home/user9763/models/bert_query_classifier_trainer_v4`
- 测试集: `/home/user9763/IT/integrated_qa_system/data/v4/sim_real_test_100.jsonl` (50 课程咨询类专业咨询 + 50 通用知识)
- 准确率: 1.0000 (100/100)
- 混淆矩阵 (行=真实, 列=预测, 顺序: 通用知识, 专业咨询): `[[50, 0], [0, 50]]`

## 分类报告

```
              precision    recall  f1-score   support

        通用知识     1.0000    1.0000    1.0000        50
        专业咨询     1.0000    1.0000    1.0000        50

    accuracy                         1.0000       100
   macro avg     1.0000    1.0000    1.0000       100
weighted avg     1.0000    1.0000    1.0000       100
```

## 错例 (0 条)

无
