# 欺诈对话对抗改写实验

本项目提供与报告一致的轻量级实验流程，涵盖数据处理、基线模型训练与对抗改写评估。

## 依赖说明

必需依赖：
- Python 3.9+
- pandas
- scikit-learn
- numpy

可选依赖（提升改写效果）：
- transformers（用于 MLM 候选词生成）
- jieba（用于中文分词与词性一致性过滤）

## 快速开始

```bash
python run_experiment.py
```

## 常用参数

```bash
python run_experiment.py --rewrite hybrid --attack-model svm --out outputs/test_adv.csv
python run_experiment.py --rewrite word --attack-model rf --rewrite-all
python run_experiment.py --sample-train 2000 --sample-test 400
```

## 说明

- 默认模型为 TF‑IDF + SVM 与 TF‑IDF + RandomForest。
- 改写支持 `word`、`sentence` 与 `hybrid` 三种模式。
- 未安装 `transformers` 时会回退到内置同义词表。
