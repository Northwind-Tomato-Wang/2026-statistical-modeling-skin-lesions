# 基于多模态迁移学习的皮肤病分类

2026 年全国大学生统计建模大赛本科生组团队项目。项目研究在恶性样本稀少、目标域标注有限的条件下，如何利用预训练模型完成皮肤病分类。

## 建模流程

1. 在 ISIC 2024 良恶性二分类任务中，将年龄、性别、病灶部位等元数据转换为文本提示。使用冻结的 PubMedCLIP 编码图像和文本，将两个 512 维向量拼接为 1,024 维特征。
2. 使用类别加权随机森林处理类别不平衡，以 ResNet50 视觉模型和零样本 PubMedCLIP 为对照，结合 ROC、PR 曲线和混淆矩阵评估模型。
3. 在 SD-198 的 198 类任务中，使用冻结的视觉特征和带 L2 正则化的多项逻辑回归进行小样本迁移。论文另用 SHAP 和注意力热图分别分析模态贡献和图像关注区域。

## 提交论文报告的结果

| 数据集与任务 | 指标 | 结果 |
| --- | --- | --- |
| ISIC 2024，良恶性二分类 | ROC-AUC / PR-AUC | 0.930 / 0.0258 |
| ISIC 2024，良恶性二分类 | 灵敏度 / 特异度 | 82.3% / 88.6% |
| SD-198，198 类分类 | Top-1 / Top-5 准确率 | 48.97% / 76.99% |

ISIC 2024 的视觉基线报告 PR-AUC 为 0.003。SD-198 的对照是随机猜测，结果反映了该数据集上候选类别列表的覆盖情况。两组指标都来自数据集实验。

## 代码归档

- [table_to_text.py](code/table_to_text.py) 将 ISIC 元数据转成文本提示。
- [extract_features.py](code/extract_features.py) 提取并拼接图像和文本特征。
- [train_classifier.py](code/train_classifier.py) 拟合类别加权逻辑回归和随机森林，默认输出逻辑回归的评估结果。

三份脚本是本地留存的二分类原型。依赖 Python、PyTorch、Transformers、Pillow、pandas、NumPy、tqdm 和 scikit-learn。按上面顺序阅读或运行。运行前需要修改脚本里的本地路径，并将 ISIC 图像按 `isic_id.jpg` 存放。特征提取遇到无法读取的图片时会跳过该行，训练前须按成功提取的样本索引同步筛选元数据，确保特征与标签逐行对应。论文指标取自终稿表 4 和表 6，现有归档缺少完整的终稿评估、迁移及归因代码。

## 数据来源

- [ISIC 2024 Challenge](https://www.kaggle.com/competitions/isic-2024-challenge)
- SD-198，Sun 等，*Benchmarking Deep Learning Models for Skin Disease Diagnosis with a New Public Database*，ECCV 2016。
