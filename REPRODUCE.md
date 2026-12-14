# 皮肤病图像识别中的多模态融合与迁移学习

我们先在 ISIC 2024 上比较同一组临床资料的表格和文本表示，再研究缺少逐图资料时如何利用这些图文配对。SD-198 上的第一种方法直接拼接预测文本向量，第二种方法用临床文本监督残差适配器，最后将适配后的图像分类分数与 DINOv2 的分数融合。

## 快速核对

解压后进入含 run.py 的目录。下面两条命令只需要 Python 3.11 标准库。

```powershell
python -X utf8 tests/check_results.py
python run.py all --data .. --plan
```

第一条从 results/ 的五折计数、各次命中数和配对记录复算主表，并显示已保存的患者重采样区间。第二条列出完整运行顺序。重新做逐患者重采样需要原始数据和逐图预测。

## 实验结果

ISIC 按患者五折划分。每折在训练患者中另划验证集选择阈值，目标误报率为 5%。AP 取五折均值，检出数与实际误报率按五折测试预测合计。

| 临床输入 | 平均 AP | 测试误报率 | 检出数 / 393 |
|---|---:|---:|---:|
| 七字段表格 | 0.03018 | 5.119% | 242 |
| 七字段文本 | 0.04035 | 5.085% | 262 |
| 九字段表格 | 0.02582 | 5.135% | 245 |
| 九字段文本 | 0.05221 | 5.103% | 264 |

七字段文本独自检出 34 张，表格独自检出 14 张，净增 20 张。按患者配对重采样 2,000 次的 95% 区间为 [6, 33]。九字段文本相对七字段文本净增 2 张，区间为 [-9, 14]。后续迁移实验使用七字段描述。

SD-198 按图片分层划分。表中前三列为各训练规模下三次划分的平均 Top-1。

| 模型 | 每类 5 张 | 每类至多 20 张 | 全量 | 全量 Top-5 |
|---|---:|---:|---:|---:|
| PubMedCLIP | 26.58% | 42.96% | 48.13% | 77.85% |
| 拼接预测的文本向量 | 21.09% | 38.78% | 43.90% | 74.30% |
| 文本监督的视觉适配器 | 26.51% | 42.78% | 48.86% | 77.54% |
| DINOv2 | 32.84% | 52.89% | 60.02% | 85.06% |
| 原始双模型融合 | 35.34% | 55.92% | 62.08% | 86.13% |
| 文本监督后融合 | 35.60% | 56.51% | 62.78% | 86.33% |

全量下，原始融合相对 DINOv2 提高 2.05 个百分点，文本监督相对原始融合再提高 0.71 个百分点。差值从舍入前的比例计算。三次划分共用一次源任务训练，测试集之间可能重叠。

## 环境

本机使用 Python 3.11、RTX 5060 Ti 和 CUDA 13.0。训练和特征提取默认使用第一张 CUDA 显卡。多分类逻辑回归使用 4 个 CPU 线程。environment.txt 记录实际使用的主要版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py plot
```

plot 从随包记录生成架构图、字段对照、消融图、损失曲线、瀑布图和热力图，写到 runs/figures/。中文图采用 Microsoft YaHei 字体。原始图片、临床表格、预训练编码器和大规模特征缓存需要单独准备。

## 数据和权重

```text
工作目录/
├── skin-lesion-transfer/
│   ├── run.py
│   ├── src/
│   ├── checkpoints/text.pt
│   ├── results/
│   └── tests/
├── isic-2024-challenge/
│   ├── train-metadata.csv
│   └── train-image.hdf5
└── sd-198/
    ├── images/
    ├── images.txt
    ├── image_class_labels.txt
    └── classes.txt
```

数据来源为 [ISIC 2024 Challenge](https://www.kaggle.com/competitions/isic-2024-challenge/data) 和 [SD-198](https://doi.org/10.1007/978-3-319-46466-4_13)。ISIC 中保留 iddx_1 为 Benign 或 Malignant 的 400,945 张图。SD-198 使用 6,584 张图片及其类别编号。

首次提取会下载 [PubMedCLIP](https://huggingface.co/flaviagiammarino/pubmed-clip-vit-base-patch32) 与 [DINOv2](https://huggingface.co/facebook/dinov2-base)，固定版本见 src/encoding.py。已有本地快照时传入 --models 路径，目录下应有 pubmedclip/ 和 dinov2/。--data 指向上述工作目录，--runs 指向实验输出目录。缓存随数据和编码器版本绑定，切换数据、模型或运行环境时请使用新的 --runs 目录。

## 复现最终模型

只准备 SD-198 即可。checkpoints/text.pt 保存 ISIC 上训练的适配器参数和损失。分类头依赖训练划分，每次在对应训练集上重新拟合。

```powershell
python run.py final --data ..
python -X utf8 tests/check_results.py --results runs --final-only
```

## 完整实验

```powershell
python run.py all --data .. --runs runs
python -X utf8 tests/check_results.py --results runs
python run.py explain --data .. --runs runs
```

all 依次执行下表前九步。每一步也可以替换 all 单独运行。explain 作为补充单独执行，需先有七字段五折结果。

| 命令 | 实验和主要输出 |
|---|---|
| extract | 缓存 isic.npz、sd198.npz、sd198-dinov2.npz |
| isic-baseline | 数据分布，零样本、图文逻辑回归和随机森林，ROC、PR 和混淆矩阵 |
| fields | 三字段的图像、表格与文本对照，四字段数值与区间描述，直径重复、单位转换及长度对照 |
| isic-validation | 七字段、九字段五折测试，配对计数和患者重采样区间 |
| sd-baseline | 每类上限为 5、10、15、20、30 和全部的视觉基线 |
| projection | ISIC 岭回归预测文本特征、打乱对照与 SD-198 拼接实验 |
| adapter | 编码监督目标并训练七组适配器，输出 adapters/ 下的权重及 losses.json |
| transfer | 加载全部适配器，完成单模型和融合消融。先运行 adapter 或用 --weights 指定权重目录 |
| plot | 单独运行默认从 results/ 绘图。运行 plot --fresh 时从 --runs 下的完整实验绘图 |
| explain | 另做验证集校准的随机森林 SHAP、注意力、t-SNE 和七字段第一折的图文贡献分解 |

## 实现细节与复用

- src/data.py 负责 ID 对齐与划分。src/rich_text_cv.py 将年龄、性别、部位、最长径、边界不规则度、颜色变化和不对称度写成英文描述。九字段再加入面积和颜色对比度。src/ablation.py 实现带类别权重的逻辑回归。
- src/source_projection.py 使用第一折拟合患者的 256,607 对图文训练岭回归，正则系数 10。以训练文本均值为参照，在验证集前 8,192 张上计算预测误差降幅。src/transfer.py 将预测向量按目标训练集中心化并归一化，再与图像特征拼接。
- src/adapter.py 的残差分支为 512、128、512 维，中间使用 GELU。冻结预训练编码器，以标准化文本向量为目标，采用均方误差训练适配器和线性预测头。目标分类只保留适配器。AdamW 学习率 0.001，批量 2,048，共 6 轮。
- random 为未训练适配器，binary 为良恶性监督，attributes 为边界、颜色和不对称度监督，text 为七字段文本监督，joint 为良恶性与文本联合监督。两个 shuffle 组采用固定随机排列打乱配对。
- SD-198 使用种子 42、43、44。每个种子先固定测试集，再逐档扩大训练集。按文件 SHA-256 排除与完整训练池完全相同的测试图，分别保留 1,316、1,317、1,317 张。每个分类器采用 C=100 的逻辑回归。两路 198 个类别分数按图片分别标准化，再按 PubMedCLIP 占三分之一、DINOv2 占三分之二加权。
- results/ 各实验子目录中的 clean_scores.csv 为逐次命中数，clean_means.csv 为三次均值，changes.csv 记录改对、改错及净变化。results/figures/ 保存由同一套记录生成的图表。随包参考结果与本地 runs/ 分开保存。
