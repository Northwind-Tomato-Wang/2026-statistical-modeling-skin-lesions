# 环境与复现步骤

## 先核对报告结果

在仓库根目录打开终端，以下两条命令只用 Python 标准库。

```powershell
python -X utf8 check_results.py
python reproduce.py all --data .. --plan
```

第一条从 [results](results/) 的五折指标和 99 次多分类实验记录重新计算主表，核对配对计数，打印已保存的患者重采样区间。第二条列出完整训练顺序。重新计算置信区间需要下面的逐图实验。

## 训练环境和数据

本机用 Python 3.11、RTX 5060 Ti 和 CUDA 13.0。以下命令适用于本机的 PowerShell 环境。其他环境先安装与显卡驱动匹配的 PyTorch 和 torchvision，再安装项目依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m unittest -v test_protocols
```

将 [ISIC 2024](https://www.kaggle.com/competitions/isic-2024-challenge/data) 和 [SD-198](https://doi.org/10.1007/978-3-319-46466-4_13) 放在同一个数据目录。下面的例子把代码和两个数据集并排放置。

```text
项目目录/
├── 2026-statistical-modeling-skin-lesions/
│   ├── reproduce.py
│   ├── lesion_repro/
│   └── results/
├── isic-2024-challenge/
│   ├── train-metadata.csv
│   └── train-image.hdf5
└── sd-198/
    ├── images.txt
    ├── image_class_labels.txt
    ├── classes.txt
    └── images/
```

首次提取特征会下载 PubMedCLIP 和 DINOv2，版本固定在 `lesion_repro/encoding.py`。已有本地模型时，给主命令添加 `--models 路径`，该目录下应有 `pubmedclip/` 和 `dinov2/` 两个 Hugging Face 模型目录。ResNet50 的 ImageNet V1 权重由 torchvision 单独缓存。

## 运行实验

```powershell
python reproduce.py all --data .. --workers 6
```

`--data` 始终指向两个数据集的上级目录。运行 `all` 会按表中顺序执行四步。只跑其中一步时，把 `all` 换成对应名称。全部结果写入 `runs/`，重新做一整轮时用 `--runs runs2` 指定新目录。相同目录会复用已提取的特征与已训练的 ResNet50，更换数据或模型版本时请使用新目录。

| 步骤 | 比较内容 | 主要输出 |
|---|---|---|
| baselines | 训练 ResNet50，与图文零样本、逻辑回归、随机森林比较 | isic-full-patient-comparison/metrics.json |
| explore | 三字段、增加直径、重复直径，按患者配对比较 AP | isic-text-cv、isic-rich-text-cv、isic-repeated-text-cv 下的 paired_ap.json |
| isic | 七字段与九字段，各自比较表格和文本 | isic-appearance-fpr5、isic-extended-fpr5 下的 summary.json，后者另有 vs_reference.json |
| transfer | 比较冻结特征、ISIC 权重和三种微调范围，核对逐图预测 | sd-transfer 下的 scores.csv、means.csv、transfer.png |

单独运行 transfer 时，若缺少 ISIC 训练权重会先训练 ResNet50。该步骤使用支持 BF16 的 CUDA 显卡，图像以 uint8 常驻显存。其余步骤默认使用 cuda:0，支持 `--device cpu`。原始数据、下载的模型、逐图预测和训练检查点保存在本地，仓库只附汇总结果与报告。

## 对照实验的实现

- `data.py` 对齐图像和元数据。ISIC 保留良恶性已知的 400,945 张图，同一位患者的图片分到同一折。
- `rich_text_cv.py` 生成文本并训练分类器。七字段包括年龄、性别、部位、最长径、边界不规则度、颜色变化和边界不对称度。九字段再加入面积和周围皮肤颜色对比度，使用较短的英文模板。
- `ablation.py` 实现带类别权重的逻辑回归。每折只用训练侧的患者验证集选择阈值，目标误报率为 5%。`fpr_validation_summary.py` 在测试集上按患者配对重采样 2,000 次，并输出两组独有的检出数。
- `sd_transfer.py` 固定每次划分的测试图片，类内打乱一次后逐档扩大训练集。三个随机种子为 42、43、44。冻结特征组使用 C=100 的逻辑回归，微调组使用相同的线性分类头和 AdamW。比较微调收益时用微调组内的冻结结果。
- `test_protocols.py` 检查阈值边界同分、表格与文本取值一致、测试集固定和训练集逐档包含关系。

## 补充实验

```powershell
python reproduce.py sd198 --data ..
python reproduce.py explain --data ..
```

sd198 复算早期的分层 80/20 和每类 5 张、其余全部测试两种划分，在训练侧选择正则化参数。explain 生成随机森林的 SHAP 归因、图像编码器注意力图和 t-SNE 图。其他单项命令可运行 `python -m lesion_repro --help` 查看。

### 扩展对照

下列命令沿用主实验生成的特征和划分，默认数据目录位于仓库上级。先完成 `all`，再按需执行。

```bash
python -m lesion_repro eda --data ../isic-2024-challenge --output runs/isic-eda
python -m lesion_repro isic --data ../isic-2024-challenge --features runs/isic.npz --protocol stratified --output runs/isic-stratified
python -m lesion_repro ablation --data ../isic-2024-challenge --features runs/isic.npz --output runs/isic-full-ablation-cuda --device cuda:0
python -m lesion_repro.supplement stability
python -m lesion_repro.supplement forest
python -m lesion_repro.supplement transfer
python -m lesion_repro.prompt_cv --data ../isic-2024-challenge
python -m lesion_repro.repeated_text_cv --data ../isic-2024-challenge --three-mentions
python -m lesion_repro.paired_ap runs/isic-three-mentions-cv text_number three_mentions --baseline-run runs/isic-rich-text-cv --data ../isic-2024-challenge
```

`plot_isic.py` 根据仓库内的三份配对汇总重画检出差值图。绘制中文标签时须安装微软雅黑、黑体或 Noto Sans CJK SC。重跑后，`runs/` 保存本次输出，`results/` 保留报告中的原始汇总记录。

### 逐项复核

```bash
python -m lesion_repro.fpr_validation_summary runs/isic-appearance-fpr5 --data ../isic-2024-challenge
python -m lesion_repro.fpr_validation_summary runs/isic-extended-fpr5 --data ../isic-2024-challenge
python -m lesion_repro.fpr_validation_summary runs/isic-extended-fpr5 --reference runs/isic-appearance-fpr5 --data ../isic-2024-challenge
python -m lesion_repro.check_transfer runs/sd-transfer
```

第一组命令读取每折测试分数、训练与验证清单、阈值和患者编号，复算检出差及其配对区间。最后一条命令从每次保存的前五名预测重算准确率，核对测试图片索引后再画图。
