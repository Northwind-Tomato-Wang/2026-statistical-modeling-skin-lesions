"""Check saved SD-198 predictions and plot the three comparisons."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def verify(root):
    scores = pd.read_csv(root / "scores.csv")
    assert len(scores) == 99 and not scores.duplicated(["model", "seed", "cap"]).any()
    with np.load(root / "splits.npz") as data:
        for row in scores.itertuples():
            key = f"{row.seed}_{row.cap}"
            test, train = data[key + "_test"], data[key + "_train"]
            assert np.array_equal(test, data[f"{row.seed}_all_test"])
            assert not np.intersect1d(test, train).size
            assert len(np.unique(train)) == row.train and len(test) == row.test
            with np.load(root / f"{row.model}_{key}.npz") as result:
                hits = result["rank"] == data["labels"][test, None]
                assert np.isfinite(result["loss"]).all()
                assert np.isclose(hits[:, 0].mean(), row.top1)
                assert np.isclose(hits.any(1).mean(), row.top5)
    return scores


def plot(root, scores):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    groups = [
        ("预训练模型与标注量", {"imagenet": "ResNet50", "pubmed": "PubMedCLIP", "dino": "DINOv2"}),
        ("ResNet50 的训练经历", {"imagenet": "ImageNet", "isic": "ImageNet + ISIC"}),
        (
            "ResNet50 的微调范围",
            {"frozen": "冻结骨干", "layer4": "微调最后一组残差块", "full": "全量微调"},
        ),
    ]
    for ax, (title, models) in zip(axes, groups):
        for name, label in models.items():
            series = scores[scores.model == name].groupby("cap", sort=False).top1.mean()
            ax.plot(
                ["全部" if x == "all" else x for x in series.index],
                series * 100,
                "o-",
                label=label,
                linewidth=2,
            )
        ax.set(title=title, xlabel="每类训练图片上限", ylabel="Top-1 准确率 (%)")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(root / "transfer.png", dpi=200)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    plot(folder, verify(folder))
