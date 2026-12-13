"""从三组配对统计画出净检出差及患者重采样区间。"""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(folder):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    groups = [
        ("seven", "七字段：文本 vs 表格"),
        ("nine", "九字段：文本 vs 表格"),
        ("nine-vs-seven", "文本：九字段 vs 七字段"),
    ]
    fig, ax = plt.subplots(figsize=(10.8, 3.1))
    fig.subplots_adjust(left=0.25, right=0.97, bottom=0.24, top=0.93)
    ax.set(xlim=(-13, 51), ylim=(-0.48, 2.48), xticks=range(-10, 41, 10))
    ax.set_yticks([2, 1, 0], [label for _, label in groups], fontsize=12)
    ax.set_xlabel("左侧方案相对右侧方案净多检出的恶性图片数（张）", fontsize=11, labelpad=8)
    ax.axvline(0, color="#61768a", ls="--", lw=1.2)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors="#20374d")
    for i, (key, _) in enumerate(groups):
        ref = "reference_text" if key == "nine-vs-seven" else "table"
        stats = json.loads((folder / f"isic-{key}.json").read_text(encoding="utf-8"))
        diff = stats["text"]["tp"] - stats[ref]["tp"]
        lo, hi = stats["ci95"]["tp"]
        color = "#04766b" if lo > 0 else "#ac501e"
        y = 2 - i
        ax.errorbar(
            diff,
            y,
            xerr=[[diff - lo], [hi - diff]],
            fmt="o",
            color=color,
            ms=9,
            capsize=6,
            lw=2.5,
            capthick=2,
        )
        ax.text(
            36,
            y,
            f"{diff:+d}   [{lo:+.0f}, {hi:+.0f}]",
            va="center",
            color=color,
            fontsize=12,
            weight="bold",
        )
    fig.savefig(folder / "isic.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).resolve().parent / "results")
