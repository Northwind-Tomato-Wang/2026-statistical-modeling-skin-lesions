import argparse
import json
from pathlib import Path

import matplotlib.pyplot as p
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


def main():
    f, a = None, None
    parser = argparse.ArgumentParser(description="根据分折记录绘制汇报用图")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    r, o = args.input, args.output
    o.mkdir(parents=True, exist_ok=True)
    pairs = (
        pd.read_csv(r / "transfer/changes.csv")
        .query("before=='dino' and after=='fusion_text' and cap=='all'")
        .sort_values("seed")
    )
    q = pd.read_csv(r / "transfer/clean_scores.csv")
    g = q.pivot(index=["cap", "seed"], columns="model", values="top1") * 100
    v = g.groupby(level=0).mean().loc[["5", "20", "all"]]
    v["paired"] = (
        pd.read_csv(r / "projection/clean_means.csv").query("model=='paired'").set_index("cap").top1
        * 100
    )
    v.to_csv(o / "绘图数据.csv")
    p.rcParams.update({"font.family": "Microsoft YaHei", "svg.fonttype": "path"})
    N = "#143451"
    B = "#3465AE"
    T = "#00796F"
    M = "#536E85"
    O = "#B74F22"
    L = "#D6E3EB"

    def start(w, h):
        nonlocal f, a
        f = p.figure(figsize=(w / 100, h / 100))
        a = f.add_axes([0, 0, 1, 1])
        a.set(xlim=(0, w), ylim=(h, 0))
        a.axis("off")

    def save(s):
        for ext in ["svg", "png"]:
            f.savefig(o / (s + "." + ext), dpi=210, transparent=True)

        p.close(f)

    def t(x, y, s, c=N, z=16, align="center", b=True):
        a.text(
            x, y, s, ha=align, va="center", color=c, fontsize=z, weight="bold" if b else "normal"
        )

    def l(x, y, u, w, c=L, lw=1.5):
        a.plot([x, u], [y, w], color=c, lw=lw, solid_capstyle="round")

    def ar(x, y, u, w, c=M, d=False):
        a.annotate(
            "",
            (u, w),
            (x, y),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 1.8,
                "color": c,
                "mutation_scale": 16,
                "linestyle": "--" if d else "-",
            },
        )

    def box(x, y, w, s, h="", c=B, d=False):
        a.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - 40),
                w,
                80,
                boxstyle="round,pad=0,rounding_size=9",
                fc=c if d else c + "0E",
                ec=c,
                lw=1.3,
            )
        )
        t(x, y - 14 if h else y, s, "white" if d else c, 15)
        if h:
            t(x, y + 16, h, "white" if d else N, 13, b=False)

    def fail():
        t(16, 30, "在 ISIC 上学习图像与文本的对应关系", N, 17, "left")
        box(105, 118, 182, "图像向量", "PubMedCLIP")
        box(370, 118, 206, "岭回归", "学习线性映射", O, True)
        box(635, 118, 184, "监督目标", "七字段文本向量", T)
        ar(196, 118, 266, 118)
        ar(543, 118, 474, 118, T)
        l(16, 203, 726, 203)
        t(16, 246, "在 SD-198 上拼接原图特征与预测特征", N, 17, "left")
        box(105, 385, 182, "图像向量", "512 维")
        box(370, 327, 206, "原图特征", "512 维")
        box(370, 445, 206, "预测文本特征", "沿用 ISIC 映射", O)
        box(635, 385, 184, "拼接后分类", "1,024 维输入", N, True)
        for y in (327, 445):
            l(230, 385, 230, y, M)
            ar(230, y, 267, y)
            l(473, y, 508, y, M)
            l(508, y, 508, 385, M)
        l(196, 385, 230, 385, M)
        ar(508, 385, 543, 385)

    def compare():
        t(18, 30, "SD-198 三次划分的平均 Top-1 准确率", N, 17, "left")
        for x, c, s in [(32, B, "只用图像特征"), (360, O, "拼接预测文本特征")]:
            l(x, 86, x + 27, 86, c, 7)
            t(x + 44, 86, s, c, 15, "left")
        for y in range(0, 51, 10):
            l(72, 437 - 5.65 * y, 722, 437 - 5.65 * y)
            t(60, 437 - 5.65 * y, str(y) + "%", M, 12, "right", False)
        for i, k in enumerate(["每类 5 张", "每类至多 20 张", "全部训练图"]):
            x = 184 + 211 * i
            t(x, 472, k, N, 14)
            for j, (m, c) in enumerate([("clip", B), ("paired", O)]):
                u = x - 44 + j * 88
                y = v.iloc[i][m]
                a.bar(u, -5.65 * y, bottom=437, width=76, color=c, zorder=3)
                t(u, 416 - 5.65 * y, f"{y:.2f}%", c, 13)

    for i, (fun, s) in enumerate([(fail, "02A_预测文本特征"), (compare, "02B_拼接效果")]):
        start(740, 520)
        fun()
        save(s)
    start(1600, 690)
    t(22, 38, "第一步    在 ISIC 上用七字段描述训练视觉适配器", N, 21, "left")
    t(1576, 38, "256,607 对图片与描述", M, 16, "right", False)
    for x, w, s, h, c in [
        (105, 170, "病灶图片", "ISIC 2024", N),
        (365, 225, "PubMedCLIP", "冻结图像编码器", B),
        (670, 246, "训练残差适配器", "512 → 128 → 512", T),
        (965, 204, "线性预测头", "预测文本向量", T),
        (1210, 176, "均方误差", "比较两个向量", N),
        (1465, 217, "七字段描述", "CLIP 文本编码", B),
    ]:
        box(x, 162, w, s, h, c, x == 670)
    for x, u in [(190, 252), (477, 547), (793, 863), (1067, 1122), (1356, 1298)]:
        ar(x, 162, u, 162)
    l(20, 309, 513, 309)
    l(827, 309, 1574, 309)
    ar(670, 203, 670, 417, T, True)
    t(690, 308, "迁移参数", T, 15, "left")
    t(22, 354, "第二步    在 SD-198 上只输入图片", N, 21, "left")
    box(105, 536, 170, "皮肤病照片", "SD-198", N)
    box(365, 458, 225, "PubMedCLIP", "512 维图像特征")
    box(670, 458, 246, "冻结残差适配器", "保留原图特征并修正", T, True)
    box(365, 612, 225, "DINOv2", "768 维图像特征", M)
    for y in [458, 612]:
        l(220, 536, 220, y, M)
        ar(220, y, 252, y)
        box(965, y, 204, "198 类分类器", "分数标准化", B if y == 458 else M)
        l(1067, y, 1205, y, M)
        ar(1205, y, 1205, 536 + (-40 if y == 458 else 40))
    l(190, 536, 220, 536, M)
    ar(477, 458, 547, 458)
    ar(793, 458, 863, 458)
    ar(477, 612, 863, 612)
    t(1137, 433, "权重 1/3", B, 14)
    t(1137, 638, "权重 2/3", M, 14)
    box(1205, 536, 182, "加权求和", "逐类融合", T)
    ar(1296, 536, 1357, 536)
    box(1465, 536, 216, "预测病种", "选得分最高的病种", N, True)
    save("03_最终模型架构")

    def heat():
        t(10, 28, "最终模型相对 DINOv2 的提升（百分点）", N, 17, "left")
        for j in range(3):
            t(257 + j * 149, 90, f"划分 {j + 1}", M, 14)
        for i, k in enumerate(v.index):
            y = 152 + i * 84
            t(10, y, ["每类 5 张", "每类至多 20 张", "全部训练图"][i], N, 14, "left")
            for j, d in enumerate((g.fusion_text - g.dino).loc[k]):
                x = 257 + j * 149
                a.bar(
                    x,
                    78,
                    bottom=y - 39,
                    width=143,
                    color=T,
                    alpha=np.clip(0.12 + 0.88 * (d - 1.8) / 2.8, 0.1, 1),
                )
                t(x, y, f"+{d:.2f}", N if d < 3 else "white", 17)

    start(680, 400)
    heat()
    save("04_九组对比")

    def left():
        t(15, 32, "Top-1 准确率增量（百分点）", N, 19, "left")

        x = [94, 258, 426, 590]
        b, c, d = v.loc["all", ["dino", "fusion", "fusion_text"]]
        t(15, 83, f"全量训练时，准确率从 {b:.2f}% 升至 {d:.2f}%", T, 17, "left")
        y = lambda a: 366 - (a - b) * 80
        for j, (lo, hi, color, txt) in enumerate(
            [
                (b, b, M, "基准 0"),
                (b, c, B, f"+{c - b:.2f}"),
                (c, d, T, f"+{d - c:.2f}"),
                (b, d, T, f"+{d - b:.2f}"),
            ]
        ):
            a.bar(x[j], y(lo) - y(hi), bottom=y(hi), width=111, color=color)
            t(x[j], y(hi) - 23, txt, color, 18)
            if j < 3:
                l(x[j] + 56, y(hi), x[j + 1] - 56, y(hi), M, 1.3)
        for u, txt in zip(x, ["DINOv2", "双模型融合", "文本监督", "最终模型"]):
            t(u, 398, txt, N, 15)
        l(16, 366, 664, 366, M, 1)
        t(14, 443, "以 DINOv2 为基准，增量按三次划分的未舍入均值计算", M, 12, "left", False)

    def right():
        t(14, 32, "与 DINOv2 逐图比较", N, 19, "left")
        t(14, 83, f"全量训练时，平均每次多判对 {pairs.net.mean():.1f} 张", T, 17, "left")
        for x, s, c in [(179, "改错", O), (405, "改对", T), (618, "净增", N)]:
            t(x, 153, s + "（张）", c, 15)
        for j, (bad, good) in enumerate(zip(pairs.loss, pairs.gain)):
            y = 215 + j * 77
            t(12, y, f"划分 {j + 1}", N, 15, "left")
            for n, c in [(-bad, O), (good, T)]:
                a.barh(y, n * 3.5, left=268, height=51, color=c)
                t(268 + n * 1.75, y, str(abs(n)), "white", 17)
            t(618, y, f"+{good - bad}", T, 19)
        l(268, 178, 268, 404, N, 1)
        t(14, 443, "每次测试 1,316 或 1,317 张图，按第一预测类别判断对错", M, 12, "left", False)

    for fun, s in [(left, "A1_准确率增量瀑布图"), (right, "A2_逐图纠错对比")]:
        start(680, 465)
        fun()
        save(s)

    def read(name):
        return json.loads((r / name).read_text(encoding="utf-8-sig"))

    def chart(name, title, labels, series, ylabel):
        fig, ax = p.subplots(figsize=(9.8, 4.8))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color=L)
        ax.set_axisbelow(True)
        for label, y, c in series:
            ax.plot(range(len(labels)), y, "o-", label=label, color=c, lw=2.4)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=16, color=N)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(o / (name + ".png"), dpi=180)
        p.close(fig)

    curve = pd.read_csv(r / "sd-baseline/clean_means.csv").pivot(
        index="cap", columns="model", values="top1"
    )
    caps = ["5", "10", "15", "20", "30", "all"]
    chart(
        "05_训练量",
        "SD-198 的训练样本量与分类准确率",
        caps[:-1] + ["全部"],
        [
            (name, 100 * curve.loc[caps, k], color)
            for name, k, color in [
                ("PubMedCLIP", "clip", B),
                ("DINOv2", "dino", M),
                ("双模型融合", "fusion", T),
            ]
        ],
        "Top-1 (%)",
    )
    loss = read("adapters/losses.json")
    chart(
        "06_适配器损失",
        "ISIC 文本特征预测的训练误差",
        list(range(1, 7)),
        [("图文配对", loss["text"], T), ("打乱配对", loss["text_shuffle"], O)],
        "均方误差",
    )
    fig, ax = p.subplots(figsize=(9, 4.5))
    labels = ["原始融合", "随机适配器", "良恶性", "视觉属性", "联合监督", "文本监督"]
    keys = [
        "fusion",
        "fusion_random",
        "fusion_binary",
        "fusion_attributes",
        "fusion_joint",
        "fusion_text",
    ]
    z = v.loc["all", keys]
    ax.scatter(z, labels, c=[M, M, B, B, B, T], s=95)
    for j, x in enumerate(z):
        ax.annotate(f"{x:.2f}%", (x, j), xytext=(10, -4), textcoords="offset points")
    ax.set_xlim(z.min() - 0.12, z.max() + 0.23)
    ax.margins(y=0.15)
    ax.set_xlabel("全量训练 Top-1 (%)")
    ax.set_title("融合模型在不同监督方式下的表现")
    fig.tight_layout()
    fig.savefig(o / "07_消融.png", dpi=180)
    p.close(fig)
    fig, ax = p.subplots(1, 2, figsize=(11, 4.6))
    for k, mode, color, offset in [("table", "表格", B, -0.18), ("text", "文本", T, 0.18)]:
        folds = [
            read("isic-" + tag + "/metrics.json") for tag in ["appearance-fpr5", "extended-fpr5"]
        ]
        for i, values in enumerate(
            [
                [sum(row["models"][k + "_number"]["tp"] for row in group) for group in folds],
                [
                    np.mean(
                        [row["models"][k + "_number"]["pr_auc_average_precision"] for row in group]
                    )
                    for group in folds
                ],
            ]
        ):
            bars = ax[i].bar(np.arange(2) + offset, values, width=0.34, color=color, label=mode)
            ax[i].bar_label(bars, fmt="%d" if i == 0 else "%.5f", padding=3)
            ax[i].set_xticks([0, 1], ["七字段", "九字段"])
            ax[i].margins(y=0.2)
    for a, title in zip(ax, ["检出恶性图片数（共 393 张）", "五折平均 AP"]):
        a.set_title(title)
        a.spines[["right", "top"]].set_visible(False)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(o / "08_字段比较.png", dpi=180)
    p.close(fig)
    fig, ax = p.subplots(figsize=(10, 4.6))
    for j, (folder, name, key) in enumerate(
        [
            ("appearance", "七字段文本与表格", "table"),
            ("extended", "九字段文本与表格", "table"),
            ("extended", "九字段与七字段文本", "reference_text"),
        ]
    ):
        data = read(
            "isic-"
            + folder
            + "-fpr5/"
            + ("summary.json" if key == "table" else "vs_reference.json")
        )
        x = data["text_minus_" + key]["tp"]
        lo, hi = data["ci95"]["tp"]
        ax.errorbar(x, name, xerr=[[x - lo], [hi - x]], fmt="o", capsize=6, color=T)
        ax.annotate(
            f"{x:+d}  [{lo:g}, {hi:g}]", (hi, j), xytext=(10, -4), textcoords="offset points"
        )
    ax.set_xlim(-13, 49)
    ax.set_ylim(-0.5, 2.5)
    ax.axvline(0, color=M, ls="--")
    ax.set_title("净增检出数与患者配对 95% 置信区间（张）")
    fig.tight_layout()
    fig.savefig(o / "09_检出区间.png", dpi=180)
    p.close(fig)


if __name__ == "__main__":
    main()
