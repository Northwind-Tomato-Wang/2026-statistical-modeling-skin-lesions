"""从逐折计数和逐次命中记录复算主表。仅需 Python 标准库。"""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_isic(root):
    counts = {}
    for size, name in [(7, "appearance"), (9, "extended")]:
        folder = root / f"isic-{name}-fpr5"
        summary = read(folder / "summary.json")
        folds = read(folder / "metrics.json")
        require([r["fold"] for r in folds] == list(range(1, 6)), name)
        for mode in ("table", "text"):
            key = mode + "_number"
            require(all(r["validation_fpr"][key] <= 0.05 for r in folds), "验证误报率")
            metrics = [r["models"][key] for r in folds]
            tp, fp, tn, fn = [sum(m[k] for m in metrics) for k in ("tp", "fp", "tn", "fn")]
            require((tp + fn, fp + tn) == (393, 400552), "样本总数")
            require((tp, fp) == (summary[mode]["tp"], summary[mode]["fp"]), "预测计数")
            ap = mean(m["pr_auc_average_precision"] for m in metrics)
            counts[size, mode] = tp
            print(f"{size} {mode:6} AP {ap:.5f}   FPR {fp / (fp + tn):.3%}   {tp}/393")
        for ref in ["table", "text"] if size == 9 else ["table"]:
            pairs = read(folder / f"paired_{ref}.json")
            report = summary if ref == "table" else read(folder / "vs_reference.json")
            before = counts[size if ref == "table" else 7, ref]
            require(
                sum(pairs.values()) == 393 and pairs["both"] + pairs["baseline_only"] == before,
                "配对基线",
            )
            require(pairs["both"] + pairs["text_only"] == counts[size, "text"], "配对结果")
            print(
                f"{size} text vs {ref}   净增 {pairs['text_only'] - pairs['baseline_only']}   已保存区间 {report['ci95']['tp']}"
            )


def check_sd(folder):
    total = {}
    for row in rows(folder / "clean_scores.csv"):
        seed, cap, model = row["seed"], row["cap"], row["model"]
        n = int(row["test"])
        require(n == (1316 if seed == "42" else 1317), "去重测试数")
        h, h5 = int(row["hits"]), int(row["hits5"])
        require(0 <= h <= h5 <= n and (seed, cap, model) not in total, "命中或重复记录")
        total[seed, cap, model] = h, h5, n
    expected = {"sd-baseline": 54, "transfer": 153, "projection": 63, "final": 45}
    require(len(total) == expected[folder.name], "实验记录数量有误")
    means = rows(folder / "clean_means.csv")
    require(
        {(r["cap"], r["model"]) for r in means} == {(c, m) for _, c, m in total}, "均值表不完整"
    )
    for row in means:
        m, c = row["model"], row["cap"]
        samples = [total[str(seed), c, m] for seed in (42, 43, 44)]
        for i, k in enumerate(["top1", "top5"]):
            v = mean(s[i] / s[2] for s in samples)
            require(isclose(v, float(row[k]), abs_tol=1e-12), f"{m} {c} {k}")
        if c == "all":
            print(f"{m:22} Top-1 {float(row['top1']):.2%}   Top-5 {float(row['top5']):.2%}")
    changes = rows(folder / "changes.csv")
    for row in changes:
        key = row["seed"], row["cap"]
        h, _, n = total[key + (row["after"],)]
        diff = h - total[key + (row["before"],)][0]
        require(diff == int(row["net"]) == int(row["gain"]) - int(row["loss"]), "配对净增错误")
        require(isclose(100 * diff / n, float(row["delta_pp"]), abs_tol=1e-10), "百分点错误")
    if folder.name in ("transfer", "final"):
        net = [
            int(r["net"]) for r in changes if r["before"] == "dino" and r["after"] == "fusion_text"
        ]
        require(len(net) == 9, "缺少九组配对")
        print("相对 DINOv2 提升", sum(x > 0 for x in net), "/ 9")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    parser.add_argument("--final-only", action="store_true")
    args = parser.parse_args()
    if args.final_only:
        check_sd(args.results / "final")
        return
    check_isic(args.results)
    shared = {}
    for stage in ("sd-baseline", "projection", "transfer"):
        print(stage)
        for key, counts in check_sd(args.results / stage).items():
            require(shared.setdefault(key, counts) == counts, "基线不一致")


if __name__ == "__main__":
    main()
