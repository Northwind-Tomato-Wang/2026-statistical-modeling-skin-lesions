"""仅依赖 Python 标准库。用随包的分折记录和逐次实验表复算报告主表。"""

import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "results"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_isic():
    print("ISIC          平均 AP    误报率     检出数")
    for tag, size in [("seven", 7), ("nine", 9)]:
        folds = load(f"isic-{tag}-folds")
        ref = load(f"isic-{tag}")
        require([r["fold"] for r in folds] == [1, 2, 3, 4, 5], tag)
        for mode in ("table", "text"):
            key = mode + "_number"
            metrics = [r["models"][key] for r in folds]
            require(all(r["validation_fpr"][key] <= 0.05 for r in folds), "验证误报率超出目标")
            tp, fp, tn, fn = [sum(m[k] for m in metrics) for k in ("tp", "fp", "tn", "fn")]
            ap = mean(m["pr_auc_average_precision"] for m in metrics)
            require((tp + fn, fp + tn) == (ref["positives"], ref["negatives"]), "折间合计错误")
            require(tp == ref[mode]["tp"] and fp == ref[mode]["fp"], "预测计数不一致")
            print(f"{size} {mode:10} {ap:.5f}    {fp / (fp + tn):.3%}    {tp}/{tp + fn}")

    for tag in ("seven", "nine", "nine-vs-seven"):
        pairs = load("paired-" + tag)
        summary = load("isic-" + tag)
        key = "reference_text" if tag == "nine-vs-seven" else "table"
        require(sum(pairs.values()) == summary["positives"], tag)
        require(pairs["both"] + pairs["baseline_only"] == summary[key]["tp"], tag)
        require(pairs["both"] + pairs["text_only"] == summary["text"]["tp"], tag)
        gain, lost = pairs["text_only"], pairs["baseline_only"]
        require(gain - lost == summary["text_minus_" + key]["tp"], tag)
        print(f"{tag}: {gain} - {lost} = {gain - lost}，患者重采样区间 {summary['ci95']['tp']}")


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check_sd():
    print("\nSD-198         Top-1 (%)    每类训练上限从左到右为 5、10、15、20、30、全部")
    scores = rows("scores.csv")
    means = rows("means.csv")
    require(len(scores) == 99 and len(means) == 33, "实验记录不完整")
    for name in ("imagenet", "pubmed", "dino", "isic", "frozen", "layer4", "full"):
        tuned = name in ("frozen", "layer4", "full")
        output = []
        for cap in ("5", "10", "15", "20", "30", "all"):
            if tuned and cap not in ("5", "20", "all"):
                output.append("     -")
                continue
            runs = [r for r in scores if r["model"] == name and r["cap"] == cap]
            require(sorted(int(r["seed"]) for r in runs) == [42, 43, 44], f"{name} {cap} 的划分错误")
            (ref,) = [r for r in means if r["model"] == name and r["cap"] == cap]
            for k in ("top1", "top5"):
                value = mean(float(r[k]) for r in runs)
                require(isclose(value, float(ref[k]), abs_tol=1e-9), f"{name} {cap} {k} 均值不一致")
            output.append(f"{100 * float(ref['top1']):6.2f}")
        print(f"{name:10}", *output)


if __name__ == "__main__":
    check_isic()
    check_sd()
