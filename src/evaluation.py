import csv
import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .data import split_samples


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def save_split(args, samples, classes, train, test, output, validation=()):
    folds = {i: "train" for i in train}
    folds.update({i: "test" for i in test})
    folds.update({i: "validation" for i in validation})
    write_csv(
        output / "split.csv",
        ["id", "label", "class", "partition"],
        ((s.id, s.label, classes[s.label], folds[i]) for i, s in enumerate(samples)),
    )
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["versions"] = {
        "python": sys.version.split()[0],
        **{
            package: version(package)
            for package in ("torch", "torchvision", "transformers", "numpy", "scikit-learn")
        },
    }
    write_json(output / "config.json", config)


def label_predictions(scores, threshold):
    return (scores >= threshold).astype(int)


def binary_metrics(labels, scores, threshold):
    predictions = label_predictions(scores, threshold)
    tn, fp, fn, tp = (
        int(value) for value in confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    )
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "pr_auc_average_precision": average_precision_score(labels, scores),
        "accuracy": float(np.mean(predictions == labels)),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "f1": f1_score(labels, predictions, zero_division=0),
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def write_binary(args, samples, train, test, labels, scores, output, calibration=None):
    prevalence = float(labels[test].mean())
    metrics = {
        "train": len(train),
        "test": len(test),
        "test_positive_rate": prevalence,
        "train_positives": int(labels[train].sum()),
        "test_positives": int(labels[test].sum()),
        "models": {},
    }
    if calibration:
        thresholds = calibration["thresholds"]
        metrics["calibration"] = calibration
    else:
        thresholds = dict.fromkeys(scores, args.threshold)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].axhline(prevalence, linestyle="--", color="gray", label="Prevalence")
    confusion, matrices = plt.subplots(1, len(scores), figsize=(4 * len(scores), 4), squeeze=False)
    for axis, (name, values) in zip(matrices[0], scores.items()):
        result = binary_metrics(labels[test], values, thresholds[name])
        metrics["models"][name] = result
        fpr, tpr, _ = roc_curve(labels[test], values)
        precision, recall, _ = precision_recall_curve(labels[test], values)
        axes[0].plot(fpr, tpr, label=f"{name} ({result['roc_auc']:.4f})")
        axes[1].step(
            recall[::-1],
            precision[::-1],
            where="post",
            label=f"{name} ({result['pr_auc_average_precision']:.4f})",
        )
        array = [[result["tn"], result["fp"]], [result["fn"], result["tp"]]]
        ConfusionMatrixDisplay(np.array(array), display_labels=["Benign", "Malignant"]).plot(
            ax=axis, colorbar=False, values_format="d"
        )
        axis.set_title(name)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    for axis in axes:
        axis.legend()
    for figure, filename in [(fig, "roc_pr.png"), (confusion, "confusion.png")]:
        figure.tight_layout()
        figure.savefig(output / filename, dpi=150)
        plt.close(figure)
    figure, axis = plt.subplots(figsize=(10, 4))
    keys = ["sensitivity", "specificity", "f1", "pr_auc_average_precision"]
    x = np.arange(len(keys))
    width = 0.8 / len(scores)
    for i, (name, result) in enumerate(metrics["models"].items()):
        axis.bar(
            x + (i - (len(scores) - 1) / 2) * width,
            [result[key] for key in keys],
            width=width,
            label=name,
        )
    axis.set(
        xticks=x, xticklabels=["Sensitivity", "Specificity", "F1", "Average precision"], ylim=(0, 1)
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "model_comparison.png", dpi=150)
    plt.close(figure)
    write_csv(
        output / "predictions.csv",
        ["id", "label", *scores],
        ((samples[i].id, labels[i], *values) for i, values in zip(test, zip(*scores.values()))),
    )
    write_json(output / "metrics.json", metrics)
    return metrics


def youden_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    # Exclude sklearn's infinite threshold, which assigns every example to the negative class.
    return float(thresholds[1 + np.argmax((tpr - fpr)[1:])])


def evaluate_isic(args, samples, classes, features, output):
    labels = np.array([sample.label for sample in samples])
    train, test = split_samples(samples, args.protocol, args.seed)
    validation = np.array([], dtype=np.intp)
    if args.calibrate_threshold:
        fit, dev = split_samples([samples[i] for i in train], args.protocol, args.seed + 1)
        train, validation = train[fit], train[dev]
    save_split(args, samples, classes, train, test, output, validation)
    visual = features["image"]
    fused = np.concatenate((visual, features["text"]), axis=1)
    evaluated = np.r_[test, validation]
    zero = softmax(visual[evaluated] @ features["zero_prompts"].T * features["zero_scale"], axis=1)
    scores = {"PubMedCLIP zero-shot": zero[:, 1]}
    forest = RandomForestClassifier(
        n_estimators=args.trees, class_weight="balanced", random_state=args.seed, n_jobs=args.jobs
    )
    linear = LogisticRegression(C=args.c, max_iter=1000, class_weight="balanced")
    with threadpool_limits(limits=args.jobs):
        print("Fitting ISIC logistic regression", flush=True)
        linear.fit(fused[train], labels[train])
        scores["Fusion logistic regression"] = linear.predict_proba(fused[evaluated])[:, 1]
        print("Fitting ISIC random forest", flush=True)
        forest.fit(fused[train], labels[train])
        scores["Fusion random forest"] = forest.predict_proba(fused[evaluated])[:, 1]
    calibration = None
    if len(validation):
        calibration = {
            "method": "maximize Youden J on validation",
            "samples": len(validation),
            "positives": int(labels[validation].sum()),
            "thresholds": {
                name: youden_threshold(labels[validation], values[len(test) :])
                for name, values in scores.items()
            },
        }
        write_csv(
            output / "validation_predictions.csv",
            ["id", "label", *scores],
            (
                (samples[i].id, labels[i], *values)
                for i, values in zip(validation, zip(*(v[len(test) :] for v in scores.values())))
            ),
        )
        scores = {name: values[: len(test)] for name, values in scores.items()}
    joblib.dump(forest, output / "forest.joblib", compress=3)
    write_json(
        output / "encoder.json",
        {name: str(features[name]) for name in ("model", "revision", "precision")},
    )
    return write_binary(args, samples, train, test, labels, scores, output, calibration)
