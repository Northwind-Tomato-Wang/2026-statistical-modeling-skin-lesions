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
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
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
    if args.resnet_scores:
        with (args.resnet_scores / "predictions.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        ids_and_labels = [(row["id"], int(row["label"])) for row in rows]
        if ids_and_labels != [(samples[i].id, labels[i]) for i in test]:
            raise ValueError("ResNet predictions do not match ISIC test IDs and labels")
        if (args.resnet_scores / "split.csv").read_bytes() != (output / "split.csv").read_bytes():
            raise ValueError("ResNet and fusion train/test manifests differ")
        scores["ResNet50"] = np.array([float(row["ResNet50"]) for row in rows])
    joblib.dump(forest, output / "forest.joblib", compress=3)
    write_json(
        output / "encoder.json",
        {name: str(features[name]) for name in ("model", "revision", "precision")},
    )
    return write_binary(args, samples, train, test, labels, scores, output, calibration)


def evaluate_sd(args, samples, classes, features, output):
    labels = np.array([sample.label for sample in samples])
    visual = features["image"]
    reports = []
    for seed in args.seeds or [args.seed]:
        train, test = split_samples(samples, args.protocol, seed, args.shots)
        run = output / f"seed_{seed}"
        run.mkdir(exist_ok=True)
        save_split(args, samples, classes, train, test, run)
        c = args.c
        validation = []
        with threadpool_limits(limits=args.jobs):
            if args.select_c:
                fit, develop = train_test_split(
                    train,
                    test_size=max(len(classes), int(0.2 * len(train))),
                    random_state=seed,
                    stratify=labels[train],
                )
                if set(labels[fit]) != set(labels[develop]) or len(set(labels[fit])) != len(classes):
                    raise ValueError(
                        "Train-only C selection needs each class in both inner folds. Increase --shots."
                    )
                for candidate in sorted(set(args.select_c)):
                    trial = LogisticRegression(C=candidate, solver="lbfgs", max_iter=1000)
                    trial.fit(visual[fit], labels[fit])
                    validation.append(
                        {
                            "c": candidate,
                            "accuracy": float(trial.score(visual[develop], labels[develop])),
                        }
                    )
                c = max(validation, key=lambda row: row["accuracy"])["c"]
            classifier = LogisticRegression(C=c, solver="lbfgs", max_iter=1000)
            classifier.fit(visual[train], labels[train])
            probabilities = classifier.predict_proba(visual[test])
        k = min(5, len(classes))
        best = np.argsort(-probabilities, axis=1, kind="stable")[:, :k]
        ranking = classifier.classes_[best]
        target = labels[test]
        summary = {
            "seed": seed,
            "train": len(train),
            "test": len(test),
            "classes": len(classes),
            "c": c,
            "top1": float(np.mean(target == ranking[:, 0])),
            "top5": float(np.mean(np.any(target[:, None] == ranking, axis=1))),
            "macro_f1": f1_score(target, ranking[:, 0], average="macro", zero_division=0),
            "random_top1": 1 / len(classes),
            "random_top5": k / len(classes),
        }
        reports.append(summary)
        if validation:
            write_csv(
                run / "validation_split.csv",
                ["id", "partition"],
                [(samples[i].id, "fit") for i in fit] + [(samples[i].id, "validation") for i in develop],
            )
            write_json(run / "validation.json", validation)
        write_json(run / "metrics.json", summary)
        write_json(
            run / "per_class.json",
            classification_report(
                target,
                ranking[:, 0],
                labels=np.arange(len(classes)),
                target_names=classes,
                output_dict=True,
                zero_division=0,
            ),
        )
        write_csv(
            run / "predictions.csv",
            ["id", "true_class", "top1_score", *(f"rank_{j + 1}" for j in range(k))],
            (
                (
                    samples[i].id,
                    classes[labels[i]],
                    probabilities[j, best[j, 0]],
                    *(classes[label] for label in ranking[j]),
                )
                for j, i in enumerate(test)
            ),
        )
    metrics = {
        "protocol": args.protocol,
        "shots": args.shots if args.protocol == "few-shot" else None,
        "encoder": {name: str(features[name]) for name in ("model", "revision", "precision")},
        "runs": reports,
    }
    for key in ("top1", "top5", "macro_f1"):
        values = [report[key] for report in reports]
        metrics[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    write_json(output / "metrics.json", metrics)
    fig, axis = plt.subplots(figsize=(6, 4))
    ticks = np.arange(2)
    axis.bar(
        ticks - 0.18,
        [reports[0]["random_top1"], reports[0]["random_top5"]],
        width=0.36,
        label="Uniform random",
    )
    axis.bar(
        ticks + 0.18,
        [metrics[key]["mean"] for key in ("top1", "top5")],
        width=0.36,
        yerr=[metrics[key]["std"] for key in ("top1", "top5")],
        label="Frozen encoder + logistic regression",
    )
    axis.set(xticks=ticks, xticklabels=["Top-1", "Top-5"], ylim=(0, 1), ylabel="Accuracy")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "topk.png", dpi=150)
    plt.close(fig)
    return metrics
