"""Run the additional ISIC and SD-198 experiments using the existing feature caches."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .data import isic_samples, sd_samples, split_samples
from .encoding import read_features
from .evaluation import binary_metrics, write_csv, write_json, youden_threshold


def stability(root, runs, out):
    samples, _ = isic_samples(root / "isic-2024-challenge")
    _, test = split_samples(samples, "patient", 42)
    data = np.genfromtxt(
        runs / "isic-full-ablation-cuda/predictions.csv",
        delimiter=",",
        skip_header=1,
        dtype=None,
        encoding="utf-8",
    )
    assert list(data["f0"]) == [samples[i].id for i in test]
    y = data["f1"]
    _, groups = np.unique([samples[i].group for i in test], return_inverse=True)
    count = np.max(groups) + 1
    rng = np.random.default_rng(42)
    ordered = []
    for scores in (data["f2"], data["f3"]):
        order = np.argsort(-scores, kind="stable")
        boundaries = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
        ordered.append((groups[order], y[order], boundaries))

    def ap(group_weights, trial):
        g, labels, boundaries = trial
        weights = group_weights[g]
        tp = np.cumsum(weights * labels)[boundaries]
        total = np.cumsum(weights)[boundaries]
        precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total > 0)
        return float(np.diff(tp, prepend=0) @ precision / tp[-1])

    point = [ap(np.ones(count), trial) for trial in ordered]
    deltas = []
    for _ in range(2000):
        weights = np.bincount(rng.integers(count, size=count), minlength=count)
        if weights[groups[y == 1]].sum():
            deltas.append(ap(weights, ordered[1]) - ap(weights, ordered[0]))
    write_json(
        out / "metrics.json",
        {
            "patients": int(count),
            "positives": int(y.sum()),
            "resamples": len(deltas),
            "image_ap": point[0],
            "fusion_ap": point[1],
            "delta": point[1] - point[0],
            "percentile_95_interval": np.quantile(deltas, [0.025, 0.975]).tolist(),
        },
    )


def transfer(root, runs, out):
    source, _ = isic_samples(root / "isic-2024-challenge")
    train, _ = split_samples(source, "patient", 42)
    cache = read_features(runs / "isic.npz", source)
    source_y = np.array([s.label for s in source])[train]
    image, text = cache["image"][train], cache["text"][train]
    directions = {}
    for name, inputs in [("ISIC image", image), ("ISIC image+text", np.c_[image, text])]:
        classifier = LogisticRegression(C=1, class_weight="balanced", max_iter=1000, tol=1e-7)
        classifier.fit(inputs, source_y)
        directions[name] = classifier.coef_[0, : image.shape[1]]
    del cache, image, text, inputs
    target, _ = sd_samples(root / "sd-198")
    x = read_features(runs / "sd198.npz", target)["image"]
    y = np.array([s.label for s in target])
    rows, manifests = [], []
    for seed in (42, 43, 44):
        pool, test = split_samples(target, "stratified", seed)
        rng = np.random.default_rng(seed)
        by_class = [rng.permutation(pool[y[pool] == label]) for label in np.unique(y)]
        for budget in (5, 10, 15, 20, 30):
            fit = np.concatenate([group[:budget] for group in by_class])
            counts = [min(len(group), budget) for group in by_class]
            variants = {"Frozen image": x}
            for name, direction in directions.items():
                score = x @ direction
                variants[name] = np.c_[x, 0.1 * (score - score[fit].mean()) / score[fit].std()]
            for name, values in variants.items():
                classifier = LogisticRegression(C=100, max_iter=1000).fit(values[fit], y[fit])
                ranking = classifier.classes_[
                    np.argsort(-classifier.predict_proba(values[test]), axis=1)[:, :5]
                ]
                rows.append(
                    {
                        "seed": seed,
                        "cap": budget,
                        "train": len(fit),
                        "test": len(test),
                        "classes_at_cap": sum(n == budget for n in counts),
                        "minimum": min(counts),
                        "variant": name,
                        "top1": float(np.mean(ranking[:, 0] == y[test])),
                        "top5": float(np.mean(np.any(ranking == y[test, None], axis=1))),
                    }
                )
            manifests.extend((seed, budget, target[i].id, "train") for i in fit)
            manifests.extend((seed, budget, target[i].id, "test") for i in test)
        print(f"Completed SD-198 seed {seed}", flush=True)
    write_json(out / "metrics.json", rows)
    write_csv(out / "split.csv", ["seed", "cap", "id", "partition"], manifests)


def forest(root, runs, out):
    samples, _ = isic_samples(root / "isic-2024-challenge")
    cache = read_features(runs / "isic.npz", samples)
    x = np.c_[cache["image"], cache["text"]]
    del cache
    y = np.array([s.label for s in samples])
    pool, test = split_samples(samples, "patient", 42)
    train, val = split_samples([samples[i] for i in pool], "patient", 43)
    train, val = pool[train], pool[val]
    positive, negative = train[y[train] == 1], train[y[train] == 0]
    results = {}
    for ratio in (None, 30, 10):
        fit = (
            train
            if ratio is None
            else np.r_[
                positive,
                np.random.default_rng(42).choice(
                    negative, size=min(len(negative), len(positive) * ratio), replace=False
                ),
            ]
        )
        model = RandomForestClassifier(
            n_estimators=100, class_weight="balanced", n_jobs=8, random_state=42
        )
        model.fit(x[fit], y[fit])
        threshold = youden_threshold(y[val], model.predict_proba(x[val])[:, 1])
        scores = model.predict_proba(x[test])[:, 1]
        results[str(ratio)] = {"fit_samples": len(fit), **binary_metrics(y[test], scores, threshold)}
        print(f"Completed RF ratio {ratio}", flush=True)
    write_json(out / "metrics.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["stability", "transfer", "forest"])
    parser.add_argument("--root", type=Path, default=Path(".."))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    output = args.runs / f"supplement-{args.experiment}"
    output.mkdir()
    experiment = {"stability": stability, "transfer": transfer, "forest": forest}[args.experiment]
    with threadpool_limits(limits=4):
        experiment(args.root, args.runs, output)


if __name__ == "__main__":
    main()
