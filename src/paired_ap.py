"""Compute paired patient bootstrap intervals for held-out fold predictions."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .evaluation import write_json


def ordered_scores(labels, patients, scores):
    order = np.argsort(-scores, kind="stable")
    boundaries = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    return patients[order], labels[order], boundaries


def weighted_ap(patient_weights, ordered):
    group, label, boundaries = ordered
    weights = patient_weights[group]
    positives = np.cumsum(weights * label)[boundaries]
    total = np.cumsum(weights)[boundaries]
    precision = np.divide(
        positives, total, out=np.zeros_like(positives, dtype=float), where=total > 0
    )
    return np.sum(np.diff(positives, prepend=0) * precision) / positives[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    with (args.data / "train-metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        patient = {r["isic_id"]: r["patient_id"] for r in csv.DictReader(file)}
    folds = []
    held_out = set()
    for fold in range(1, 6):
        with (args.run / f"fold-{fold}.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        reference = rows
        if args.baseline_run:
            with (args.baseline_run / f"fold-{fold}.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                reference = list(csv.DictReader(file))
            if [(r["id"], r["label"]) for r in rows] != [(r["id"], r["label"]) for r in reference]:
                raise ValueError("Baseline and candidate test IDs or labels differ")
        groups, indices = np.unique([patient[row["id"]] for row in rows], return_inverse=True)
        if not held_out.isdisjoint(groups):
            raise ValueError("A patient appears in multiple test folds")
        held_out.update(groups)
        labels = np.array([int(row["label"]) for row in rows])
        scores = [
            ordered_scores(labels, indices, np.array([float(row[key]) for row in source]))
            for source, key in [(reference, args.baseline), (rows, args.candidate)]
        ]
        folds.append((len(groups), indices[labels == 1], scores))
    points = np.array([[weighted_ap(np.ones(n), s) for s in scores] for n, _, scores in folds])
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(2000):
        values = []
        for n, positives, (baseline, candidate) in folds:
            weights = np.bincount(rng.integers(n, size=n), minlength=n)
            while not weights[positives].sum():
                weights = np.bincount(rng.integers(n, size=n), minlength=n)
            values.append(weighted_ap(weights, candidate) - weighted_ap(weights, baseline))
        deltas.append(np.mean(values))
    write_json(
        args.output or args.run / "paired_ap.json",
        {
            "baseline": args.baseline,
            "candidate": args.candidate,
            "baseline_mean_ap": float(points[:, 0].mean()),
            "candidate_mean_ap": float(points[:, 1].mean()),
            "fold_deltas": (points[:, 1] - points[:, 0]).tolist(),
            "mean_delta": float((points[:, 1] - points[:, 0]).mean()),
            "bootstrap_95_interval": np.quantile(deltas, [0.025, 0.975]).tolist(),
            "resamples": len(deltas),
        },
    )


if __name__ == "__main__":
    main()
