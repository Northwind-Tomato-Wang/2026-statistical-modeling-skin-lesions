"""Verify the held-out predictions and compare validation-selected operating points."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .evaluation import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=Path("runs/isic-appearance-fpr5"))
    parser.add_argument(
        "--reference", type=Path, help="Compare against the text model in another run"
    )
    parser.add_argument("--data", type=Path, default=Path("../isic-2024-challenge"))
    args = parser.parse_args()
    out = args.run
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    reference = (
        json.loads((args.reference / "metrics.json").read_text(encoding="utf-8"))
        if args.reference
        else None
    )
    if [row["fold"] for row in metrics] != list(range(1, 6)):
        raise ValueError("Five completed folds are required")
    with (args.data / "train-metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        patient = {row["isic_id"]: row["patient_id"] for row in csv.DictReader(file)}
    folds, seen = [], set()
    overlap = np.zeros((2, 2), dtype=int)
    for row in metrics:
        fold = row["fold"]
        test_ids = set()
        partitions = {name: set() for name in ("fit", "validation", "test")}
        with (out / f"split-{fold}.csv").open(encoding="utf-8", newline="") as file:
            for entry in csv.DictReader(file):
                if entry["partition"] == "test":
                    test_ids.add(entry["id"])
                partitions[entry["partition"]].add(patient[entry["id"]])
        fit, validation, test = (partitions[name] for name in ("fit", "validation", "test"))
        if fit & validation or fit & test or validation & test or seen & test:
            raise ValueError("Patient overlap in the manifests")
        seen.update(test)
        with (out / f"fold-{fold}.csv").open(encoding="utf-8", newline="") as file:
            samples = list(csv.DictReader(file))
        if len(samples) != len(test_ids) or {item["id"] for item in samples} != test_ids:
            raise ValueError("Test predictions do not match the split")
        groups, inverse = np.unique([patient[s["id"]] for s in samples], return_inverse=True)
        y = np.array([int(s["label"]) for s in samples], dtype=bool)
        columns = [y, ~y]
        first = (row, "table_number", samples)
        if reference:
            if (args.reference / f"split-{fold}.csv").read_bytes() != (
                out / f"split-{fold}.csv"
            ).read_bytes():
                raise ValueError("Reference uses different fit, validation or test partitions")
            with (args.reference / f"fold-{fold}.csv").open(encoding="utf-8", newline="") as file:
                ref_samples = list(csv.DictReader(file))
            if [(s["id"], s["label"]) for s in ref_samples] != [
                (s["id"], s["label"]) for s in samples
            ]:
                raise ValueError("Reference predictions do not match test IDs or labels")
            first = (reference[fold - 1], "text_number", ref_samples)
        for model_row, name, predictions in (first, (row, "text_number", samples)):
            info = model_row["models"][name]
            selected = np.array([float(s[name]) for s in predictions]) >= info["threshold"]
            tp, fp = selected & y, selected & ~y
            if (
                tp.sum() != info["tp"]
                or fp.sum() != info["fp"]
                or model_row["validation_fpr"][name] > 0.05
            ):
                raise ValueError("Operating point differs from the reported result")
            columns.extend([tp, fp])
        # 行代表对照组，列代表文本组。只在恶性图片中统计四种配对结果。
        np.add.at(overlap, (columns[2][y].astype(int), columns[4][y].astype(int)), 1)
        counts = np.zeros((len(groups), len(columns)), dtype=np.int64)
        np.add.at(counts, inverse, np.stack(columns, axis=1))
        folds.append(counts)

    write_json(
        out / ("paired_text.json" if reference else "paired_table.json"),
        {
            "both": int(overlap[1, 1]),
            "neither": int(overlap[0, 0]),
            "baseline_only": int(overlap[1, 0]),
            "text_only": int(overlap[0, 1]),
        },
    )
    actual = sum(matrix.sum(axis=0) for matrix in folds)
    if sum(actual[:2]) != 400945 or actual[0] != 393:
        raise ValueError("Unexpected size of the cross-validated cohort")
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        counts = sum(
            matrix[rng.integers(len(matrix), size=len(matrix))].sum(axis=0) for matrix in folds
        )
        pos, neg, table_tp, table_fp, text_tp, text_fp = counts
        if pos and neg:
            draws.append(
                [text_tp - table_tp, (text_tp - table_tp) / pos, (text_fp - table_fp) / neg]
            )
    pos, neg, table_tp, table_fp, text_tp, text_fp = (int(x) for x in actual)
    baseline_name = "reference_text" if reference else "table"
    write_json(
        out / ("vs_reference.json" if reference else "summary.json"),
        {
            "target_validation_fpr": 0.05,
            "patients": len(seen),
            "positives": pos,
            "negatives": neg,
            baseline_name: {
                "tp": table_tp,
                "fp": table_fp,
                "sensitivity": table_tp / pos,
                "fpr": table_fp / neg,
            },
            "text": {
                "tp": text_tp,
                "fp": text_fp,
                "sensitivity": text_tp / pos,
                "fpr": text_fp / neg,
            },
            f"text_minus_{baseline_name}": {
                "tp": text_tp - table_tp,
                "fp": text_fp - table_fp,
                "sensitivity": (text_tp - table_tp) / pos,
                "fpr": (text_fp - table_fp) / neg,
            },
            "ci95": dict(
                zip(
                    ("tp", "sensitivity", "fpr"),
                    np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
                )
            ),
            "resamples": len(draws),
        },
    )


if __name__ == "__main__":
    main()
