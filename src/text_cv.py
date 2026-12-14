"""Compare three ISIC input representations in identical patient folds."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .ablation import balanced_logistic_scores
from .data import aligned_records, isic_samples
from .encoding import read_features
from .evaluation import binary_metrics, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    samples, _ = isic_samples(args.data)
    labels = np.array([s.label for s in samples])
    groups = np.array([s.group for s in samples])
    features = read_features(args.features, samples)
    image, text = features["image"], features["text"]
    fields = ["age_approx", "sex", "anatom_site_general"]
    rows = aligned_records(args.data, samples)
    table = np.array(
        [
            [
                row[key]
                if row[key] not in ("", "NA")
                else ("nan" if key == "age_approx" else "unknown")
                for key in fields
            ]
            for row in rows
        ],
        dtype=object,
    )
    args.output.mkdir(exist_ok=True)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for fold, (train, test) in enumerate(folds.split(image, labels, groups), 1):
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError("Patient overlap")
        transform = ColumnTransformer(
            [
                (
                    "age",
                    make_pipeline(
                        SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                    ),
                    [0],
                ),
                ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1, 2]),
            ]
        )
        train_table, test_table = (
            transform.fit_transform(table[train]),
            transform.transform(table[test]),
        )
        scores = {}
        for name, extra in [
            ("image", None),
            ("image_table", (train_table, test_table)),
            ("image_text", (text[train], text[test])),
        ]:
            train_x, test_x = image[train], image[test]
            if extra is not None:
                train_x, test_x = np.c_[train_x, extra[0]], np.c_[test_x, extra[1]]
            scores[name], _ = balanced_logistic_scores(train_x, labels[train], test_x, 1, device)
        metrics = {name: binary_metrics(labels[test], value, 0.5) for name, value in scores.items()}
        results.append(
            {
                "fold": fold,
                "test": len(test),
                "positives": int(labels[test].sum()),
                "models": metrics,
            }
        )
        write_csv(
            args.output / f"fold-{fold}.csv",
            ["id", "label", *scores],
            ((samples[i].id, labels[i], *values) for i, values in zip(test, zip(*scores.values()))),
        )
        write_json(args.output / "metrics.json", results)
        print(
            f"Fold {fold}: "
            + str({name: round(m["pr_auc_average_precision"], 6) for name, m in metrics.items()}),
            flush=True,
        )


if __name__ == "__main__":
    main()
