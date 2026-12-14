"""Test whether repeating the same diameter helps a frozen text encoder."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .ablation import balanced_logistic_scores
from .data import aligned_records, isic_samples
from .encoding import encode_prompts, read_features
from .evaluation import binary_metrics, write_csv, write_json
from .rich_text_cv import representations


def repeated_prompts(row, original, three=False):
    values, prompt, _ = representations(row, original)
    diameter = values[1]
    if np.isnan(diameter):
        if three:
            return {"three_mentions": prompt}
        return dict.fromkeys(("repeated_mm", "equivalent_cm", "longer_control"), prompt)
    repeated = f" The recorded longest diameter is {diameter:.1f} millimeters."
    if three:
        return {"three_mentions": prompt + repeated * 2}
    return {
        "repeated_mm": prompt + repeated,
        "equivalent_cm": prompt
        + f" The recorded longest diameter is {diameter / 10:.2f} centimeters.",
        "longer_control": prompt + " The recorded measurement describes this skin lesion.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--three-mentions", action="store_true")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    runs, root = args.runs, args.data
    out = runs / ("isic-three-mentions-cv" if args.three_mentions else "isic-repeated-text-cv")
    out.mkdir(exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    samples, _ = isic_samples(root)
    rows = aligned_records(root, samples)
    records = [repeated_prompts(row, s.text, args.three_mentions) for row, s in zip(rows, samples)]
    del rows
    names = list(records[0])
    prompts = sorted({p for record in records for p in record.values()})
    lookup = {p: i for i, p in enumerate(prompts)}
    indices = {name: np.array([lookup[r[name]] for r in records]) for name in names}
    del records
    features = read_features(runs / "isic.npz", samples)
    image = features["image"]
    model, revision = features["model"], features["revision"]
    del features
    if args.models:
        model, revision = (args.models / "pubmedclip").resolve(), ""
    embeddings = encode_prompts(prompts, model, revision, device)
    y = np.array([s.label for s in samples])
    groups = [s.group for s in samples]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for fold, (train, test) in enumerate(splitter.split(image, y, groups), 1):
        with (runs / "isic-rich-text-cv" / f"fold-{fold}.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            if [row["id"] for row in csv.DictReader(file)] != [samples[i].id for i in test]:
                raise ValueError("Patient fold changed")
        scores = {}
        for name, index in indices.items():
            scores[name], _ = balanced_logistic_scores(
                np.c_[image[train], embeddings[index[train]]],
                y[train],
                np.c_[image[test], embeddings[index[test]]],
                1,
                device,
            )
        metrics = {name: binary_metrics(y[test], score, 0.5) for name, score in scores.items()}
        results.append({"fold": fold, "models": metrics})
        write_json(out / "metrics.json", results)
        write_csv(
            out / f"fold-{fold}.csv",
            ["id", "label", *scores],
            ((samples[i].id, y[i], *values) for i, values in zip(test, zip(*scores.values()))),
        )
        print(
            f"Fold {fold}: "
            + str({k: round(v["pr_auc_average_precision"], 6) for k, v in metrics.items()}),
            flush=True,
        )


if __name__ == "__main__":
    main()
