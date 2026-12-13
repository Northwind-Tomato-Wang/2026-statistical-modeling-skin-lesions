"""Compare alternative clinical prompts on the established ISIC patient folds."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .ablation import balanced_logistic_scores
from .data import aligned_records, clinical_field, isic_samples
from .encoding import Encoder, read_features
from .evaluation import binary_metrics, write_json


def templates(row):
    value = float(row["age_approx"]) if row["age_approx"] not in ("", "NA") else float("nan")
    age = f"{int(value)} years" if 0 <= value <= 120 else "unknown"
    sex = clinical_field(row["sex"], "unknown")
    site = clinical_field(row["anatom_site_general"], "unknown")
    site = {"head/neck": "head and neck"}.get(site, site)
    return (
        f"Skin lesion. Patient age: {age}. Sex: {sex}. Anatomical site: {site}.",
        f"Skin lesion at the following anatomical site: {site}. Patient sex: {sex}. Patient age: {age}.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    runs, root = args.runs, args.data
    out = runs / "isic-prompt-cv"
    out.mkdir()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    samples, _ = isic_samples(root)
    rows = aligned_records(root, samples)
    prompts = [templates(row) for row in rows]
    del rows
    features = read_features(runs / "isic.npz", samples)
    encoder = Encoder(str(features["model"]), str(features["revision"]), device)
    unique = sorted({prompt for pair in prompts for prompt in pair})
    embeddings = np.concatenate(
        [encoder.text_features(unique[start : start + 128]) for start in range(0, len(unique), 128)]
    )
    lookup = {prompt: i for i, prompt in enumerate(unique)}
    indices = np.array([[lookup[prompt] for prompt in pair] for pair in prompts])
    fields, site_first = embeddings[indices[:, 0]], embeddings[indices[:, 1]]
    ensemble = features["text"] + fields + site_first
    ensemble /= np.linalg.norm(ensemble, axis=1, keepdims=True)
    del encoder
    image = features["image"]
    y = np.array([sample.label for sample in samples])
    groups = [sample.group for sample in samples]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for fold, (train, test) in enumerate(splitter.split(image, y, groups), 1):
        record = {"fold": fold, "models": {}}
        for name, vectors in (
            ("field_labels", fields),
            ("site_first", site_first),
            ("prompt_mean", ensemble),
        ):
            scores, _ = balanced_logistic_scores(
                np.c_[image[train], vectors[train]],
                y[train],
                np.c_[image[test], vectors[test]],
                1,
                device,
            )
            record["models"][name] = binary_metrics(y[test], scores, 0.5)
        results.append(record)
        write_json(out / "metrics.json", results)
        print(
            f"Fold {fold}: "
            + str({k: round(v["pr_auc_average_precision"], 6) for k, v in record["models"].items()}),
            flush=True,
        )


if __name__ == "__main__":
    main()
