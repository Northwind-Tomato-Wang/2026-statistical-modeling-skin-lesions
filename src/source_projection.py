"""Learn an image-to-text projection on the ISIC fitting patients only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .adapter_data import load_encoder
from .data import clinical_prompt
from .rich_text_cv import appearance_representation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = args.runs / "bridge"
    out.mkdir(parents=True, exist_ok=True)
    enc = load_encoder(args.models, args.device)
    print(enc.device, enc.model.dtype)
    with (args.runs / "isic-appearance-fpr5/split-1.csv").open(encoding="utf-8-sig") as file:
        partition = {r["id"]: r["partition"] for r in csv.DictReader(file)}
    with np.load(args.runs / "isic.npz") as source:
        index = {name: i for i, name in enumerate(source["ids"])}
        images = source["image"]
    prompts, ix, fit = [], [], []
    validation = 0
    with (args.data / "isic-2024-challenge/train-metadata.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            key = row["isic_id"]
            role = partition.get(key)
            if role == "validation" and validation < 8192:
                validation += 1
            elif role != "fit":
                continue
            prompts.append(appearance_representation(row, clinical_prompt(row))[1])
            ix.append(index[key])
            fit.append(role == "fit")
    fit = np.asarray(fit)
    assert fit.sum() == list(partition.values()).count("fit") and validation
    print("fit", fit.sum(), "validation", validation)
    y = np.empty((len(ix), 512), dtype=np.float32)
    for start in range(0, len(ix), 256):
        y[start : start + 256] = enc.text_features(prompts[start : start + 256])
        if start % 16384 == 0:
            print(start, "/", len(ix))
    x = images[ix]
    rng = np.random.default_rng(42)
    stats = {"fit": int(fit.sum()), "validation": validation}
    weights = {}
    with threadpool_limits(4):
        for name, target in [("paired", y[fit]), ("shuffled", rng.permutation(y[fit]))]:
            model = Ridge(alpha=10, solver="cholesky").fit(
                x[fit].astype(float), target.astype(float)
            )
            error = np.sum((model.predict(x[~fit]) - y[~fit]) ** 2)
            baseline = np.sum((target.mean(axis=0) - y[~fit]) ** 2, dtype=float)
            stats[name] = float(1 - error / baseline)
            weights[name] = model.coef_.T.astype(np.float32)
            weights[name + "_bias"] = model.intercept_.astype(np.float32)
    np.savez(out / "projection.npz", **weights)
    (out / "source.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats)


if __name__ == "__main__":
    main()
