"""Encode the seven-field targets for the fitting patients."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .data import clinical_prompt
from .encoding import MODEL, REVISION, Encoder
from .rich_text_cv import appearance_representation


def load_encoder(models, device):
    if models:
        return Encoder(str((models / "pubmedclip").resolve()), None, torch.device(device))
    return Encoder(MODEL, REVISION, torch.device(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = args.runs / "adapters"
    out.mkdir(parents=True, exist_ok=True)
    enc = load_encoder(args.models, args.device)
    print(enc.device, enc.model.dtype)
    with (args.runs / "isic-appearance-fpr5/split-1.csv").open(encoding="utf-8-sig") as file:
        partition = {r["id"]: r["partition"] for r in csv.DictReader(file)}
    with np.load(args.runs / "isic.npz") as source:
        index = {name: i for i, name in enumerate(source["ids"])}
    prompts, ix = [], []
    targets = []
    with (args.data / "isic-2024-challenge/train-metadata.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            key = row["isic_id"]
            role = partition.get(key)
            if role != "fit":
                continue
            fields, prompt, _ = appearance_representation(row, clinical_prompt(row))
            prompts.append(prompt)
            targets.append([int(row["iddx_1"] == "Malignant"), *fields[-3:]])
            ix.append(index[key])
    assert len(ix) == list(partition.values()).count("fit")
    print("fit", len(ix))
    y = np.empty((len(ix), 512), dtype=np.float32)
    for start in range(0, len(ix), 256):
        y[start : start + 256] = enc.text_features(prompts[start : start + 256])
        if start % 16384 == 0:
            print(start, "/", len(ix))
    np.savez(out / "source.npz", indices=ix, targets=targets, text=y)


if __name__ == "__main__":
    main()
