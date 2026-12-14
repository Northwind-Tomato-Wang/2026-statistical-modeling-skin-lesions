import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit

from .ablation import balanced_logistic_scores
from .data import Images, Sample, clinical_prompt
from .encoding import MODEL, REVISION, Encoder
from .rich_text_cv import appearance_representation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    r = args.runs
    data = args.data / "isic-2024-challenge"
    path = r / "isic-appearance-fpr5"
    out = r / "cases"
    out.mkdir(exist_ok=True)
    model, rev = (str(args.models / "pubmedclip"), None) if args.models else (MODEL, REVISION)
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    print(torch.cuda.get_device_name(device))
    d = pd.read_csv(path / "fold-1.csv")
    m = json.loads((path / "metrics.json").read_text())[0]["models"]
    t = m["text_number"]["threshold"]
    b = m["table_number"]["threshold"]
    d["txt"] = d.text_number >= t
    d["tab"] = d.table_number >= b

    def medianrow(df):
        return df.sort_values("text_number").iloc[len(df) // 2]

    cases = {
        k: medianrow(d[(d.label == y) & (d.txt == ok)])
        for k, y, ok in [("TP", 1, True), ("FN", 1, False), ("FP", 0, True), ("TN", 0, False)]
    }
    for key, flag in [("gain", True), ("lost", False)]:
        cases[key] = medianrow(d[(d.label == 1) & (d.txt == flag) & (d.tab != flag)])
    C = pd.DataFrame(cases).T
    print(C)
    C.to_csv(out / "cases.csv")
    enc = Encoder(model, rev, device, attention=True)
    with Images(data, "isic") as src, torch.inference_mode():
        for k, row in cases.items():
            px = enc.pixels([src.read(Sample(row.id, row.id, int(row.label)))])
            a = (
                enc.model.vision_model(px, output_attentions=True)
                .attentions[-1][0, :, 0, 1:]
                .float()
                .mean(dim=0)
                .cpu()
                .numpy()
                .reshape(7, 7)
            )
            proc = enc.processor.image_processor
            rgb = np.clip(
                px[0].permute(1, 2, 0).float().cpu().numpy() * np.array(proc.image_std)
                + np.array(proc.image_mean),
                0,
                1,
            )
            np.savez(out / (k + ".npz"), rgb=rgb, heat=a)
    del enc
    print("attention done")

    with (data / "train-metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        records = [
            (
                x["isic_id"],
                int(x["iddx_1"] == "Malignant"),
                appearance_representation(x, clinical_prompt(x))[1],
            )
            for x in csv.DictReader(f)
            if x["iddx_1"] in ("Benign", "Malignant")
        ]
    ids, y, inputs = zip(*records)
    y = np.array(y)
    prompts = sorted(set(inputs))
    lookup = {p: i for i, p in enumerate(prompts)}
    indices = [lookup[p] for p in inputs]
    print(len(prompts), "texts")
    enc = Encoder(model, rev, device)
    arr = []
    for i in range(0, len(prompts), 256):
        arr.append(enc.text_features(prompts[i : i + 256]))
        if i % 51200 == 0:
            print("encoded", i)
    del enc
    text = np.concatenate(arr)[indices]
    del arr
    with np.load(r / "isic.npz") as archive:
        assert list(archive["ids"]) == list(ids)
        image = archive["image"]
    s = pd.read_csv(path / "split-1.csv").set_index("id").loc[list(ids)]
    tr = np.flatnonzero(s.partition == "fit")
    test = np.flatnonzero(s.partition == "test")
    assert list(d.id) == list(s.index[test])
    train = np.c_[image[tr], text[tr]]
    eval_x = np.c_[image[test], text[test]]
    print(train.shape)
    w, intercept = balanced_logistic_scores(train, y[tr], eval_x, 1, device, return_weights=True)
    mu = train.mean(axis=0, dtype=np.float64)
    base_score = intercept + w @ mu
    dim = image.shape[1]
    d["base"] = base_score
    for name, sl in [("image", slice(0, dim)), ("text", slice(dim, None))]:
        d[name] = (eval_x[:, sl] - mu[sl]) @ w[sl]
    score = expit(base_score + d.image + d.text)
    print(
        "deviation",
        abs(score - d.text_number).max(),
        "changed decisions",
        np.sum((score >= t) != d.txt),
    )
    print(d[["image", "text"]].abs().mean())
    print(d[d.id.isin(C.id)].to_string(index=False))
    assert abs(score - d.text_number).max() < 1e-4 and np.sum((score >= t) != d.txt) == 0
    d.to_csv(out / "contributions.csv", index=False)
    print("finished")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, key in enumerate(["gain", "lost"]):
        case = d[d.id == cases[key].id].iloc[0]
        panel = np.load(out / (key + ".npz"))
        ax = axes[0, col]
        ax.imshow(panel["rgb"])
        ax.imshow(
            panel["heat"],
            cmap="inferno",
            alpha=0.45,
            interpolation="bilinear",
            extent=(-0.5, 223.5, 223.5, -0.5),
        )
        ax.set_title(("Text only" if key == "gain" else "Table only") + "   " + case.id)
        ax.axis("off")
        ax = axes[1, col]
        for j, (start, value) in enumerate(
            [
                (0, case.base),
                (case.base, case.image),
                (case.base + case.image, case.text),
                (0, case.base + case.image + case.text),
            ]
        ):
            ax.bar(j, value, bottom=start, color=["#536E85", "#3465AE", "#00796F", "#143451"][j])
        ax.axhline(logit(t), color="#B74F22", linestyle="--")
        ax.set_xticks(range(4), ["Base", "Image", "Text", "Total"])
        ax.set_ylabel("Logit")
    fig.tight_layout()
    fig.savefig(out / "attention_and_contributions.png", dpi=200)


if __name__ == "__main__":
    main()
