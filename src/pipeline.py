"""预训练特征缓存与 ISIC 基线。"""

import argparse
from pathlib import Path

import torch

from .data import isic_samples, sd_samples
from .encoding import DINO_MODEL, DINO_REVISION, MODEL, REVISION, extract, read_features
from .evaluation import evaluate_isic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["isic-features", "sd-features", "baseline", "explain"])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    sd = args.action == "sd-features"
    args.dataset = "sd198" if sd else "isic"
    args.data = args.data / ("sd-198" if sd else "isic-2024-challenge")
    device = torch.device("cuda:0")
    if args.action.endswith("features"):
        jobs = [("pubmedclip", args.dataset, 96 if sd else 256, MODEL, REVISION)]
        if sd:
            jobs.append(("dinov2", "sd198-dinov2", 64, DINO_MODEL, DINO_REVISION))
        for encoder, stem, batch, model, revision in jobs:
            target = args.runs / (stem + ".npz")
            if target.exists():
                print("复用特征", target)
                continue
            samples, _ = (sd_samples if sd else isic_samples)(args.data)
            args.model, args.revision = (
                (str(args.models / encoder), None) if args.models else (model, revision)
            )
            args.encoder, args.batch_size = encoder, batch
            extract(args, samples, target, device)
        return

    samples, classes = isic_samples(args.data)
    features = read_features(args.runs / "isic.npz", samples)
    args.seed, args.protocol, args.threshold = 42, "patient", 0.5
    args.jobs, args.c, args.trees = 12, 1, 100
    args.calibrate_threshold = args.action == "explain"
    args.output = args.runs / (
        "isic-full-calibrated" if args.calibrate_threshold else "isic-full-patient"
    )
    args.output.mkdir(exist_ok=True)
    if not args.calibrate_threshold:
        from .eda import describe_isic

        folder = args.runs / "isic-eda"
        folder.mkdir(exist_ok=True)
        describe_isic(args.data, folder)
    evaluate_isic(args, samples, classes, features, args.output)
    if args.calibrate_threshold:
        from .explain import explain

        args.isic_run = args.output
        args.output = args.runs / "isic-full-figures"
        args.output.mkdir(exist_ok=True)
        args.background, args.examples = 32, 100
        args.model = str(args.models / "pubmedclip") if args.models else None
        explain(args, samples, features, device)


if __name__ == "__main__":
    main()
