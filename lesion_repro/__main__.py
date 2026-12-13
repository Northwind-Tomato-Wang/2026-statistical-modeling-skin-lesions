import argparse
import json
from pathlib import Path

import torch

from .data import deduplicate_sd, isic_samples, sample_limit, sd_samples
from .encoding import DINO_MODEL, DINO_REVISION, MODEL, REVISION, extract, read_features
from .evaluation import evaluate_isic, evaluate_sd


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    sub = command.add_subparsers(dest="command", required=True)
    eda = sub.add_parser("eda", help="Generate ISIC descriptive statistics and plots")
    eda.add_argument("--data", type=Path, required=True)
    eda.add_argument("--output", type=Path, required=True)
    for name in ("extract", "sd198", "isic", "resnet", "ablation", "explain"):
        item = sub.add_parser(name)
        item.add_argument("--data", type=Path, required=True)
        item.add_argument("--sample-seed", type=int, default=42)
        item.add_argument("--limit", type=positive, help="Optional stratified subset for development")
        if name != "extract":
            item.add_argument("--output", type=Path, required=True)
        if name != "resnet":
            item.add_argument("--features", type=Path, required=True)
        if name in ("extract", "resnet", "ablation", "explain"):
            item.add_argument("--device", default="auto")
        if name in ("extract", "resnet"):
            item.add_argument("--batch-size", type=positive, default=64)
        if name in ("extract", "sd198"):
            item.add_argument(
                "--deduplicate", action="store_true", help="Remove exact SD-198 duplicates"
            )
        if name in ("sd198", "isic"):
            item.add_argument("--jobs", type=positive, default=4)
        if name in ("sd198", "isic", "ablation"):
            item.add_argument("--c", type=float, default=1)
        if name in ("sd198", "isic", "resnet", "ablation"):
            item.add_argument("--seed", type=int, default=42)
        if name in ("isic", "resnet", "ablation"):
            item.add_argument("--protocol", choices=["patient", "stratified"], default="patient")
            item.add_argument("--threshold", type=float, default=0.5)
        if name == "extract":
            item.add_argument("--dataset", choices=["sd198", "isic"], required=True)
            item.add_argument("--encoder", choices=["pubmedclip", "dinov2"], default="pubmedclip")
            item.add_argument("--model", help="Hugging Face model ID or local snapshot path")
            item.add_argument("--revision", help="Hugging Face commit, tag or branch")
        elif name == "isic":
            item.add_argument("--trees", type=positive, default=100)
            item.add_argument("--resnet-scores", type=Path)
            item.add_argument(
                "--calibrate-threshold",
                action="store_true",
                help="Choose decision thresholds on a held-out part of the training split",
            )
        elif name == "sd198":
            item.add_argument("--protocol", choices=["stratified", "few-shot"], default="stratified")
            item.add_argument("--seeds", type=int, nargs="+")
            item.add_argument("--shots", type=positive, default=5)
            item.add_argument(
                "--select-c", type=float, nargs="+", help="Choose C by train-only stratified validation"
            )
        elif name == "resnet":
            item.add_argument("--epochs", type=positive, default=3)
            item.add_argument("--lr", type=float, default=1e-4)
            item.add_argument("--workers", type=int, default=0)
            item.add_argument("--resume", action="store_true", help="Resume from the last saved epoch")
        elif name == "explain":
            item.add_argument("--isic-run", type=Path, required=True)
            item.add_argument("--model", help="Override the encoder location with the same snapshot")
            item.add_argument("--background", type=positive, default=32)
            item.add_argument("--examples", type=positive, default=12)
    return command


def main():
    command = parser()
    args = command.parse_args()
    if args.command == "eda":
        from .eda import describe_isic

        args.output.mkdir(parents=True, exist_ok=True)
        print(json.dumps(describe_isic(args.data, args.output), indent=2))
        return
    if hasattr(args, "threshold") and not 0 <= args.threshold <= 1:
        command.error("--threshold must be between 0 and 1")
    if hasattr(args, "c") and not args.c > 0:
        command.error("--c must be positive")
    if args.command == "sd198" and args.seeds and len(set(args.seeds)) != len(args.seeds):
        command.error("--seeds must be unique")
    if args.command == "sd198" and args.select_c and not all(c > 0 for c in args.select_c):
        command.error("--select-c values must be positive")
    if args.command == "resnet" and (args.workers < 0 or not args.lr > 0):
        command.error("--workers must be non-negative and --lr must be positive")
    if args.command == "isic" and args.calibrate_threshold and args.resnet_scores:
        command.error(
            "The imported ResNet run must use the same fit split; omit --resnet-scores for calibration"
        )
    dataset = getattr(args, "dataset", "sd198" if args.command == "sd198" else "isic")
    samples, classes = (sd_samples if dataset == "sd198" else isic_samples)(args.data)
    if getattr(args, "deduplicate", False):
        if dataset != "sd198":
            command.error("--deduplicate applies only to SD-198")
        samples = deduplicate_sd(args.data, samples)
    samples = sample_limit(samples, args.limit, args.sample_seed)
    if {s.label for s in samples} != set(range(len(classes))):
        command.error("Increase --limit to preserve all classes")
    if hasattr(args, "device"):
        selected = (
            args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        device = torch.device(selected)
        torch.set_num_threads(4)
        print(f"Device: {device}; samples: {len(samples)}", flush=True)
    if args.command == "extract":
        if args.features.exists():
            command.error(f"Feature file already exists: {args.features}")
        args.features.parent.mkdir(parents=True, exist_ok=True)
        if args.encoder == "dinov2" and dataset != "sd198":
            command.error("DINOv2 is an image-only comparison for SD-198")
        args.model = args.model or (DINO_MODEL if args.encoder == "dinov2" else MODEL)
        args.revision = args.revision or {MODEL: REVISION, DINO_MODEL: DINO_REVISION}.get(args.model)
        extract(args, samples, args.features, device)
        return
    resume = getattr(args, "resume", False)
    if resume and not (args.output / "training_checkpoint.pt").is_file():
        command.error(f"No ResNet checkpoint found in {args.output}")
    if not resume and args.output.exists() and any(args.output.iterdir()):
        command.error(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "resnet":
        from .resnet import evaluate_resnet

        result = evaluate_resnet(args, samples, classes, args.output, device)
    else:
        features = read_features(args.features, samples)
        if args.command == "explain":
            from .explain import explain

            result = explain(args, samples, features, device)
        elif args.command == "ablation":
            from .ablation import evaluate_ablation

            result = evaluate_ablation(args, samples, classes, features, args.output, device)
        else:
            evaluate = evaluate_sd if args.command == "sd198" else evaluate_isic
            result = evaluate(args, samples, classes, features, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
