"""复现实验。--data 指向包含两个数据集的上级目录。"""

import argparse
import subprocess
import sys
from pathlib import Path

STAGES = ("baselines", "explore", "isic", "transfer", "sd198", "explain")
MAIN = ("baselines", "explore", "isic", "transfer")


def execute(args):
    root, runs = args.data, args.runs
    isic, sd = root / "isic-2024-challenge", root / "sd-198"
    checkpoint = runs / "isic-full-resnet50-cuda"
    stages = MAIN if args.stage == "all" else (args.stage,)
    if "transfer" in stages and not args.plan:
        import torch

        if not args.device.startswith("cuda") or not torch.cuda.is_available():
            raise SystemExit("迁移和微调需要 CUDA。可单独运行 sd198 比较冻结特征。")
        with torch.cuda.device(torch.device(args.device)):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise SystemExit("当前微调配置需要支持 BF16 的 GPU。")

    def call(module, *params):
        cmd = [sys.executable, "-m", "lesion_repro" + module, *map(str, params)]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, check=True)

    def features(folder, name, encoder, batch):
        cache = runs / (name + ".npz")
        if not cache.exists():
            dataset = "isic" if folder == isic else "sd198"
            options = ["--encoder", encoder, "--device", args.device, "--batch-size", batch]
            if args.models:
                options.extend(["--model", (args.models / encoder).resolve()])
            call("", "extract", "--data", folder, "--dataset", dataset, "--features", cache, *options)
        return cache

    def resnet():
        # 两条线共用这份权重。训练中断时从最近一个完整轮次继续。
        if (checkpoint / "resnet50.pt").is_file() and (checkpoint / "metrics.json").is_file():
            return
        resume = ["--resume"] if (checkpoint / "training_checkpoint.pt").exists() else []
        options = ("--epochs", 3, "--batch-size", 128, "--workers", args.workers, "--device", args.device)
        call("", "resnet", "--data", isic, "--output", checkpoint, *options, *resume)

    cv = ("--data", isic, "--runs", runs, "--device", args.device)
    for stage in stages:
        if stage in ("transfer", "sd198"):
            for encoder, name, batch in [("pubmedclip", "sd198", 96), ("dinov2", "sd198-dinov2", 64)]:
                cache = features(sd, name, encoder, batch)
                if stage == "sd198":
                    for protocol, tag in [("stratified", "80-20"), ("few-shot", "5shot")]:
                        train = ("--protocol", protocol, "--shots", 5, "--seeds", 42, 43, 44)
                        select = ("--select-c", 1, 10, 100, 1000, "--jobs", args.jobs)
                        inputs = ("--data", sd, "--features", cache, "--output", runs / f"{name}-{tag}")
                        call("", "sd198", *inputs, *train, *select)
            if stage == "transfer":
                if "baselines" not in stages:
                    resnet()
                call(".sd_transfer", "--data", root, "--runs", runs, "--device", args.device)
                call(".check_transfer", runs / "sd-transfer")
            continue

        cache = runs / "isic.npz"
        if stage == stages[0]:
            cache = features(isic, "isic", "pubmedclip", 256)
        inputs = ("--data", isic, "--features", cache)
        if stage == "baselines":
            resnet()
            call(
                "",
                "isic",
                *inputs,
                "--output",
                runs / "isic-full-patient-comparison",
                "--resnet-scores",
                checkpoint,
                "--jobs",
                args.jobs,
            )
        elif stage == "explore":
            three, four, repeat = (
                runs / f"isic-{name}-cv" for name in ("text", "rich-text", "repeated-text")
            )
            call(".text_cv", *inputs, "--output", three, "--device", args.device)
            call(".rich_text_cv", *cv)
            call(".repeated_text_cv", *cv)
            call(".paired_ap", three, "image_table", "image_text", "--data", isic)
            call(".paired_ap", four, "table_number", "text_number", "--data", isic)
            call(
                ".paired_ap",
                repeat,
                "text_number",
                "repeated_mm",
                "--baseline-run",
                four,
                "--data",
                isic,
            )
        elif stage == "isic":
            seven, nine = runs / "isic-appearance-fpr5", runs / "isic-extended-fpr5"
            for folder, options in [(seven, []), (nine, ["--extended"])]:
                call(".rich_text_cv", *cv, "--appearance", "--validate-fpr", *options)
                call(".fpr_validation_summary", folder, "--data", isic)
            call(".fpr_validation_summary", nine, "--reference", seven, "--data", isic)
        elif stage == "explain":
            calibrated = runs / "isic-full-calibrated"
            call(
                "", "isic", *inputs, "--output", calibrated, "--calibrate-threshold", "--jobs", args.jobs
            )
            call(
                "",
                "explain",
                *inputs,
                "--isic-run",
                calibrated,
                "--output",
                runs / "isic-full-figures",
                "--examples",
                100,
                "--device",
                args.device,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *STAGES), help="all 按报告顺序运行四个主实验")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, help="本地权重根目录，包含 pubmedclip/ 与 dinov2/")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--plan", action="store_true", help="打印运行命令，不启动训练")
    args = parser.parse_args()
    if args.jobs < 1 or args.workers < 0:
        parser.error("jobs 至少为 1，workers 至少为 0")
    if not args.plan:
        required = []
        if args.stage in ("all", "sd198", "transfer"):
            required.extend(
                args.data / "sd-198" / name
                for name in ("images.txt", "image_class_labels.txt", "classes.txt", "images")
            )
        pretrained = args.runs / "isic-full-resnet50-cuda"
        ready = all((pretrained / f).is_file() for f in ("resnet50.pt", "metrics.json"))
        if args.stage != "sd198" and not (args.stage == "transfer" and ready):
            required.append(args.data / "isic-2024-challenge" / "train-metadata.csv")
        for path in required:
            if not path.exists():
                parser.error(f"找不到 {path}，请检查 --data 指定的上级目录")
    execute(args)


if __name__ == "__main__":
    main()
