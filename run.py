"""皮肤病图像识别实验入口。数据、缓存和权重目录均由命令行传入。"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = (
    "extract",
    "isic-baseline",
    "fields",
    "isic-validation",
    "sd-baseline",
    "projection",
    "adapter",
    "transfer",
    "plot",
)
STAGES = (*MAIN, "final", "explain", "all")


def run(args):
    root, cache = args.data.resolve(), args.runs.resolve()
    isic = root / "isic-2024-challenge"
    models = ["--models", args.models.resolve()] if args.models else []
    if not args.plan:
        cache.mkdir(parents=True, exist_ok=True)

    def call(module, *params):
        cmd = [sys.executable, "-X", "utf8", "-m", "src." + module, *map(str, params)]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, cwd=HERE, check=True)

    def task(name, *extra):
        call("pipeline", name, "--data", root, "--runs", cache, *models, *extra)

    sd = ["--data", root, "--runs", cache]
    cv = ["--data", isic, "--runs", cache, *models]
    stages = MAIN if args.stage == "all" else (args.stage,)
    seven, nine = (cache / f"isic-{name}-fpr5" for name in ("appearance", "extended"))
    if "extract" not in stages and args.stage != "plot":
        if args.stage not in ("sd-baseline", "transfer", "final"):
            task("isic-features")
        if args.stage in ("sd-baseline", "projection", "transfer", "final"):
            task("sd-features")

    for stage in stages:
        if stage == "extract":
            task("isic-features")
            task("sd-features")
        elif stage == "isic-baseline":
            task("baseline")
        elif stage == "fields":
            three, four, repeat = (
                cache / f"isic-{x}-cv" for x in ("text", "rich-text", "repeated-text")
            )
            call("text_cv", "--data", isic, "--features", cache / "isic.npz", "--output", three)
            call("rich_text_cv", *cv)
            call("repeated_text_cv", *cv)
            call("repeated_text_cv", *cv, "--three-mentions")
            call("paired_ap", three, "image_table", "image_text", "--data", isic)
            call("paired_ap", four, "table_number", "text_number", "--data", isic)
            call(
                "paired_ap",
                repeat,
                "text_number",
                "repeated_mm",
                "--baseline-run",
                four,
                "--data",
                isic,
            )
        elif stage == "isic-validation":
            for folder, extra in [(seven, []), (nine, ["--extended"])]:
                call("rich_text_cv", *cv, "--appearance", "--validate-fpr", *extra)
                call("fpr_validation_summary", folder, "--data", isic)
            call("fpr_validation_summary", nine, "--reference", seven, "--data", isic)
        elif stage in ("sd-baseline", "transfer", "final"):
            weight_dir = args.weights or (
                HERE / "checkpoints" if stage == "final" else cache / "adapters"
            )
            call("transfer", stage, *sd, "--weights", weight_dir.resolve())
        elif stage in ("projection", "adapter"):
            if "isic-validation" not in stages and not (seven / "split-1.csv").exists():
                call("rich_text_cv", *cv, "--appearance", "--validate-fpr")
            if stage == "projection":
                call("source_projection", *sd, *models)
                call("transfer", "projection", *sd)
            else:
                call("adapter_data", *sd, *models)
                call("adapter", "--runs", cache)
        elif stage == "explain":
            task("explain")
            call("contributions", *sd, *models)
        elif stage == "plot":
            call(
                "plots",
                "--input",
                cache if args.stage == "all" or args.fresh else HERE / "results",
                "--output",
                cache / "figures",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--data", type=Path, default=Path(".."))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--plan", action="store_true", help="只显示命令")
    parser.add_argument("--fresh", action="store_true", help="从本次实验记录绘图")
    run(parser.parse_args())
