"""Compare matched tabular and text representations with lesion diameter."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .ablation import balanced_logistic_scores
from .data import aligned_records, clinical_field, isic_samples
from .encoding import encode_prompts, read_features
from .evaluation import binary_metrics, write_csv, write_json


def number(value, minimum, maximum):
    try:
        value = float(value)
    except ValueError:
        return float("nan")
    return value if np.isfinite(value) and minimum <= value <= maximum else float("nan")


def representations(row, original_prompt):
    age = number(row["age_approx"], 0, 120)
    age = int(age) if np.isfinite(age) else age
    diameter = round(number(row["clin_size_long_diam_mm"], 0.000001, float("inf")), 1)
    sex = clinical_field(row["sex"], "unknown")
    site = clinical_field(row["anatom_site_general"], "unknown")
    age_range = (
        "unknown"
        if np.isnan(age)
        else ("under 40 years", "40 to 59 years", "60 to 79 years", "80 years or older")[
            np.searchsorted([40, 60, 80], age, side="right")
        ]
    )
    diameter_range = (
        "unknown"
        if np.isnan(diameter)
        else ("under 3 mm", "3 to under 6 mm", "6 to under 10 mm", "10 mm or more")[
            np.searchsorted([3, 6, 10], diameter, side="right")
        ]
    )
    measurement = (
        "The lesion diameter is unknown."
        if np.isnan(diameter)
        else f"The longest measured lesion diameter is {diameter:.1f} mm."
    )
    return (
        [age, diameter, sex, site, age_range, diameter_range],
        original_prompt + " " + measurement,
        original_prompt
        + f" {measurement} Age range: {age_range}. Diameter range: {diameter_range}.",
    )


def appearance_representation(row, original_prompt):
    base, prompt, _ = representations(row, original_prompt)
    fields = [
        ("Border irregularity", "tbp_lv_norm_border", 10),
        ("Color variation", "tbp_lv_norm_color", 10),
        ("Border asymmetry", "tbp_lv_symm_2axis", 1),
    ]
    values = [round(number(row[key], 0, maximum), 2) for _, key, maximum in fields]
    description = " ".join(
        f"{label}: " + (f"{value:.2f}." if np.isfinite(value) else "unknown.")
        for (label, _, _), value in zip(fields, values)
    )
    return base + values, f"{prompt} {description}", f"{prompt} {description}"


def extended_appearance(row, original_prompt):
    base, _, _ = appearance_representation(row, original_prompt)
    area = round(number(row["tbp_lv_areaMM2"], 0, float("inf")), 1)
    contrast = round(number(row["tbp_lv_deltaLBnorm"], 0, float("inf")), 1)
    area_text = f"{area:.1f} mm2" if np.isfinite(area) else "unknown"
    contrast_text = f"{contrast:.1f}" if np.isfinite(contrast) else "unknown"
    diameter = f"{base[1]:.1f} mm" if np.isfinite(base[1]) else "unknown"
    border, color, asymmetry = (f"{n:.2f}" if np.isfinite(n) else "unknown" for n in base[-3:])
    age = f"{base[0]} years" if np.isfinite(base[0]) else "unknown"
    text = (
        f"Skin lesion. Age {age}. Sex {base[2]}. Site {base[3]}. "
        f"Diameter {diameter}. Border irregularity {border}. Color variation {color}. "
        f"Asymmetry {asymmetry}. Area {area_text}. Contrast {contrast_text}."
    )
    return base + [area, contrast], text, text


def choose_threshold(negative_scores):
    """使验证集良性图中误报的比例不超过 5%。边界同分时一起排除。"""
    ordered = np.sort(negative_scores)[::-1]
    if not len(ordered):
        raise ValueError("Validation requires negative examples")
    return float(np.nextafter(ordered[len(ordered) // 20], np.inf))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--appearance", action="store_true", help="Add measured lesion appearance scores"
    )
    parser.add_argument(
        "--validate-fpr",
        action="store_true",
        help="Select thresholds at 5% FPR on inner patient folds",
    )
    parser.add_argument(
        "--extended", action="store_true", help="Include lesion area and skin contrast"
    )
    parser.add_argument("--data", type=Path, default=Path("../isic-2024-challenge"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    if args.validate_fpr and not args.appearance:
        parser.error("--validate-fpr requires --appearance")
    if args.extended and not (args.appearance and args.validate_fpr):
        parser.error("--extended requires --appearance and --validate-fpr")
    root, runs = args.data, args.runs
    out = runs / (
        "isic-extended-fpr5"
        if args.extended
        else "isic-appearance-fpr5"
        if args.validate_fpr
        else "isic-appearance-cv"
        if args.appearance
        else "isic-rich-text-cv"
    )
    out.mkdir(exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    samples, _ = isic_samples(root)
    rows = aligned_records(root, samples)
    describe = representations
    if args.appearance:
        describe = extended_appearance if args.extended else appearance_representation
    records = [describe(row, sample.text) for row, sample in zip(rows, samples)]
    del rows
    table = np.asarray([r[0] for r in records], dtype=object)
    prompts = sorted({prompt for r in records for prompt in r[1:]})
    lookup = {p: i for i, p in enumerate(prompts)}
    indices = np.array([[lookup[r[1]], lookup[r[2]]] for r in records])
    del records
    cache = read_features(runs / "isic.npz", samples)
    image = cache["image"]
    model, revision = cache["model"], cache["revision"]
    del cache
    if args.models:
        model, revision = (args.models / "pubmedclip").resolve(), ""
    embeddings = encode_prompts(prompts, model, revision, device)
    y = np.array([s.label for s in samples])
    groups = np.array([s.group for s in samples])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for fold, (train, test) in enumerate(splitter.split(image, y, groups), 1):
        previous = runs / "isic-text-cv" / f"fold-{fold}.csv"
        if previous.is_file():
            with previous.open(encoding="utf-8", newline="") as file:
                if [r["id"] for r in csv.DictReader(file)] != [samples[i].id for i in test]:
                    raise ValueError("Patient fold differs from the previous comparison")
        validation = np.empty(0, dtype=int)
        if args.validate_fpr:
            inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + fold)
            fit, held_out = next(inner.split(image[train], y[train], groups[train]))
            train, validation = train[fit], train[held_out]
            if (
                set(groups[train]) & set(groups[validation])
                or set(groups[validation]) & set(groups[test])
                or set(groups[train]) & set(groups[test])
            ):
                raise ValueError("Patient overlap across fit, validation and test")
            if any(len(np.unique(y[part])) != 2 for part in (train, validation, test)):
                raise ValueError("A partition is missing a class")
            write_csv(
                out / f"split-{fold}.csv",
                ["id", "partition"],
                (
                    (samples[i].id, name)
                    for name, part in [("fit", train), ("validation", validation), ("test", test)]
                    for i in part
                ),
            )
        eval_rows = np.r_[test, validation]
        scores, thresholds, validation_fpr = {}, {}, {}
        for use_ranges in (False,) if args.appearance else (False, True):
            suffix = "ranges" if use_ranges else "number"
            columns = [2, 3, 4, 5] if use_ranges else [2, 3]
            transform = ColumnTransformer(
                [
                    (
                        "number",
                        make_pipeline(
                            SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                        ),
                        [0, 1, *range(6, table.shape[1])] if args.appearance else [0, 1],
                    ),
                    (
                        "category",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        columns,
                    ),
                ]
            )
            for mode, design in [
                (
                    "table",
                    (transform.fit_transform(table[train]), transform.transform(table[eval_rows])),
                ),
                (
                    "text",
                    (
                        embeddings[indices[train, int(use_ranges)]],
                        embeddings[indices[eval_rows, int(use_ranges)]],
                    ),
                ),
            ]:
                name = f"{mode}_{suffix}"
                values, _ = balanced_logistic_scores(
                    np.c_[image[train], design[0]],
                    y[train],
                    np.c_[image[eval_rows], design[1]],
                    1,
                    device,
                )
                thresholds[name] = 0.5
                if args.validate_fpr:
                    negatives = values[len(test) :][y[validation] == 0]
                    thresholds[name] = choose_threshold(negatives)
                    validation_fpr[name] = float(np.mean(negatives >= thresholds[name]))
                scores[name] = values[: len(test)]
        metrics = {k: binary_metrics(y[test], v, thresholds[k]) for k, v in scores.items()}
        results.append(
            {
                "fold": fold,
                "models": metrics,
                "validation_fpr": validation_fpr,
                "fit_n": len(train),
                "validation_n": len(validation),
            }
        )
        write_json(out / "metrics.json", results)
        write_csv(
            out / f"fold-{fold}.csv",
            ["id", "label", *scores],
            ((samples[i].id, y[i], *values) for i, values in zip(test, zip(*scores.values()))),
        )
        print(
            f"Fold {fold}: "
            + str({k: round(m["pr_auc_average_precision"], 6) for k, m in metrics.items()}),
            flush=True,
        )


if __name__ == "__main__":
    main()
