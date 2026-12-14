import csv
import json

import joblib
import numpy as np
import shap
import torch
from PIL import Image
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from .data import Images
from .encoding import Encoder
from .evaluation import plt, write_csv, write_json


def attribution(forest, visual, text, train, test, predicted, output, args):
    rng = np.random.default_rng(42)
    background = rng.choice(train, size=min(len(train), args.background), replace=False)
    selected = rng.choice(test, size=min(len(test), args.examples), replace=False)
    positive = next((i for i in test if predicted[i] in {"TP", "FN"}), None)
    if positive is not None and positive not in selected:
        selected[0] = positive

    def fuse(indices):
        return np.concatenate([visual[indices], text[indices]], axis=1)

    explainer = shap.TreeExplainer(
        forest,
        data=fuse(background),
        feature_perturbation="interventional",
        model_output="probability",
    )
    matrix = fuse(selected)
    values = np.asarray(explainer.shap_values(matrix))[:, :, 1]
    expected = float(explainer.expected_value[1])
    dimension = visual.shape[1]
    vision, clinical = values[:, :dimension], values[:, dimension:]
    selected_row = int(np.where(selected == positive)[0][0]) if positive is not None else 0
    result = {
        "background_size": len(background),
        "examples": len(selected),
        "expected_value": expected,
        "global_image_mean_sum_abs_shap": float(np.abs(vision).sum(axis=1).mean()),
        "global_text_mean_sum_abs_shap": float(np.abs(clinical).sum(axis=1).mean()),
        "local_index": int(selected[selected_row]),
        "local_image_shap": float(vision[selected_row].sum()),
        "local_text_shap": float(clinical[selected_row].sum()),
        "local_forest_probability": float(
            forest.predict_proba(matrix[selected_row : selected_row + 1])[0, 1]
        ),
    }
    if not np.isclose(
        expected + result["local_image_shap"] + result["local_text_shap"],
        result["local_forest_probability"],
        atol=1e-4,
    ):
        raise RuntimeError("Aggregated SHAP values failed the additivity check")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(
        ["Image", "Clinical text"],
        [result["global_image_mean_sum_abs_shap"], result["global_text_mean_sum_abs_shap"]],
    )
    axes[0].set(ylabel="Mean sum of absolute SHAP values", title="Global attribution")
    increments = np.array([expected, result["local_text_shap"], result["local_image_shap"]])
    axes[1].bar(
        ["Base", "Clinical text", "Image"],
        increments,
        bottom=np.r_[0, increments.cumsum()[:-1]],
        color=["gray", "tab:blue", "tab:orange"],
    )
    axes[1].axhline(
        result["local_forest_probability"], ls="--", color="black", label="Final probability"
    )
    axes[1].set(ylabel="Malignant class probability", title="Local attribution")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "shap.png", dpi=150)
    plt.close(fig)
    return result, selected, vision.sum(axis=1), clinical.sum(axis=1)


@torch.inference_mode()
def draw_attention(args, samples, features, predicted, device):
    model = args.model or str(features["model"])
    revision = None if args.model else (str(features["revision"]) or None)
    encoder = Encoder(model, revision, device, attention=True)
    selected = {}
    for i, category in predicted.items():
        selected.setdefault(category, i)
    fig, axes = plt.subplots(
        1, len(selected), figsize=(3 * len(selected) + 0.7, 3), squeeze=False, layout="constrained"
    )
    with Images(args.data, "isic") as images:
        for axis, (category, i) in zip(axes[0], sorted(selected.items())):
            pixels = encoder.pixels([images.read(samples[i])])
            vision = encoder.model.vision_model(pixels, output_attentions=True)
            weights = vision.attentions[-1][0, :, 0, 1:].float().mean(dim=0).cpu().numpy()
            size = encoder.model.config.vision_config.patch_size
            patch_height, patch_width = (length // size for length in pixels.shape[-2:])
            heat = weights.reshape(patch_height, patch_width)
            heat = (heat - heat.min()) / max(float(np.ptp(heat)), 1e-8)
            rgb = pixels[0].permute(1, 2, 0).float().cpu().numpy()
            processor = encoder.processor.image_processor
            rgb = np.clip(
                rgb * np.array(processor.image_std) + np.array(processor.image_mean), 0, 1
            )
            overlay = Image.fromarray(heat).resize(
                (rgb.shape[1], rgb.shape[0]), Image.Resampling.BILINEAR
            )
            axis.imshow(rgb)
            heatmap = axis.imshow(np.asarray(overlay), cmap="turbo", alpha=0.45, vmin=0, vmax=1)
            axis.set_title(f"{category}: {samples[i].id}")
            axis.axis("off")
    fig.colorbar(heatmap, ax=axes[0].tolist(), label="Relative CLS attention", shrink=0.78)
    fig.savefig(args.output / "attention.png", dpi=150)
    plt.close(fig)
    return {category: samples[i].id for category, i in selected.items()}


def draw_tsne(visual, text, test, samples, output):
    rng = np.random.default_rng(42)
    positives = np.array([i for i in test if samples[i].label == 1])
    negatives = np.array([i for i in test if samples[i].label == 0])
    negatives = rng.choice(negatives, size=min(len(negatives), 1000), replace=False)
    subset = np.r_[negatives, positives]
    with threadpool_limits(limits=4):
        points = TSNE(perplexity=min(30, len(subset) - 1), random_state=42).fit_transform(
            np.concatenate([visual[subset], text[subset]], axis=1)
        )
    fig, axis = plt.subplots(figsize=(6, 5))
    for name, series in [
        ("Benign", points[: len(negatives)]),
        ("Malignant", points[len(negatives) :]),
    ]:
        axis.scatter(*series.T, label=name, s=10, alpha=0.6)
    axis.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "tsne.png", dpi=150)
    plt.close(fig)
    write_csv(
        output / "tsne.csv",
        ["id", "label", "x", "y"],
        ((samples[i].id, samples[i].label, *xy) for i, xy in zip(subset, points)),
    )


def explain(args, samples, features, device):
    ids = {sample.id: i for i, sample in enumerate(samples)}
    with (args.isic_run / "split.csv").open(encoding="utf-8", newline="") as file:
        splits = {row["id"]: row["partition"] for row in csv.DictReader(file)}
    if splits.keys() != ids.keys():
        raise ValueError("ISIC run split IDs do not match the feature cache")
    train = np.array([i for key, i in ids.items() if splits[key] == "train"])
    test = np.array([i for key, i in ids.items() if splits[key] == "test"])
    encoder = json.loads((args.isic_run / "encoder.json").read_text(encoding="utf-8"))
    if encoder != {name: str(features[name]) for name in encoder}:
        raise ValueError("ISIC run and feature cache use different encoder settings")
    metrics = json.loads((args.isic_run / "metrics.json").read_text(encoding="utf-8"))
    threshold = metrics["models"]["Fusion random forest"]["threshold"]
    # Only load a forest produced locally by the expected ISIC run.
    forest = joblib.load(args.isic_run / "forest.joblib")
    with (args.isic_run / "predictions.csv").open(encoding="utf-8", newline="") as file:
        scores = {row["id"]: float(row["Fusion random forest"]) for row in csv.DictReader(file)}
    categories = {(0, False): "TN", (0, True): "FP", (1, False): "FN", (1, True): "TP"}
    predicted = {i: categories[samples[i].label, scores[samples[i].id] >= threshold] for i in test}
    visual, text = features["image"], features["text"]
    summary, indices, image_shap, text_shap = attribution(
        forest, visual, text, train, test, predicted, args.output, args
    )
    summary["local_id"] = samples[summary.pop("local_index")].id
    write_csv(
        args.output / "shap.csv",
        ["id", "image_shap", "text_shap"],
        ((samples[i].id, a, b) for i, a, b in zip(indices, image_shap, text_shap)),
    )
    summary["attention_ids"] = draw_attention(args, samples, features, predicted, device)
    draw_tsne(visual, text, test, samples, args.output)
    write_json(args.output / "metrics.json", summary)
    return summary
