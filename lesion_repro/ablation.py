import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .data import split_samples
from .evaluation import save_split, write_binary, write_json


def balanced_logistic_scores(train_x, train_y, test_x, c, device):
    inputs = torch.as_tensor(train_x, dtype=torch.float64, device=device)
    targets = torch.as_tensor(train_y, dtype=torch.float64, device=device)
    # 使良性、恶性两类的总权重相同。
    weights = len(train_y) / (2 * np.bincount(train_y))
    sample_weights = torch.as_tensor(weights[train_y], dtype=torch.float64, device=device)
    weight_sum = sample_weights.sum()
    coefficients = torch.zeros(inputs.shape[1], dtype=torch.float64, device=device, requires_grad=True)
    intercept = torch.zeros((), dtype=torch.float64, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [coefficients, intercept],
        max_iter=1000,
        tolerance_grad=1e-7,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        logits = inputs @ coefficients + intercept
        data_loss = binary_cross_entropy_with_logits(
            logits, targets, weight=sample_weights, reduction="sum"
        )
        penalty = coefficients.square().sum() / (2 * c)
        loss = (data_loss + penalty) / weight_sum
        loss.backward()
        return loss

    optimizer.step(closure)
    loss = closure().item()
    max_gradient = max(coefficients.grad.abs().max().item(), intercept.grad.abs().item())
    if not np.isfinite(loss) or max_gradient > 1e-5:
        raise RuntimeError(f"Logistic fit did not converge (loss={loss}, max gradient={max_gradient})")
    with torch.no_grad():
        test = torch.as_tensor(test_x, dtype=torch.float64, device=device)
        probabilities = (test @ coefficients + intercept).sigmoid().cpu().numpy()
    return probabilities, {"objective": loss, "max_abs_gradient": max_gradient}


def evaluate_ablation(args, samples, classes, features, output, device):
    train, test = split_samples(samples, args.protocol, args.seed)
    labels = np.array([sample.label for sample in samples])
    save_split(args, samples, classes, train, test, output)
    visual = features["image"]
    text = features["text"]
    variants = {
        "PubMedCLIP image only": (visual[train], visual[test]),
        "PubMedCLIP image + text": (
            np.concatenate((visual[train], text[train]), axis=1),
            np.concatenate((visual[test], text[test]), axis=1),
        ),
    }
    scores = {}
    details = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "dtype": "float64",
        "optimizer": "L-BFGS",
        "class_weight": "balanced",
        "encoder": {name: str(features[name]) for name in ("model", "revision", "precision")},
        "fits": {},
    }
    for name, (train_x, test_x) in variants.items():
        print(f"Fitting {name} on {device}", flush=True)
        scores[name], details["fits"][name] = balanced_logistic_scores(
            train_x, labels[train], test_x, args.c, device
        )
    write_json(output / "fit.json", details)
    return write_binary(args, samples, train, test, labels, scores, output)
