import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits


def balanced_logistic_scores(train_x, train_y, test_x, c, device, return_weights=False):
    inputs = torch.as_tensor(train_x, dtype=torch.float64, device=device)
    targets = torch.as_tensor(train_y, dtype=torch.float64, device=device)
    # 使良性、恶性两类的总权重相同。
    weights = len(train_y) / (2 * np.bincount(train_y))
    sample_weights = torch.as_tensor(weights[train_y], dtype=torch.float64, device=device)
    weight_sum = sample_weights.sum()
    coefficients = torch.zeros(
        inputs.shape[1], dtype=torch.float64, device=device, requires_grad=True
    )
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
        raise RuntimeError(
            f"Logistic fit did not converge (loss={loss}, max gradient={max_gradient})"
        )
    if return_weights:
        return coefficients.detach().cpu().numpy(), intercept.item()
    with torch.no_grad():
        test = torch.as_tensor(test_x, dtype=torch.float64, device=device)
        probabilities = (test @ coefficients + intercept).sigmoid().cpu().numpy()
    return probabilities, {"objective": loss, "max_abs_gradient": max_gradient}
