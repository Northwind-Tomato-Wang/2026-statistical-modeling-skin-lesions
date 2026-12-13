"""SD-198 sample budgets, ISIC transfer and ResNet fine-tuning."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import CenterCrop, Compose, PILToTensor, Resize

from .data import Images, sd_samples, split_samples
from .encoding import read_features

WEIGHTS = ResNet50_Weights.IMAGENET1K_V1
BATCH = 96
EPOCHS = 10


def splits(samples, y):
    for seed in (42, 43, 44):
        pool, test = split_samples(samples, "stratified", seed)
        rng = np.random.default_rng(seed)
        # 类内只打乱一次。小样本组的图片全部保留在下一档训练集中。
        groups = [rng.permutation(pool[y[pool] == k]) for k in np.unique(y)]
        for cap in (5, 10, 15, 20, 30, None):
            train = np.concatenate([g[:cap] for g in groups])
            if np.intersect1d(train, test).size:
                raise ValueError("Train and test indices overlap")
            yield seed, cap or "all", train, test


def pixels(root, samples, device):
    # Keep one uint8 copy on the GPU for all runs.
    transform = Compose([Resize(256), CenterCrop(224), PILToTensor()])
    data = torch.empty((len(samples), 3, 224, 224), dtype=torch.uint8, device=device)
    with Images(root, "sd198") as images:
        for start in range(0, len(samples), BATCH):
            batch = samples[start : start + BATCH]
            data[start : start + len(batch)] = torch.stack([transform(images.read(s)) for s in batch])
    return data.contiguous(memory_format=torch.channels_last)


def forward(model, x):
    x = x.contiguous(memory_format=torch.channels_last).float() / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model((x - model.mean) / model.std).float()


def backbone(device, checkpoint=None):
    model = resnet50(weights=None if checkpoint else WEIGHTS)
    if checkpoint:
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.fc = nn.Identity()
    # 归一化参数随模型移动到目标设备，无需全局 CUDA 张量。
    preprocess = WEIGHTS.transforms()
    for key in ("mean", "std"):
        value = torch.tensor(getattr(preprocess, key)).view(1, 3, 1, 1)
        model.register_buffer(key, value, persistent=False)
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.no_grad()
def extract(model, data):
    x = torch.cat([forward(model, batch) for batch in data.split(BATCH)])
    return nn.functional.normalize(x).cpu().numpy()


def tune(data, labels, split, mode):
    seed, _, train, test = split
    torch.manual_seed(seed)
    net = backbone(data.device)
    net.requires_grad_(False)
    if mode != "frozen":
        (net.layer4 if mode == "layer4" else net).requires_grad_(True)
    # eval 固定 BN 的统计量，requires_grad 单独控制哪些层参与反向传播。
    params = [p for p in net.parameters() if p.requires_grad]
    net.fc = nn.Linear(2048, 198).to(data.device)
    opt = torch.optim.AdamW(
        [{"params": params, "lr": 3e-5}, {"params": net.fc.parameters(), "lr": 0.003}], fused=True
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    indices = torch.as_tensor(train, device=data.device)
    losses = []
    for _ in range(EPOCHS):
        total = torch.zeros((), device=data.device)
        for idx in indices[torch.randperm(len(train), device=data.device)].split(BATCH):
            x = data[idx]
            mask = torch.rand(len(idx), 1, 1, 1, device=data.device) < 0.5
            opt.zero_grad(set_to_none=True)
            logits = forward(net, torch.where(mask, x.flip(3), x))
            loss = nn.functional.cross_entropy(logits, labels[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        losses.append(total.item() / len(train))
        schedule.step()
    with torch.no_grad():
        scores = torch.cat([forward(net, data[idx]) for idx in np.array_split(test, 15)])
    return scores.cpu().numpy(), losses


def run(args):
    device = torch.device(args.device)
    print(torch.cuda.get_device_name(device), torch.__version__)
    root = args.data / "sd-198"
    samples, _ = sd_samples(root)
    y = np.array([s.label for s in samples])
    labels = torch.tensor(y, device=device, dtype=torch.long)
    plan = list(splits(samples, y))
    out = args.runs / "sd-transfer"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new --runs directory to preserve {out}")
    out.mkdir(exist_ok=True, parents=True)
    np.savez(
        out / "splits.npz",
        ids=[s.id for s in samples],
        labels=y,
        **{f"{s}_{c}_{role}": v for s, c, a, b in plan for role, v in [("train", a), ("test", b)]},
    )
    rows = []

    def record(stage, name, split, scores, losses=()):
        seed, cap, train, test = split
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite predictions")
        rank = np.argsort(-scores, axis=1)[:, :5]
        hit = rank == y[test, None]
        row = {
            "stage": stage,
            "model": name,
            "seed": seed,
            "cap": cap,
            "train": len(train),
            "test": len(test),
            "top1": hit[:, 0].mean(),
            "top5": hit.any(axis=1).mean(),
        }
        print(row, flush=True)
        np.savez(out / f"{name}_{seed}_{cap}.npz", rank=rank, loss=losses)
        rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(out / "scores.csv", index=False)
        df.groupby(["stage", "model", "cap"], sort=False)[["top1", "top5"]].mean().to_csv(
            out / "means.csv"
        )

    data = pixels(root, samples, device)
    checkpoint = args.runs / "isic-full-resnet50-cuda/resnet50.pt"
    for name, cache in [
        ("imagenet", None),
        ("pubmed", "sd198.npz"),
        ("dino", "sd198-dinov2.npz"),
        ("isic", None),
    ]:
        if cache:
            features = read_features(args.runs / cache, samples)["image"]
        else:
            features = extract(backbone(device, checkpoint if name == "isic" else None), data)
        for split in plan:
            _, _, train, test = split
            clf = LogisticRegression(C=100, max_iter=1000).fit(features[train], y[train])
            record(2 if name == "isic" else 1, name, split, clf.decision_function(features[test]))

    for split in plan:
        if split[1] in (5, 20, "all"):
            for mode in ("frozen", "layer4", "full"):
                record(3, mode, split, *tune(data, labels, split, mode))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    with threadpool_limits(4):
        run(parser.parse_args())
