"""利用 ISIC 第一折的患者资料训练残差适配器。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("random", "binary", "attributes", "attr_shuffle", "text", "text_shuffle", "joint")


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


class Adapter(nn.Module):
    """原特征已归一化。按约 sqrt(512) 缩放输入，只把残差的 1% 加回原特征。"""

    def __init__(self):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 512))

    def forward(self, x):
        return F.normalize(x + 0.01 * self.delta(x * 22.6274))


def train(root):
    out = root / "adapters"
    a = np.load(out / "source.npz")
    x = tensor(np.load(root / "isic.npz")["image"][a["indices"]])
    y = tensor(a["targets"])
    binary = y[:, :1]
    pos = (1 - binary.mean()) / binary.mean()
    attr = y[:, 1:]
    attr = torch.where(torch.isnan(attr), attr.nanmean(0), attr)
    attr = (attr - attr.mean(0)) / attr.std(0)
    text = tensor(a["text"])
    text = (text - text.mean(0)) / text.std(0).clamp_min(1e-6)
    print(torch.cuda.get_device_name(), len(x), binary.sum().item())
    assert torch.isfinite(attr).all() and torch.isfinite(text).all()
    torch.manual_seed(123)
    # 两个打乱对照共用固定排列，保留临床信息的边际分布。
    perm = torch.randperm(len(x), device="cuda")
    losses = {}
    for mode in MODES:
        torch.manual_seed(42)
        net = Adapter().cuda()
        heads = nn.ModuleList(
            [net, nn.Linear(512, 1), nn.Linear(512, 3), nn.Linear(512, 512)]
        ).cuda()
        opt = torch.optim.AdamW(heads.parameters(), lr=0.001, fused=True)
        history = []
        for epoch in range(0 if mode == "random" else 6):
            total = tensor(0.0)
            for i in torch.randperm(len(x), device="cuda").split(2048):
                opt.zero_grad(set_to_none=True)
                z = net(x[i]) * 22.6274
                j = perm[i] if mode.endswith("shuffle") else i
                loss = 0
                if mode in ("binary", "joint"):
                    loss = F.binary_cross_entropy_with_logits(
                        heads[1](z), binary[i], pos_weight=pos
                    )
                if mode.startswith("attr"):
                    loss = F.mse_loss(heads[2](z), attr[j])
                if mode.startswith("text") or mode == "joint":
                    loss = loss + F.mse_loss(heads[3](z), text[j])
                loss.backward()
                opt.step()
                total += loss.detach() * len(i)
            history.append(float(total / len(x)))
        print(mode, history)
        losses[mode] = history
        torch.save({"state": net.state_dict(), "losses": history}, out / (mode + ".pt"))

    (out / "losses.json").write_text(json.dumps(losses, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    train(parser.parse_args().runs)
