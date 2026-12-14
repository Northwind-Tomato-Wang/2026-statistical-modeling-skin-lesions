"""SD-198 固定划分，分别评价单模型、特征拼接和分数融合。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .adapter import MODES, Adapter
from .bridge_metrics import summarize
from .data import sd_samples, split_samples
from .encoding import read_features


def splits(samples, y, caps=(5, 20, "all")):
    for seed in (42, 43, 44):
        pool, test = split_samples(samples, "stratified", seed)
        rng = np.random.default_rng(seed)
        groups = [rng.permutation(pool[y[pool] == k]) for k in np.unique(y)]
        for cap in caps:
            cap = None if cap == "all" else cap
            train = np.concatenate([g[:cap] for g in groups])
            assert not np.intersect1d(train, test).size
            yield seed, cap or "all", train, test


def zscore(x):
    """逐图标准化 198 个类别分数，消除两路分类头的分数量级差异。"""
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-8)


def evaluate(args):
    sd = args.data / "sd-198"
    samples, _ = sd_samples(sd)
    y = np.array([s.label for s in samples])
    clip = read_features(args.runs / "sd198.npz", samples)["image"]
    dino = read_features(args.runs / "sd198-dinov2.npz", samples)["image"]
    features = {"clip": clip, "dino": dino}
    caps = (5, 10, 15, 20, 30, "all") if args.stage == "sd-baseline" else (5, 20, "all")
    output = args.runs / args.stage
    output.mkdir(exist_ok=True, parents=True)
    if args.stage in ("transfer", "final"):
        weights = args.weights or args.runs / "adapters"
        for mode in MODES if args.stage == "transfer" else ("text",):
            net = Adapter().to(args.device)
            net.load_state_dict(
                torch.load(weights / (mode + ".pt"), map_location=args.device, weights_only=True)[
                    "state"
                ]
            )
            with torch.no_grad():
                features[mode] = net.eval()(torch.as_tensor(clip, device=args.device)).cpu().numpy()
    if args.stage == "projection":
        mapping = dict(np.load(args.runs / "bridge/projection.npz"))
    plan = {"labels": y}
    for seed, cap, train, test in splits(samples, y, caps):
        tag = f"{seed}_{cap}"
        plan[tag + "_train"], plan[tag + "_test"] = train, test
        if args.stage == "projection":
            for name in ("paired", "shuffled"):
                pred = clip @ mapping[name] + mapping[name + "_bias"]
                # 只用当前训练图片估计中心。
                pred = normalize(pred - pred[train].mean(axis=0))
                features[name] = np.hstack([clip, pred]) / np.sqrt(2.0)
        scores = {}
        for name, x in features.items():
            model = LogisticRegression(C=100, max_iter=1000).fit(x[train], y[train])
            scores[name] = zscore(model.decision_function(x[test]))
        for name in features:
            if name != "dino":
                key = "fusion" if name == "clip" else "fusion_" + name
                scores[key] = (scores[name] + 2 * scores["dino"]) / 3
        ranks = {k: np.argsort(-s, axis=1)[:, :5] for k, s in scores.items()}
        np.savez_compressed(output / (tag + ".npz"), **ranks)
        print(tag, flush=True)
    np.savez_compressed(output / "splits.npz", **plan)
    summarize(sd, samples, output, caps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sd-baseline", "projection", "transfer", "final"])
    for key in ("data", "runs", "weights"):
        parser.add_argument("--" + key, type=Path, required=key != "weights")
    parser.add_argument("--device", default="cuda:0")
    with threadpool_limits(4):
        evaluate(parser.parse_args())
