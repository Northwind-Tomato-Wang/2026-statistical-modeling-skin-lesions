"""SD-198 evaluation using one fixed, non-overlapping test set per seed."""

import hashlib

import numpy as np
import pandas as pd


def summarize(root, samples, out, caps):
    hashes = np.array(
        [hashlib.sha256((root / "images" / s.image).read_bytes()).digest() for s in samples]
    )
    rows, changes = [], []
    with np.load(out / "splits.npz") as plan:
        labels = plan["labels"]
        assert np.array_equal(labels, [s.label for s in samples])
        for seed in (42, 43, 44):
            pool, test = plan[f"{seed}_all_train"], plan[f"{seed}_all_test"]
            # Drop a test image if it also occurs in the full training pool.
            keep = ~np.isin(hashes[test], hashes[pool])
            y = labels[test[keep]]
            print(seed, "test images", len(y), "excluded", sum(~keep))
            last = set()
            for cap in caps:
                tag = f"{seed}_{cap}"
                train = plan[tag + "_train"]
                assert np.array_equal(plan[tag + "_test"], test)
                assert last <= set(train) <= set(pool) and set(train).isdisjoint(test)
                last = set(train)
                correct = {}
                with np.load(out / (tag + ".npz")) as ranks:
                    for method in ranks.files:
                        hit = ranks[method][keep] == y[:, None]
                        correct[method] = hit[:, 0]
                        rows.append(
                            {
                                "seed": seed,
                                "cap": cap,
                                "train": len(train),
                                "test": len(y),
                                "model": method,
                                "hits": int(hit[:, 0].sum()),
                                "hits5": int(hit.any(axis=1).sum()),
                                "top1": hit[:, 0].mean(),
                                "top5": hit.any(axis=1).mean(),
                            }
                        )
                pairs = [
                    ("clip", m)
                    for m in correct
                    if m not in ("clip", "dino") and not m.startswith("fusion")
                ]
                pairs += [
                    ("dino", "fusion"),
                    ("dino", "fusion_text"),
                    ("text_shuffle", "text"),
                    ("attr_shuffle", "attributes"),
                ]
                pairs += [("fusion", m) for m in correct if m.startswith("fusion_")]
                for a, b in pairs:
                    if a not in correct or b not in correct:
                        continue
                    gain = int((~correct[a] & correct[b]).sum())
                    loss = int((correct[a] & ~correct[b]).sum())
                    changes.append(
                        {
                            "seed": seed,
                            "cap": cap,
                            "before": a,
                            "after": b,
                            "gain": gain,
                            "loss": loss,
                            "net": gain - loss,
                            "delta_pp": 100 * (gain - loss) / len(y),
                        }
                    )
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "clean_scores.csv", index=False)
    pd.DataFrame(changes).to_csv(out / "changes.csv", index=False)
    means = scores.groupby(["model", "cap"], sort=False)[["top1", "top5"]].mean()
    means.to_csv(out / "clean_means.csv")
    print((means.unstack() * 100).round(2))
