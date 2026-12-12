"""
make_splits.py  -  GIVEN. Do not edit.

Splits by GROUP, never at random, and refuses to write a split that leaks.
Run this once:   python scripts/make_splits.py configs/exp01_baseline.json
"""
import json, sys
import numpy as np
from _setup import ROOT
from dataset import load_data

cfg = json.load(open(sys.argv[1]))
X, y, g, ids = load_data(cfg)

rng = np.random.default_rng(cfg["group_seed"])
groups = np.unique(g).copy()
rng.shuffle(groups)

n_tr = int(0.70 * len(groups))
n_va = int(0.15 * len(groups))
train_g = set(groups[:n_tr].tolist())
val_g   = set(groups[n_tr:n_tr + n_va].tolist())
test_g  = set(groups[n_tr + n_va:].tolist())

split = {
    "split_by":   "group id from dataset.load_data",
    "group_seed": cfg["group_seed"],
    "train": [int(i) for i in range(len(y)) if g[i] in train_g],
    "val":   [int(i) for i in range(len(y)) if g[i] in val_g],
    "test":  [int(i) for i in range(len(y)) if g[i] in test_g],
}

# ---- the assertion. This is the whole point of the file. --------------------
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    shared = set(g[split[a]].tolist()) & set(g[split[b]].tolist())
    assert not shared, "LEAK: %d group(s) appear in both %s and %s: %s" % (
        len(shared), a, b, sorted(shared)[:5])
assert len(split["train"]) + len(split["val"]) + len(split["test"]) == len(y)

out = ROOT / "data" / "splits" / "split.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(split, open(out, "w"), indent=2)

print("wrote", out)
print("  groups : train %d / val %d / test %d" % (len(train_g), len(val_g), len(test_g)))
print("  samples: train %d / val %d / test %d"
      % (len(split["train"]), len(split["val"]), len(split["test"])))
print("  positive rate: train %.3f  test %.3f"
      % (y[split["train"]].mean(), y[split["test"]].mean()))
print("  no group straddles the split -> OK")
