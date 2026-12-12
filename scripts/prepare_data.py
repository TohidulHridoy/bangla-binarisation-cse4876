"""
prepare_data.py  -  GIVEN. Do not edit.

Loads your data once and prints the things your paper's dataset table needs,
plus the checks that catch a broken loader before you waste a day training.

    python scripts/prepare_data.py configs/exp01_baseline.json
"""
import json, sys
import numpy as np
from _setup import ROOT
from dataset import load_data

cfg = json.load(open(sys.argv[1]))
X, y, g, ids = load_data(cfg)

print("samples      :", len(y))
print("image shape  :", X[0].shape, X.dtype)
print("classes      :", dict(zip(*np.unique(y, return_counts=True))))
print("class balance: %.1f%% positive" % (100 * (y == 1).mean()) if len(np.unique(y)) == 2 else "")
print("groups       :", len(np.unique(g)))
print("samples/group: min %d  median %d  max %d"
      % (np.bincount(g).min(), int(np.median(np.bincount(g))), np.bincount(g).max()))

assert len(X) == len(y) == len(g) == len(ids), "X, y, g and ids must be the same length"
assert len(np.unique(ids)) == len(ids), "sample_ids must be unique"
assert len(np.unique(g)) > 1, "only one group: your split cannot be grouped"
if len(np.unique(g)) == len(y):
    print("\nWARNING: every sample is its own group. Is that really true of your data?")
print("\nchecks passed.")
