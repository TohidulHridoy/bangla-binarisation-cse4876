"""
train.py  -  GIVEN. Do not edit.

Runs one config over every seed and writes a complete results folder per seed,
including the predictions file and the manifest your submission is checked against.

    python scripts/train.py configs/exp01_baseline.json
"""
import json, sys, time
import numpy as np
from _setup import ROOT

from dataset import load_data
from preprocessing import apply_preprocessing
from model import build_model, featurise
from metrics import compute_metrics
from make_manifest import save_predictions, write_manifest

CONFIG_PATH = sys.argv[1]
SPLIT_PATH  = ROOT / "data" / "splits" / "split.json"

cfg   = json.load(open(CONFIG_PATH))
split = json.load(open(SPLIT_PATH))
assert split["group_seed"] == cfg["group_seed"], \
    "this split was made with a different group seed. Re-run make_splits.py"

X, y, g, ids = load_data(cfg)
tr, te = np.array(split["train"]), np.array(split["test"])

print("config     :", cfg["name"])
print("preprocess :", cfg["preprocessing"])
print("model      :", cfg["model"])
print("train/test : %d / %d" % (len(tr), len(te)))

Xp = apply_preprocessing(X, cfg["preprocessing"])
F  = featurise(Xp)

for seed in cfg["seeds"]:
    t0 = time.time()
    np.random.seed(seed)

    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9        # TRAIN ONLY. Using all of F is leakage.
    clf = build_model(cfg, seed).fit((F[tr] - mu) / sd, y[tr])

    y_pred = clf.predict((F[te] - mu) / sd)
    try:
        y_prob = clf.predict_proba((F[te] - mu) / sd)[:, 1]
    except Exception:
        y_prob = None

    metrics = compute_metrics(y[te], y_pred)
    out = ROOT / "results" / ("%s_seed%d" % (cfg["name"], seed))
    out.mkdir(parents=True, exist_ok=True)

    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    json.dump({k: round(float(v), 6) for k, v in metrics.items()},
              open(out / "metrics.json", "w"), indent=2)

    save_predictions(out / "predictions.csv",
                     sample_ids=[ids[i] for i in te],
                     y_true=y[te], y_pred=y_pred, y_prob=y_prob)

    write_manifest(out_dir=out, group_seed=cfg["group_seed"], run_seed=seed,
                   config_path=CONFIG_PATH, split_path=SPLIT_PATH,
                   y_true=y[te], y_pred=y_pred, y_prob=y_prob,
                   metrics=metrics, elapsed_s=time.time() - t0)
