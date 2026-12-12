"""
make_manifest.py  -  CSE-4876 final project

Records what each run actually did, so your tables can be rebuilt from files rather than
from memory, and so you can find your own mistakes.
Import it and call write_manifest() at the END of every training run.

    from make_manifest import write_manifest, save_predictions

    save_predictions(out_dir / "predictions.csv", sample_ids, y_true, y_pred, y_prob)
    write_manifest(
        out_dir       = out_dir,            # results/<run-id>/
        group_seed    = GROUP_SEED,         # the seed you were given
        run_seed      = seed,               # this repetition's seed
        config_path   = "configs/exp01.json",
        split_path    = "data/splits/test.json",
        y_true        = y_true,
        y_pred        = y_pred,
        y_prob        = y_prob,
        metrics       = {"accuracy": acc, "macro_f1": f1},
        elapsed_s     = time.time() - t0,
    )

You should never need to edit the output. It is written for you at the end of every run.
"""

import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


def sha256(path):
    """Hash a file, so the manifest names exactly which config and split were used."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    """Which version of your code produced this run."""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        sha = r.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (sha or "not-a-git-repository") + (" (uncommitted changes)" if dirty else "")
    except Exception:
        return "unavailable"


def package_versions():
    """Record every library whose version could change your numbers."""
    out = {}
    for name, mod in [("numpy", "numpy"), ("opencv", "cv2"), ("sklearn", "sklearn"),
                      ("scipy", "scipy"), ("torch", "torch"), ("matplotlib", "matplotlib")]:
        try:
            out[name] = __import__(mod).__version__
        except Exception:
            pass
    return out


def save_predictions(path, sample_ids, y_true, y_pred, y_prob=None):
    """One row per test sample. Your metrics are computed from this, so the two can never disagree."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(sample_ids) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("sample_ids, y_true and y_pred must be the same length")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "true_label", "predicted_label", "probability"])
        for i in range(len(y_true)):
            p = "" if y_prob is None else "%.6f" % float(y_prob[i])
            w.writerow([sample_ids[i], int(y_true[i]), int(y_pred[i]), p])
    return path


def write_manifest(out_dir, group_seed, run_seed, config_path, split_path,
                   y_true, y_pred, metrics, elapsed_s, y_prob=None, notes=""):
    """Write run_manifest.json. Call this at the end of every run."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # the confusion matrix as plain integers: it must sum to the test set size
    labels = sorted(set(int(v) for v in y_true) | set(int(v) for v in y_pred))
    cm = [[0] * len(labels) for _ in labels]
    index = {l: k for k, l in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        cm[index[int(t)]][index[int(p)]] += 1

    manifest = {
        "group_seed":    int(group_seed),
        "run_seed":      int(run_seed),
        "finished":      time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_clock_s":  round(float(elapsed_s), 2),
        "python":        sys.version.split()[0],
        "platform":      platform.platform(),
        "packages":      package_versions(),
        "git_commit":    git_commit(),
        "config_sha256": sha256(config_path),
        "split_sha256":  sha256(split_path),
        "n_test":        int(len(y_true)),
        "labels":        labels,
        "confusion_matrix": cm,
        "metrics":       {k: round(float(v), 6) for k, v in metrics.items()},
        "probe":         ([] if y_prob is None
                          else [round(float(p), 6) for p in list(y_prob)[:10]]),
        "notes":         notes,
    }

    # a manifest that contradicts itself is worse than none at all
    total = sum(sum(row) for row in cm)
    assert total == manifest["n_test"], "confusion matrix sums to %d, expected %d" % (total, manifest["n_test"])

    path = out_dir / "run_manifest.json"
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("wrote %s  (n_test=%d, %s)"
          % (path, manifest["n_test"],
             ", ".join("%s=%.4f" % (k, v) for k, v in manifest["metrics"].items())))
    return manifest


if __name__ == "__main__":
    # a self-test, so you can check the file works before wiring it into train.py
    import random
    tmp = Path("_manifest_selftest")
    tmp.mkdir(exist_ok=True)
    (tmp / "config.json").write_text(json.dumps({"lr": 0.001, "seed": 0}))
    (tmp / "split.json").write_text(json.dumps({"test": list(range(40))}))

    random.seed(0)
    ids = ["img_%03d" % i for i in range(40)]
    yt = [random.randint(0, 1) for _ in range(40)]
    yp = [v if random.random() > 0.25 else 1 - v for v in yt]
    pr = [random.random() for _ in range(40)]

    save_predictions(tmp / "predictions.csv", ids, yt, yp, pr)
    write_manifest(tmp, group_seed=417, run_seed=0,
                   config_path=tmp / "config.json", split_path=tmp / "split.json",
                   y_true=yt, y_pred=yp, y_prob=pr,
                   metrics={"accuracy": sum(a == b for a, b in zip(yt, yp)) / len(yt)},
                   elapsed_s=12.5)
    print("self-test passed. Delete the", tmp, "folder.")
