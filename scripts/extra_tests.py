"""Paired t-tests between pairs of configs other than "x vs. our method".

Reads only results/ (no data needed) and writes paper/generated/extra_tests.txt.
Every comparison in the paper that is not against our method comes from here.

    python scripts/extra_tests.py
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

# (a, b): the test reports a - b
PAIRS = [
    ("exp04_resnet18_otsu", "exp00_resnet18"),
    ("exp02_pre_raw", "exp02_pre_gray"),
    ("exp02_pre_gray_stretch", "exp02_pre_gray"),
    ("exp02_pre_gray_clahe", "exp02_pre_gray"),
    ("exp02_pre_gray_median", "exp02_pre_gray"),
    ("exp02_pre_fixed127", "exp02_pre_gray"),
    ("exp02_pre_global", "exp02_pre_gray"),
    ("exp01_ours", "exp02_pre_gray"),
    ("exp02_pre_niblack", "exp02_pre_gray"),
    ("exp02_pre_sauvola", "exp02_pre_gray"),
    ("exp02_pre_adaptive", "exp02_pre_gray"),
    ("exp03_abl_otsu_soft", "exp02_pre_gray"),
    ("exp02_pre_sauvola", "exp02_pre_global"),
    ("exp02_pre_niblack_morph", "exp02_pre_niblack"),
    ("exp02_pre_adaptive_morph", "exp02_pre_adaptive"),
]


def accuracy_by_seed(name):
    acc = {}
    for d in (ROOT / "results").glob(name + "_seed*"):
        man = d / "run_manifest.json"
        if man.exists():
            m = json.load(open(man))
            acc[m["run_seed"]] = m["metrics"]["accuracy"] * 100
    return acc


lines = ["Paired t-tests over run seeds (accuracy, %-points, a - b)", ""]
for a, b in PAIRS:
    A, B = accuracy_by_seed(a), accuracy_by_seed(b)
    seeds = sorted(set(A) & set(B))
    if len(seeds) < 2:
        lines.append("  %-26s - %-24s  not enough seeds" % (a, b))
        continue
    x = np.array([A[s] for s in seeds]); y = np.array([B[s] for s in seeds])
    d = x - y
    p = stats.ttest_rel(x, y).pvalue if d.std() > 0 else float("nan")
    lines.append("  %-26s - %-24s  diff %+6.2f  sd %.2f  p = %.2g  (n=%d)"
                 % (a, b, d.mean(), d.std(ddof=1), p, len(seeds)))

text = "\n".join(lines) + "\n"
print(text, end="")
(OUT / "extra_tests.txt").write_text(text)
