"""
make_tables.py  -  GIVEN. Do not edit.

Reads every results/<run-id>/ folder and prints your paper tables, grouped by
experiment name, with mean and standard deviation over seeds, plus the LaTeX.

    python scripts/make_tables.py

The rule from section 6.1 of the instructions: if what this prints disagrees with
your paper, your paper is wrong.
"""
import json
from collections import defaultdict
import numpy as np
from _setup import ROOT

runs = defaultdict(list)
for d in sorted((ROOT / "results").glob("*/")):
    man = d / "run_manifest.json"
    if not man.exists():
        print("skipping %s: no run_manifest.json" % d.name); continue
    m = json.load(open(man))
    runs[json.load(open(d / "config.json"))["name"]].append(m)

if not runs:
    raise SystemExit("no results found. Run scripts/train.py first.")

KEYS = ["accuracy", "macro_f1", "precision", "recall"]
print("%-28s %6s " % ("experiment", "seeds") + " ".join("%18s" % k for k in KEYS))
print("-" * (36 + 19 * len(KEYS)))

rows = []
for name, ms in sorted(runs.items()):
    cell = []
    for k in KEYS:
        v = np.array([m["metrics"][k] for m in ms])
        cell.append((v.mean(), v.std()))
    rows.append((name, len(ms), cell))
    print("%-28s %6d " % (name, len(ms))
          + " ".join("%10.4f ± %.4f" % c for c in cell))

print("\n% ---- paste into your paper ----")
print("\\begin{table}[t]\n\\centering\n\\caption{Results. Mean $\\pm$ standard deviation over seeds.}")
print("\\label{tab:results}\n\\begin{tabular}{l" + "c" * len(KEYS) + "}\n\\hline")
print("Method & " + " & ".join(k.replace("_", " ").title() for k in KEYS) + " \\\\\n\\hline")
for name, n, cell in rows:
    print("%s & " % name.replace("_", " ")
          + " & ".join("$%.4f \\pm %.4f$" % c for c in cell) + " \\\\")
print("\\hline\n\\end{tabular}\n\\end{table}")

seeds_per = {n: len(ms) for n, ms in runs.items()}
if min(seeds_per.values()) < 5:
    print("\nWARNING: at least one experiment has fewer than 5 seeds: %s"
          % {k: v for k, v in seeds_per.items() if v < 5})
