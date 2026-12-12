"""
evaluate.py  -  GIVEN. Do not edit.

Re-checks your own results the way they will be checked when you submit, and prints
the confusion matrix and your fifty worst mistakes for the failure analysis section.

    python scripts/evaluate.py results/exp01_baseline_seed0
"""
import csv, json, sys
import numpy as np
from _setup import ROOT
from metrics import compute_metrics
from sklearn.metrics import confusion_matrix

d = ROOT / sys.argv[1] if not sys.argv[1].startswith("/") else sys.argv[1]
rows = list(csv.DictReader(open("%s/predictions.csv" % d)))
man  = json.load(open("%s/run_manifest.json" % d))

y_true = np.array([int(r["true_label"]) for r in rows])
y_pred = np.array([int(r["predicted_label"]) for r in rows])
prob   = np.array([float(r["probability"]) if r["probability"] else np.nan for r in rows])

print("rows in predictions.csv : %d" % len(rows))
print("n_test in manifest      : %d  -> %s"
      % (man["n_test"], "OK" if len(rows) == man["n_test"] else "MISMATCH"))

recomputed = compute_metrics(y_true, y_pred)
print("\n%-12s %12s %12s" % ("metric", "in manifest", "recomputed"))
ok = True
for k, v in recomputed.items():
    claimed = man["metrics"].get(k)
    match = claimed is not None and abs(claimed - v) < 1e-5
    ok &= match
    print("%-12s %12.6f %12.6f  %s" % (k, claimed if claimed is not None else float('nan'),
                                       v, "OK" if match else "MISMATCH"))
print("\nverdict:", "consistent" if ok else "INCONSISTENT - do not submit this")

print("\nconfusion matrix (rows = true, cols = predicted)")
print(confusion_matrix(y_true, y_pred))

if not np.isnan(prob).all():
    wrong = np.where(y_pred != y_true)[0]
    worst = wrong[np.argsort(-np.abs(prob[wrong] - 0.5))][:50]
    print("\n%d wrong out of %d. The 10 most confident mistakes:" % (len(wrong), len(rows)))
    for i in worst[:10]:
        print("   %-28s true %d  predicted %d  p=%.3f"
              % (rows[i]["sample_id"], y_true[i], y_pred[i], prob[i]))
    print("\nOpen these images. Section 8 of the instructions: sort them into groups and count them.")
