"""
analyse_results.py  -  ADDED BY OUR GROUP (not part of the given template).

Reads ONLY the results/<run>/ folders written by train.py (plus the data and split, for the
dataset table and the failure images) and writes everything the paper needs to paper/generated/:

    tables.tex             main table, preprocessing ablation, component ablation, per-source table,
                           dataset table
    stats.txt              paired t-tests against our method, per-source numbers, failure counts
    fig_ablation.pdf       preprocessing ablation, mean +- SD over seeds
    fig_confusion.pdf      confusion matrices (summed over seeds) of grayscale vs. our method
    fig_failures.png       the 50 most confident errors of our method (seed 0), with their group
    failure_groups.csv     those 50 errors, their measured properties and group, for manual checking

    python scripts/analyse_results.py
    python scripts/analyse_results.py --figures-only   (tables and figures from results/ only, no data needed)
"""
import csv
import json
import sys
from collections import defaultdict

import cv2
import numpy as np
from scipy import stats
from _setup import ROOT

OUT = ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
OURS = "exp01_ours"

NAMES = {
    "exp00_majority": "Majority class (trivial)",
    "exp00_logistic": "Otsu pixels + log.\\ reg.\\ (classical)",
    "exp00_resnet18": "ResNet-18, grayscale (published)",
    "exp04_resnet18_otsu": "ResNet-18 + Otsu",
    "exp01_ours": "SmallCNN + Otsu (ours)",
    "exp02_pre_raw": "Raw (no polarity fix)",
    "exp02_pre_gray": "Grayscale",
    "exp02_pre_gray_stretch": "Grayscale + contrast stretch",
    "exp02_pre_gray_histeq": "Grayscale + hist. equalisation",
    "exp02_pre_gray_clahe": "Grayscale + CLAHE",
    "exp02_pre_gray_median": "Grayscale + median 3x3",
    "exp02_pre_fixed127": "Median + fixed threshold 127",
    "exp02_pre_global": "Global iterative",
    "exp02_pre_niblack": "Niblack",
    "exp02_pre_sauvola": "Sauvola",
    "exp02_pre_adaptive": "Adaptive Gaussian",
    "exp02_pre_otsu_morph": "Otsu + morphology",
    "exp02_pre_niblack_morph": "Niblack + morphology",
    "exp02_pre_adaptive_morph": "Adaptive + morphology",
    "exp03_abl_otsu_nopolarity": "-- polarity correction",
    "exp03_abl_otsu_nearest": "-- INTER_AREA (nearest)",
    "exp03_abl_otsu_soft": "-- re-threshold after resize",
    "exp03_abl_otsu_32px": "-- 64 px (32 px instead)",
}
MAIN = ["exp00_majority", "exp00_logistic", "exp00_resnet18", "exp04_resnet18_otsu", OURS]
PRE = ["exp02_pre_raw", "exp02_pre_gray", "exp02_pre_gray_stretch", "exp02_pre_gray_histeq",
       "exp02_pre_gray_clahe", "exp02_pre_gray_median", "exp02_pre_fixed127", "exp02_pre_global",
       OURS, "exp02_pre_niblack", "exp02_pre_sauvola", "exp02_pre_adaptive",
       "exp02_pre_otsu_morph", "exp02_pre_niblack_morph", "exp02_pre_adaptive_morph"]
ABL = [OURS, "exp03_abl_otsu_nopolarity", "exp03_abl_otsu_nearest", "exp03_abl_otsu_soft",
       "exp03_abl_otsu_32px"]


# ---- read every run -------------------------------------------------------------------
runs = defaultdict(dict)                                   # name -> seed -> record
for d in sorted((ROOT / "results").glob("*/")):
    if not (d / "run_manifest.json").exists():
        continue
    cfg = json.load(open(d / "config.json"))
    man = json.load(open(d / "run_manifest.json"))
    rows = list(csv.DictReader(open(d / "predictions.csv")))
    t = np.array([int(r["true_label"]) for r in rows]); p = np.array([int(r["predicted_label"]) for r in rows])
    src = np.array([r["sample_id"].split("/")[0] for r in rows])
    runs[cfg["name"]][man["run_seed"]] = dict(m=man["metrics"], t=t, p=p, src=src, rows=rows, dir=d)
if not runs:
    raise SystemExit("no results yet: run scripts/train.py first")

KEYS = ["accuracy", "macro_f1"]
def arr(name, key):
    r = runs[name]; return np.array([r[s]["m"][key] for s in sorted(r)]) * 100
def cell(name, key):
    v = arr(name, key); return "$%.2f \\pm %.2f$" % (v.mean(), v.std())
def have(names):
    return [n for n in names if n in runs]

log = open(OUT / "stats.txt", "w")
def say(*a):
    print(*a); print(*a, file=log)

# ---- paired tests against our method ------------------------------------------------------
say("Paired t-tests against %s (accuracy, %%-points, same seeds)" % OURS)
pvals = {}
if OURS in runs:
    for n in sorted(runs):
        if n == OURS:
            continue
        common = sorted(set(runs[n]) & set(runs[OURS]))
        if len(common) < 2:
            continue
        a = np.array([runs[n][s]["m"]["accuracy"] for s in common]) * 100
        b = np.array([runs[OURS][s]["m"]["accuracy"] for s in common]) * 100
        diff = a - b
        p = stats.ttest_rel(a, b).pvalue if diff.std() > 0 else float("nan")
        pvals[n] = p
        say("  %-28s diff %+7.2f  sd %.2f  p = %.2g  (n=%d)" % (n, diff.mean(), diff.std(ddof=1), p, len(common)))

def pcell(n):
    if n == OURS or n not in pvals or np.isnan(pvals[n]):
        return "--"
    p = pvals[n]
    return "$<$0.001" if p < 0.001 else "%.3f" % p

# ---- per test source ---------------------------------------------------------------------
say("\nAccuracy per test source (mean +- SD over seeds)")
sources = sorted(set(np.concatenate([r["src"] for rr in runs.values() for r in rr.values()])))
per_src = {}
for n in sorted(runs):
    vals = {s: np.array([(r["p"][r["src"] == s] == r["t"][r["src"] == s]).mean() * 100 for r in runs[n].values()])
            for s in sources}
    per_src[n] = vals
    say("  %-28s " % n + "  ".join("%s %.2f+-%.2f" % (s, v.mean(), v.std()) for s, v in vals.items()))

# ---- LaTeX tables --------------------------------------------------------------------------
tex = open(OUT / "tables.tex", "w")
def table(label, caption, names, extra=True):
    names = have(names)
    tex.write("\\begin{table}[t]\n\\centering\n\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{%s}\n\\label{tab:%s}\n" % (caption, label))
    tex.write("\\begin{tabular}{lccc}\n\\hline\nMethod & Accuracy (\\%) & Macro-F1 (\\%) & $p$ \\\\\n\\hline\n")
    for n in names:
        name = NAMES.get(n, n).replace("_", "\\_")
        if n == OURS:
            name = "\\textbf{%s}" % name
        tex.write("%s & %s & %s & %s \\\\\n" % (name, cell(n, "accuracy"), cell(n, "macro_f1"), pcell(n)))
    tex.write("\\hline\n\\end{tabular}\n\\end{table}\n\n")

seeds_n = min(len(v) for v in runs.values())
table("main", "Main results on the unseen test sources. Mean $\\pm$ SD over %d seeds; $p$: paired $t$-test "
      "against our method." % seeds_n, MAIN)
table("pre", "Preprocessing ablation with SmallCNN fixed. Only the input representation changes.", PRE)
table("abl", "Component ablation: each row removes one step of our method.", ABL)

tex.write("\\begin{table}[t]\n\\centering\n\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{Accuracy (\\%) per unseen test source.}\n\\label{tab:src}\n")
tex.write("\\begin{tabular}{l%s}\n\\hline\nMethod & %s \\\\\n\\hline\n" % ("c" * len(sources), " & ".join("Source %s" % s for s in sources)))
for n in have(MAIN + ["exp02_pre_gray", "exp02_pre_gray_clahe", "exp02_pre_sauvola", "exp02_pre_adaptive"]):
    tex.write("%s & %s \\\\\n" % (NAMES.get(n, n), " & ".join("$%.1f \\pm %.1f$" % (v.mean(), v.std()) for v in per_src[n].values())))
tex.write("\\hline\n\\end{tabular}\n\\end{table}\n\n")

# ---- figures ---------------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
BLUE, ORANGE, SUB, GRID = "#257de0", "#f47230", "#666666", "#e6e6e6"

names = have(PRE)
if names:
    fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(names) + 0.7))
    means = {n: arr(n, "accuracy").mean() for n in names}
    lo = max(min(means.values()), np.percentile(list(means.values()), 25) - 2.5)   # zoom on the cluster
    lo = np.floor(lo * 2) / 2
    for i, n in enumerate(names):
        v = arr(n, "accuracy")
        col = ORANGE if n == OURS else BLUE
        if v.mean() < lo:                                      # off the scale: arrow and value
            ax.annotate("%.1f%%" % v.mean(), xy=(lo, i), xytext=(lo + 0.35, i), va="center", fontsize=6.5,
                        color=SUB, arrowprops=dict(arrowstyle="->", color=SUB, lw=0.8))
            continue
        ax.errorbar(v.mean(), i, xerr=v.std(), fmt="o", ms=4, color=col, ecolor=col, capsize=2,
                    markeredgecolor="white", markeredgewidth=0.5)
    if "exp02_pre_gray" in runs:
        ax.axvline(arr("exp02_pre_gray", "accuracy").mean(), color=SUB, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(lo, max(means.values()) + 0.4)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([NAMES[n] for n in names]); ax.invert_yaxis()
    ax.set_xlabel("Accuracy on unseen sources (%)"); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    plt.tight_layout(); plt.savefig(OUT / "fig_ablation.pdf"); plt.close()

SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f5f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
pair = have(["exp02_pre_gray", OURS])
if pair:
    from sklearn.metrics import confusion_matrix
    cms = {n: sum(confusion_matrix(r["t"], r["p"], labels=range(10)) for r in runs[n].values()) for n in pair}
    vmax = max((c - np.diag(np.diag(c))).max() for c in cms.values())
    fig, axs = plt.subplots(1, len(pair), figsize=(3.4 * len(pair) / 2 + 0.2, 1.9))
    axs = np.atleast_1d(axs)
    for a, n in zip(axs, pair):
        c = cms[n].astype(float); off = c.copy(); np.fill_diagonal(off, np.nan)
        a.imshow(off, cmap=SEQ, vmin=0, vmax=vmax)
        for i in range(10):
            for j in range(10):
                if i != j and c[i, j] > 0:
                    a.text(j, i, int(c[i, j]), ha="center", va="center", fontsize=4.2,
                           color="white" if c[i, j] > 0.55 * vmax else "#191919")
                elif i == j:
                    a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#efefef"))
        a.set_xticks(range(10)); a.set_yticks(range(10)); a.tick_params(length=0, labelsize=5.5)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_title("%s: %d errors" % (NAMES[n].replace(" (ours)", ""), int(np.nansum(off))), fontsize=7, loc="left")
        a.set_xlabel("Predicted", fontsize=6.5)
    axs[0].set_ylabel("True", fontsize=6.5)
    plt.tight_layout(); plt.savefig(OUT / "fig_confusion.pdf"); plt.close()

FIGURES_ONLY = "--figures-only" in sys.argv
if FIGURES_ONLY:
    tex.close()
    log.close()
    print("figures-only: wrote", OUT)
    raise SystemExit

# ---- dataset table (needs the data and the split) ------------------------------------------
sys.path.insert(0, str(ROOT / "src"))
from dataset import load_data, SOURCES
from preprocessing import apply_preprocessing, PREPROCESSING, fix_polarity, BINARISE

cfg = json.load(open(ROOT / "configs" / ("%s.json" % OURS)))
X, y, g, ids = load_data(cfg)
split = json.load(open(ROOT / "data" / "splits" / "split.json"))
side = np.full(len(y), "", dtype=object)
for k in ("train", "val", "test"):
    side[split[k]] = k
ORIGIN = {"a": "BHDDB", "b": "B101DB", "c": "OngkoDB", "d": "ISRT/DU", "e": "BanglaLekha"}
say("\nDataset: per source")
tex.write("\\begin{table}[t]\n\\centering\n\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{Data used: NumtaDB training sources. The split unit is the source.}\n"
          "\\label{tab:data}\n\\begin{tabular}{llrcl}\n\\hline\nSource & Origin & Images & Per class & Split \\\\\n\\hline\n")
for k, s in enumerate(SOURCES):
    m = g == k
    if not m.any():
        continue
    sd = sorted(set(side[m]))
    counts = np.bincount(y[m], minlength=10)
    say("  %s %-12s n=%5d  split=%s  per class min %d max %d" % (s, ORIGIN[s], m.sum(), "/".join(sd), counts.min(), counts.max()))
    tex.write("%s & %s & %d & %d--%d & %s \\\\\n" % (s, ORIGIN[s], m.sum(), counts.min(), counts.max(), "/".join(sd)))
tex.write("\\hline\n\\end{tabular}\n\\end{table}\n")
tex.close()
cls = np.bincount(y, minlength=10)
say("  all classes: %s" % cls.tolist())
say("  train %d / val %d / test %d images" % (len(split["train"]), len(split["val"]), len(split["test"])))

# ---- failure analysis: the 50 most confident errors of our method, seed 0 ------------------------
if OURS in runs:
    s0 = sorted(runs[OURS])[0]
    r = runs[OURS][s0]
    prob = np.array([float(x["probability"]) for x in r["rows"]])
    wrong = np.where(r["p"] != r["t"])[0]
    worst = wrong[np.argsort(-prob[wrong])][:50]
    index = {sid: i for i, sid in enumerate(ids)}
    take = [index[r["rows"][k]["sample_id"]] for k in worst]
    small = apply_preprocessing(X[take], cfg["preprocessing"])
    groups, recs = defaultdict(int), []
    for k, i, im in zip(worst, take, small):
        ink = im > 0                                   # what the network actually saw
        area = ink.mean()
        ys, xs = np.nonzero(ink)
        bbox = max(ys.max() - ys.min(), xs.max() - xs.min()) / ink.shape[0] if len(ys) else 0
        edge = ink[:2].any() or ink[-2:].any() or ink[:, :2].any() or ink[:, -2:].any()
        n, lab, st, _ = cv2.connectedComponentsWithStats((im > 0).astype(np.uint8))
        parts = int((st[1:, cv2.CC_STAT_AREA] >= 6).sum())
        if area < 0.015 or bbox < 0.35:
            grp = "small or faint digit"
        elif edge:
            grp = "digit cut by the cell border"
        elif parts >= 3:
            grp = "strokes broken by thresholding"
        else:
            grp = "clean shape, confused with a look-alike digit"
        groups[grp] += 1
        recs.append(dict(sample_id=ids[i], true=int(r["t"][k]), predicted=int(r["p"][k]), confidence=round(prob[k], 4),
                         ink_fraction=round(float(area), 4), bbox_fraction=round(float(bbox), 3),
                         touches_border=bool(edge), components=parts, group=grp, manual_check=""))
    with open(OUT / "failure_groups.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
    say("\nFailure analysis: %d errors of %d test images (seed %d); 50 most confident:" % (len(wrong), len(r["t"]), s0))
    for k_, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        say("  %-48s %2d" % (k_, v))
    pairs = defaultdict(int)
    for rec in recs:
        pairs[(rec["true"], rec["predicted"])] += 1
    say("  most frequent (true, predicted) pairs: %s" % sorted(pairs.items(), key=lambda kv: -kv[1])[:5])
    fig, axs = plt.subplots(5, 10, figsize=(7.0, 4.4))
    for a in axs.ravel():
        a.axis("off")
    short = {"small or faint digit": "small", "digit cut by the cell border": "border",
             "strokes broken by thresholding": "broken", "clean shape, confused with a look-alike digit": "shape"}
    for a, rec, im in zip(axs.ravel(), recs, small):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title("%d$\\to$%d %s" % (rec["true"], rec["predicted"], short[rec["group"]]), fontsize=5.5)
    plt.tight_layout(pad=0.2); plt.savefig(OUT / "fig_failures.png", dpi=220); plt.close()

log.close()
print("\nwrote", OUT)
