# Does Binarisation Help Bangla Handwritten Digit Recognition on Unseen Sources?

**Course:** CSE-4876 Pattern Recognition and Image Processing Lab, Section 8DM, IIUC
**Group:** Tohidul Islam Hridoy (ID: C231134), Fahim Shariar (ID: C231131), Md. Amran Chowdhury (ID: C231125)
**Supervisor:** Md Sadman Hafiz
**Topic:** Project 3 from *Twenty Model-Building Projects*: *Binarisation choice in Bangla handwritten character recognition*
**Group seed:** `514`

**Our claim, in one sentence:** When the test digits come from collection sites never seen in
training, binarising the image with Otsu's method before a small CNN gives higher accuracy than
feeding the CNN the grayscale image.

The answer could be **no**: the CNN may learn to ignore paper texture by itself, or thresholding
may delete strokes it needs. Either outcome is reported.

---

## Feasibility note (step 2)

* **Prior work.** Bangla digit recognisers report high accuracy on NumtaDB, but the effect of
  binarisation is rarely isolated, and splits are usually random rather than by source.
* **Data.** NumtaDB (Alam et al., 2018), downloaded from Kaggle (`BengaliAI/numta`). See
  [`data/README.md`](data/README.md) for the source, licence and class distribution.
* **Simplest baseline.** The majority-class and Otsu + logistic-regression baselines run in seconds.

## The split (step 4)

NumtaDB is built from five labelled collections (sources **a**–**e**), each from different
contributors, forms and scanners. Images from one source share paper colour, contrast and noise,
so the **group is the source**: `src/dataset.py` sets `g` = source, and the given
`scripts/make_splits.py` keeps every source on one side and asserts that none straddles.
With our group seed (514) the split is **train = a, c, e** and **test = b, d** (5 groups give 3 train, 0 val, 2 test).

## Results tables

Every number below comes from `python scripts/make_tables.py` and
`python scripts/analyse_results.py`. Mean ± SD over 5 seeds, accuracy on the unseen test sources.

**Main table** (three baselines and our method)

| Method | Config | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|
| Majority class (trivial) | `exp00_majority` | 10.20 ± 0.00 | 1.85 ± 0.00 |
| Otsu + 16×16 pixels + logistic regression (classical, course) | `exp00_logistic` | 38.17 ± 0.00 | 37.32 ± 0.00 |
| ResNet-18, grayscale (published, run by us) | `exp00_resnet18` | 99.30 ± 0.05 | 99.30 ± 0.05 |
| ResNet-18 + Otsu | `exp04_resnet18_otsu` | 99.22 ± 0.07 | 99.22 ± 0.07 |
| **SmallCNN + Otsu (ours)** | `exp01_ours` | 98.70 ± 0.05 | 98.70 ± 0.05 |

**Preprocessing ablation** (SmallCNN fixed, only the input changes)

| Input | Lab | Config | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|---|
| Raw (resize only) | 1 | `exp02_pre_raw` | 98.06 ± 0.14 | 98.06 ± 0.14 |
| Grayscale (polarity fixed) | 2 | `exp02_pre_gray` | 97.96 ± 0.09 | 97.96 ± 0.09 |
| + contrast stretch | 2 | `exp02_pre_gray_stretch` | 98.00 ± 0.14 | 98.00 ± 0.14 |
| + histogram equalisation | 4 | `exp02_pre_gray_histeq` | 69.18 ± 0.85 | 68.92 ± 0.81 |
| + CLAHE | 4 | `exp02_pre_gray_clahe` | 98.22 ± 0.13 | 98.21 ± 0.13 |
| + median 3×3 | 3 | `exp02_pre_gray_median` | 97.91 ± 0.12 | 97.90 ± 0.12 |
| Median + fixed threshold 127 | 3, 7 | `exp02_pre_fixed127` | 96.54 ± 0.14 | 96.53 ± 0.14 |
| Global iterative | 7 | `exp02_pre_global` | 98.68 ± 0.02 | 98.68 ± 0.02 |
| Otsu | 7 | `exp01_ours` | 98.70 ± 0.05 | 98.70 ± 0.05 |
| Niblack | 7 | `exp02_pre_niblack` | 97.55 ± 0.15 | 97.55 ± 0.15 |
| Sauvola | 7 | `exp02_pre_sauvola` | 98.61 ± 0.03 | 98.61 ± 0.03 |
| Adaptive Gaussian | 7 | `exp02_pre_adaptive` | 98.51 ± 0.05 | 98.51 ± 0.05 |
| Otsu + morphology | 5 | `exp02_pre_otsu_morph` | 98.65 ± 0.09 | 98.65 ± 0.09 |
| Niblack + morphology | 5 | `exp02_pre_niblack_morph` | 97.50 ± 0.08 | 97.50 ± 0.08 |
| Adaptive + morphology | 5 | `exp02_pre_adaptive_morph` | 98.57 ± 0.10 | 98.57 ± 0.10 |

**Component ablation** (remove one step of our method at a time)

| Removed | Config | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|
| nothing (our method) | `exp01_ours` | 98.70 ± 0.05 | 98.70 ± 0.05 |
| polarity correction | `exp03_abl_otsu_nopolarity` | 98.57 ± 0.10 | 98.58 ± 0.10 |
| INTER_AREA resize (use nearest) | `exp03_abl_otsu_nearest` | 98.68 ± 0.05 | 98.67 ± 0.04 |
| re-threshold after resize | `exp03_abl_otsu_soft` | 98.87 ± 0.09 | 98.87 ± 0.09 |
| 64 px input (use 32 px) | `exp03_abl_otsu_32px` | 96.71 ± 0.03 | 96.70 ± 0.03 |

**Main findings.** Otsu lifts SmallCNN from 97.96% (grayscale) to 98.70% (paired t-test over seeds, p < 0.001). Global, Otsu and Sauvola are within 0.1 points of each other; Niblack, the fixed threshold and histogram equalisation (69.18%) hurt. The pretrained ResNet-18 is best (99.30%) and Otsu does not help it (99.22%, p = 0.24). p-values against our method are in `paper/generated/stats.txt`; the other comparisons are in `paper/generated/extra_tests.txt`.

**Failure analysis:** the 50 most confident errors of our method, grouped and counted, are in
`paper/generated/stats.txt`, `failure_groups.csv` and `fig_failures.png`.

---

## How to reproduce

You need a GPU for the CNNs. A free Google Colab T4 runs everything in about 2–3 hours.

**On Colab:** open [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) and run its cells.

**On your own machine:**

```bash
pip install -r requirements.txt
# NumtaDB is downloaded automatically with kagglehub on first use.
# Or download it yourself and set:  export NUMTA_DIR=/path/to/numta

python scripts/prepare_data.py  configs/exp01_ours.json     # check the data loads
python scripts/make_splits.py   configs/exp01_ours.json     # split by source, once
python scripts/train.py         configs/exp01_ours.json     # run every seed of one config
python scripts/evaluate.py      results/exp01_ours_seed0    # check one run
python scripts/make_tables.py                               # the paper tables
python scripts/analyse_results.py                           # extra tables, tests, figures
python scripts/extra_tests.py                               # paired tests between other config pairs

bash run_all.sh                                             # or: everything above, every config
```

`run_all.sh` skips any config that already has results for every seed, so it can be restarted.

## What we changed in the template

| File | Change |
|---|---|
| `src/dataset.py` | loads NumtaDB sources a–e, square 180×180 canvases, **group = source**, removes duplicates |
| `src/preprocessing.py` | 19 variants built from polarity fix, enhancement, binarisation, morphology, resize |
| `src/model.py` | majority, logistic regression on pixels, ResNet-18 and SmallCNN (PyTorch) |
| `configs/` | one JSON per experiment, 23 in total |
| `scripts/analyse_results.py`, `scripts/extra_tests.py`, `run_all.sh` | **added**: per-source table, paired t-tests, failure grouping, figures |

The given scripts (`prepare_data.py`, `make_splits.py`, `train.py`, `evaluate.py`,
`make_tables.py`) are unchanged.

## Who owned what

| Member | Owns |
|---|---|
| Md. Amran Chowdhury | **Data:** NumtaDB download, licence, labels, the source-grouped split |
| Tohidul Islam Hridoy | **Pipeline:** repository, `src/`, configs, seeds, `run_all.sh` |
| Fahim Shariar | **Experiments and writing:** running the grid, tables, failure analysis, paper |

## Use of AI

We used an AI assistant (Claude) to help write code and to improve the English of the report.
All experiments were run by us and every number comes from the files in `results/`.

## Layout

```
configs/     one JSON per experiment (our experiment log)
data/        raw data NOT committed; data/README.md and data/splits/ are
src/         dataset.py, preprocessing.py, model.py (edited) + given helpers
scripts/     given scripts + analyse_results.py, extra_tests.py (added)
results/     one folder per run, written by train.py
notebooks/   run_on_colab.ipynb (runs the scripts; produces no numbers itself)
paper/       LaTeX source, figures, compiled PDF; paper/generated/ is written by the scripts
```
