# Does Binarisation Help Bangla Handwritten Digit Recognition on Unseen Sources?

**Course:** CSE-4876 Pattern Recognition and Image Processing Lab, Section 8DM, IIUC
**Group:** Tohidul Islam Hridoy, Fahim Shariar, Md. Amran Chowdhury _(add matric numbers)_
**Supervisor:** Monir Ahmad
**Topic:** Project 3 from *Twenty Model-Building Projects* _(write the exact title you registered)_
**Group seed:** `0` _(replace with the number you were given, in every file in `configs/`, before running anything)_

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
With group seed 0 the split is **train = c, d, e** and **test = a, b** (5 groups give 3 train, 0 val, 2 test).

## Results tables

Every number below comes from `python scripts/make_tables.py` and
`python scripts/analyse_results.py`. Mean ± SD over 5 seeds, accuracy on the unseen test sources.

**Main table** (three baselines and our method)

| Method | Config | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|
| Majority class (trivial) | `exp00_majority` | | |
| Otsu + 16×16 pixels + logistic regression (classical, course) | `exp00_logistic` | | |
| ResNet-18, grayscale (published, run by us) | `exp00_resnet18` | | |
| ResNet-18 + Otsu | `exp04_resnet18_otsu` | | |
| **SmallCNN + Otsu (ours)** | `exp01_ours` | | |

**Preprocessing ablation** (SmallCNN fixed, only the input changes)

| Input | Lab | Config | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|---|
| Raw (resize only) | 1 | `exp02_pre_raw` | | |
| Grayscale (polarity fixed) | 2 | `exp02_pre_gray` | | |
| + contrast stretch | 2 | `exp02_pre_gray_stretch` | | |
| + histogram equalisation | 4 | `exp02_pre_gray_histeq` | | |
| + CLAHE | 4 | `exp02_pre_gray_clahe` | | |
| + median 3×3 | 3 | `exp02_pre_gray_median` | | |
| Median + fixed threshold 127 | 3, 7 | `exp02_pre_fixed127` | | |
| Global iterative | 7 | `exp02_pre_global` | | |
| Otsu | 7 | `exp01_ours` | | |
| Niblack | 7 | `exp02_pre_niblack` | | |
| Sauvola | 7 | `exp02_pre_sauvola` | | |
| Adaptive Gaussian | 7 | `exp02_pre_adaptive` | | |
| Otsu / Niblack / Adaptive + morphology | 5 | `exp02_pre_*_morph` | | |

**Component ablation** (remove one step of our method at a time)

| Removed | Config | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|
| nothing (our method) | `exp01_ours` | | |
| polarity correction | `exp03_abl_otsu_nopolarity` | | |
| INTER_AREA resize (use nearest) | `exp03_abl_otsu_nearest` | | |
| re-threshold after resize | `exp03_abl_otsu_soft` | | |
| 64 px input (use 32 px) | `exp03_abl_otsu_32px` | | |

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
| `scripts/analyse_results.py`, `run_all.sh` | **added**: per-source table, paired t-tests, failure grouping, figures |

The given scripts (`prepare_data.py`, `make_splits.py`, `train.py`, `evaluate.py`,
`make_tables.py`) are unchanged.

## Who owned what

| Member | Owns |
|---|---|
| _(name)_ | **Data:** NumtaDB download, licence, labels, the source-grouped split |
| _(name)_ | **Pipeline:** repository, `src/`, configs, seeds, `run_all.sh` |
| _(name)_ | **Experiments and writing:** running the grid, tables, failure analysis, paper |

## Use of AI

We used an AI assistant (Claude) to help write code and to improve the English of the report.
All experiments were run by us and every number comes from the files in `results/`.

## Layout

```
configs/     one JSON per experiment (our experiment log)
data/        raw data NOT committed; data/README.md and data/splits/ are
src/         dataset.py, preprocessing.py, model.py (edited) + given helpers
scripts/     given scripts + analyse_results.py (added)
results/     one folder per run, written by train.py
notebooks/   run_on_colab.ipynb (runs the scripts; produces no numbers itself)
paper/       LaTeX source, figures, compiled PDF; paper/generated/ is written by the scripts
```
