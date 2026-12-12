# data/

**Raw data is not committed.**

## Source

**NumtaDB: Assembled Bengali Handwritten Digits** (Alam, Reasat, Doha and Humayun, 2018,
arXiv:1806.02452). Downloaded from Kaggle: <https://www.kaggle.com/datasets/BengaliAI/numta>.

`src/dataset.py` downloads it automatically with `kagglehub` on first use. To use a copy you
downloaded yourself, unzip it and set `NUMTA_DIR=/path/to/it` (or put it in `data/numta/`).

* **Licence:** CC BY-SA 4.0 (as shown on the Kaggle dataset page)
* **Downloaded:** 12 December 2026, with `kagglehub` on Google Colab

## What we use

The five labelled training sets, which come from different collections (our split groups):

| Source | Original collection | Used |
|---|---|---|
| a | BHDDB | up to 6,000 images |
| b | B101DB | all (359) |
| c | OngkoDB | up to 6,000 |
| d | ISRT/DU | up to 6,000 |
| e | BanglaLekha-Isolated (digits, already binary, light ink on dark) | up to 6,000 |

The sample is drawn once with a fixed random state (0), independent of the group seed.
Pixel-identical duplicates are kept once, and any image that appears with two different labels
is dropped. The exact counts and the class distribution per source are printed by
`python scripts/prepare_data.py configs/exp01_ours.json` and written to
`paper/generated/stats.txt` by `scripts/analyse_results.py`.

`data/splits/split.json` **is** committed: it is part of our evidence.
