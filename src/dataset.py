"""
dataset.py  -  EDITED BY OUR GROUP (one of the three template files we change).

load_data() returns the NumtaDB handwritten Bangla digit images, their labels and a GROUP id.

Our group is the SOURCE (collection site) of each image.
---------------------------------------------------------
NumtaDB was assembled from six independent collections, each with its own forms, pens,
scanner and contributors. Its five labelled training sets are used here:

    a  BHDDB     b  B101DB     c  OngkoDB     d  ISRT/DU     e  BanglaLekha-Isolated (digits)

Images from one source share paper colour, contrast, stroke width and scanner noise, so a
model can recognise the source instead of the digit. The course rule for "images from a few
sites" is to group by the site, and that is what we do: every image of one source lands on
the same side of the split. The test set therefore contains sources the model has never seen.

Everything here is deterministic and independent of the group seed, so every config sees
exactly the same samples in exactly the same order (the split file indexes into this order).
"""

import glob
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["a", "b", "c", "d", "e"]


def numta_root(config):
    """Where NumtaDB lives: config 'numta_dir', $NUMTA_DIR, data/numta, or a Kaggle download."""
    for d in (config.get("numta_dir"), os.environ.get("NUMTA_DIR"), ROOT / "data" / "numta"):
        if d and Path(d).exists():
            return Path(d)
    import kagglehub                                     # pip install kagglehub
    return Path(kagglehub.dataset_download("BengaliAI/numta"))


def to_canvas(img, size):
    """Longest side -> size (INTER_AREA when shrinking, Lab 1), pad to a square with the border colour."""
    h, w = img.shape
    k = size / max(h, w)
    if k != 1:
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    h, w = img.shape
    if h != w:
        top, left = (size - h) // 2, (size - w) // 2
        border = np.r_[img[0], img[-1], img[:, 0], img[:, -1]]
        img = cv2.copyMakeBorder(img, top, size - h - top, left, size - w - left,
                                 cv2.BORDER_CONSTANT, value=int(np.median(border)))
    return img


def _read_source(root, s, cap):
    csvs = glob.glob(str(root / "**" / ("training-%s.csv" % s)), recursive=True)
    assert csvs, "training-%s.csv not found under %s" % (s, root)
    df = pd.read_csv(csvs[0])
    df = df[[c for c in df.columns if c.lower() in ("filename", "digit")]]
    df.columns = [c.lower() for c in df.columns]
    files = {os.path.basename(p): p
             for p in glob.glob(str(root / "**" / ("training-%s" % s) / "**" / "*.*"), recursive=True)}
    df["path"] = df.filename.map(files)
    df = df.dropna(subset=["path"])
    # a fixed sample, the same for every config and every group seed
    return df.sample(min(len(df), cap), random_state=0).reset_index(drop=True)


def load_data(config):
    """
    Return (X, y, g, sample_ids).

        X          : (n, C, C) uint8 grayscale canvases, C = config["canvas"] (default 180).
                     Polarity is left as stored: correcting it is part of preprocessing,
                     so that its effect can be ablated.
        y          : digit labels 0..9
        g          : source index 0..4 (a..e)  <- the group
        sample_ids : "<source>/<file name>"
    """
    size = int(config.get("canvas", 180))
    cap = int(config.get("max_per_source", 6000))
    sources = config.get("sources", SOURCES)

    cache = ROOT / "data" / "cache" / ("numta_%s_cap%d_c%d.npz" % ("".join(sources), cap, size))
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["y"], d["g"], list(d["ids"])

    root = numta_root(config)
    X, y, g, ids, keys = [], [], [], [], []
    for k, s in enumerate(sources):
        df = _read_source(root, s, cap)
        for f, digit, p in zip(df.filename, df.digit, df.path):
            img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue                                   # unreadable file
            img = to_canvas(img, size)
            X.append(img); y.append(int(digit)); g.append(SOURCES.index(s))
            ids.append("%s/%s" % (s, f)); keys.append(hashlib.md5(img.tobytes()).hexdigest())

    # pixel-identical images: keep one copy, and drop any image that appears with two labels
    df = pd.DataFrame({"key": keys, "y": y})
    conflicting = df.groupby("key").y.transform("nunique") > 1
    keep = (~conflicting & ~df.duplicated("key")).values
    X, y, g = np.array(X)[keep], np.array(y)[keep], np.array(g)[keep]
    ids = [i for i, k in zip(ids, keep) if k]
    print("load_data: dropped %d duplicate or conflicting images" % (~keep).sum())

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, y=y, g=g, ids=np.array(ids))
    return X, y, g, ids
