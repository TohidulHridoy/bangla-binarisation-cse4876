"""
preprocessing.py  -  EDITED BY OUR GROUP (one of the three template files we change).

The preprocessing ablation. Each entry turns one stored canvas (C x C, polarity as stored)
into the network input (SIZE x SIZE, uint8, ink BRIGHT on a dark background).

Every variant is built from four steps, so that each step can be removed on its own:

    P  polarity correction   flip images whose ink is lighter than the page     (Lab 2)
    E  enhancement            hist-eq, CLAHE, median, contrast stretch           (Labs 2-4)
    B  binarisation           global iterative, Otsu, Niblack, Sauvola, adaptive (Lab 7)
       + optional morphology  3x3 opening then closing                           (Lab 5)
    R  resize                 INTER_AREA to SIZE, then re-threshold binary masks (Lab 1)

All parameters are fixed here and were chosen before any test result was seen.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SIZE = 64          # network input
WIN = 41           # local window for Niblack / Sauvola / adaptive (about 2x the thickest stroke)
NIBLACK_K = 0.2
SAUVOLA_K, SAUVOLA_R = 0.2, 128
ADAPT_C = 10
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
cv2.setNumThreads(1)


# ---- P: polarity -------------------------------------------------------------
def is_inverted(g):
    """True if the page is dark and the ink light: most of the 4-px border lies below Otsu's threshold."""
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)
    border = np.r_[g[:4].ravel(), g[-4:].ravel(), g[:, :4].ravel(), g[:, -4:].ravel()]
    return (border <= t).mean() > 0.5


def fix_polarity(g):
    """Return the image with dark ink on a light page."""
    return 255 - g if is_inverted(g) else g


# ---- B: binarisation. Input: dark ink on light page. Output: True where ink. ---
def global_iterative(g):
    """Ridler-Calvard: threshold = mean of the two class means, iterated to convergence."""
    t = g.mean()
    for _ in range(100):
        lo, hi = g[g <= t], g[g > t]
        if not len(lo) or not len(hi):
            break
        new = (lo.mean() + hi.mean()) / 2
        if abs(new - t) < 0.5:
            break
        t = new
    return g <= t


def otsu(g):
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)
    return g <= t


def _local_stats(g):
    f = g.astype(np.float64)
    m = cv2.boxFilter(f, -1, (WIN, WIN), borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(f * f, -1, (WIN, WIN), borderType=cv2.BORDER_REFLECT)
    return m, np.sqrt(np.maximum(m2 - m * m, 0))


def niblack(g):
    m, s = _local_stats(g)
    return g < m - NIBLACK_K * s - 1e-6


def sauvola(g):
    m, s = _local_stats(g)
    return g <= m * (1 + SAUVOLA_K * (s / SAUVOLA_R - 1))


def adaptive(g):
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, WIN, ADAPT_C) > 0


def fixed127(g):
    """Fixed threshold after a 3x3 median filter, the main step of the earlier NumtaDB pipeline."""
    return cv2.medianBlur(g, 3) <= 127


def morph(mask):
    """Opening removes specks, closing fills pin-holes (Lab 5)."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, CROSS)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, CROSS) > 0


# ---- E: enhancement of grayscale (dark ink in, dark ink out) -------------------
def stretch(g):
    lo, hi = np.percentile(g, [1, 99])
    return (np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)


ENHANCE = {
    "none":    lambda g: g,
    "stretch": stretch,                                              # Lab 2
    "histeq":  cv2.equalizeHist,                                     # Lab 4
    "clahe":   lambda g: cv2.createCLAHE(2.0, (8, 8)).apply(g),      # Lab 4
    "median":  lambda g: cv2.medianBlur(g, 3),                       # Lab 3
}
BINARISE = {"global": global_iterative, "otsu": otsu, "niblack": niblack,
            "sauvola": sauvola, "adaptive": adaptive, "fixed127": fixed127}


# ---- R: resize ----------------------------------------------------------------
def resize_gray(g, size=SIZE, interp=cv2.INTER_AREA):
    return 255 - cv2.resize(g, (size, size), interpolation=interp)   # ink bright


def resize_mask(mask, size=SIZE, interp=cv2.INTER_AREA, rethreshold=True):
    out = cv2.resize(mask.astype(np.uint8) * 255, (size, size), interpolation=interp)
    return ((out > 127) * 255).astype(np.uint8) if rethreshold else out


def make_variant(binariser=None, enhance="none", polarity=True, use_morph=False,
                 size=SIZE, interp=cv2.INTER_AREA, rethreshold=True):
    """Build one preprocessing function from the four steps."""
    def fn(img):
        g = fix_polarity(img) if polarity else img
        g = ENHANCE[enhance](g)
        if binariser is None:
            return resize_gray(g, size, interp)
        mask = BINARISE[binariser](g)
        if use_morph:
            mask = morph(mask)
        return resize_mask(mask, size, interp, rethreshold)
    return fn


PREPROCESSING = {
    # grayscale inputs
    "raw":             make_variant(polarity=False),        # resize only, polarity as stored
    "gray":            make_variant(),
    "gray_stretch":    make_variant(enhance="stretch"),
    "gray_histeq":     make_variant(enhance="histeq"),
    "gray_clahe":      make_variant(enhance="clahe"),
    "gray_median":     make_variant(enhance="median"),
    # binarised inputs
    "fixed127":        make_variant("fixed127"),
    "global":          make_variant("global"),
    "otsu":            make_variant("otsu"),
    "niblack":         make_variant("niblack"),
    "sauvola":         make_variant("sauvola"),
    "adaptive":        make_variant("adaptive"),
    "otsu_morph":      make_variant("otsu", use_morph=True),
    "niblack_morph":   make_variant("niblack", use_morph=True),
    "adaptive_morph":  make_variant("adaptive", use_morph=True),
    # component ablation of our method (otsu): remove one step at a time
    "otsu_nopolarity": make_variant("otsu", polarity=False),
    "otsu_nearest":    make_variant("otsu", interp=cv2.INTER_NEAREST),
    "otsu_soft":       make_variant("otsu", rethreshold=False),
    "otsu_32px":       make_variant("otsu", size=32),
}


def apply_preprocessing(X, name):
    """Apply one named variant to every image (in parallel threads; OpenCV releases the GIL)."""
    if name not in PREPROCESSING:
        raise KeyError("unknown preprocessing %r. Known: %s" % (name, ", ".join(PREPROCESSING)))
    fn = PREPROCESSING[name]
    with ThreadPoolExecutor() as ex:
        return np.array(list(ex.map(fn, X, chunksize=256)))
