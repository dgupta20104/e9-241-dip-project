"""Step 1b — Adaptive (local) Otsu thresholding, written from scratch.

Otsu's threshold is computed on block x block windows centred on a grid
(stride = block // 2), using `otsu_threshold` from `src/pipeline/thresholding.py`,
and bilinearly interpolated to a per-pixel threshold map T; a pixel is ink
if  I <= T. Otsu always splits a window in two, so a window counts only if
its class means differ by >= C and the dark class is a minority
(<= INK_FRAC_MAX); otherwise (blank paper, shadow edge, texture) the window
is all paper (threshold = its darkest pixel - 1). No morphology, no global
cutoff (tested: on phone photos any global T_g that removes false ink also
removes real writing). Block size and C are estimated per image
(block = odd(8 w), C = 4 sigma_n).
Specs: `Claude Chat Memory/Adaptive_Thresholding.md` (written for adaptive mean),
`Claude Chat Memory/Global_Threshold_Selection.md` (per-tile contrast gate).

Pipeline entry point: `run_adaptive(img_or_path, return_params=True)` ->
(uint8 binary with ink = 255, params incl. stroke width "stroke_w").
Parameters are always estimated per image.
"""

import math

import cv2
import numpy as np

from src.pipeline.thresholding import otsu_binarize, otsu_threshold


def odd(n):
    """Round to the nearest odd integer >= 3."""
    n = int(round(n))
    return max(3, n if n % 2 else n + 1)


# ---- Frozen parameters (from the sweep in notebooks/02_adaptive_thresholding.ipynb)
HEIGHT = 1000              # image height after resizing (px)
BLUR_SIGMA = 1.0           # light Gaussian pre-blur
STROKE_W = 4               # stroke width at HEIGHT (px), eye-checked
BLOCK = odd(8 * STROKE_W)  # 33: block ~ 8 x stroke width
C = 9                      # ~4 x blank-paper std (2.4)
INK_FRAC_MAX = 0.35        # adaptive Otsu: max dark-class fraction of a valid window


# ---- Preprocessing ---------------------------------------------------------
def to_gray(img):
    """BGR -> luminance 0.299 R + 0.587 G + 0.114 B (uint8)."""
    if img.ndim == 2:
        return img
    gray = img[..., :3].astype(np.float64) @ np.array([0.114, 0.587, 0.299])
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def gaussian_blur(gray, sigma=BLUR_SIGMA):
    """Separable Gaussian blur (size 2*ceil(3 sigma)+1, reflect borders) -> uint8."""
    r = math.ceil(3 * sigma)
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    k /= k.sum()
    img = gray.astype(np.float64)
    for axis in (1, 0):                                   # rows, then columns
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(img, pad, mode="reflect")
        n = img.shape[axis]
        img = sum(kv * p.take(range(i, i + n), axis=axis) for i, kv in enumerate(k))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def prepare(img_or_path, height=HEIGHT, blur_sigma=BLUR_SIGMA):
    """Path or array -> grayscale -> resize to fixed height -> light blur (uint8)."""
    img = img_or_path
    if not isinstance(img, np.ndarray):
        img = cv2.imread(str(img_or_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_or_path}")
    gray = to_gray(img)
    h, w = gray.shape
    if h != height:
        interp = cv2.INTER_AREA if height < h else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (max(1, round(w * height / h)), height), interpolation=interp)
    return gaussian_blur(gray, blur_sigma) if blur_sigma > 0 else gray


# ---- Local statistics (integral image; used only for the noise estimate) ----
def local_mean(gray, block):
    """Box mean over block x block via an int64 integral image (reflect padding)."""
    if block < 3 or block % 2 == 0:
        raise ValueError(f"block must be odd and >= 3, got {block}")
    r = block // 2
    p = np.pad(gray.astype(np.int64), r, mode="reflect")
    ii = np.zeros((p.shape[0] + 1, p.shape[1] + 1), np.int64)
    ii[1:, 1:] = p.cumsum(0).cumsum(1)
    h, w = gray.shape
    s = (ii[block:block + h, block:block + w] - ii[:h, block:block + w]
         - ii[block:block + h, :w] + ii[:h, :w])
    return s / (block * block)


# ---- Adaptive Otsu ---------------------------------------------------------
def tile_centres(n, stride):
    """Grid centres 0, stride, 2 stride, ... plus the last index n - 1."""
    c = np.arange(0, n, stride)
    return c if c[-1] == n - 1 else np.r_[c, n - 1]


def interp_grid(G, cy, cx, shape):
    """Bilinear interpolation of grid values G[i, j] at (cy[i], cx[j]) to every pixel."""
    def weights(c, n):                     # left / right grid index and weight per pixel
        if len(c) == 1:
            z = np.zeros(n, int)
            return z, z, np.zeros(n)
        x = np.arange(n)
        i = np.clip(np.searchsorted(c, x, side="right") - 1, 0, len(c) - 2)
        return i, i + 1, (x - c[i]) / (c[i + 1] - c[i])

    y0, y1, ay = weights(cy, shape[0])
    x0, x1, ax = weights(cx, shape[1])
    rows = G[y0] * (1 - ay)[:, None] + G[y1] * ay[:, None]          # (h, n_cx)
    return rows[:, x0] * (1 - ax) + rows[:, x1] * ax                 # (h, w)


def tile_otsu(win, C, ink_frac_max=INK_FRAC_MAX):
    """Otsu on one window -> (threshold t, valid).

    Valid only if the window really holds ink on paper: Otsu class means
    differ by >= C (not just noise) and the dark class is a minority
    (<= ink_frac_max; shadow edges, gradients and texture split ~50/50).
    An invalid (blank) window is all paper: its threshold is set just below
    its darkest pixel (min - 1), so none of its pixels can be ink.
    """
    t, _ = otsu_threshold(win)
    ink, paper = win[win <= t], win[win > t]
    if (ink.size and paper.size and paper.mean() - ink.mean() >= C
            and ink.size / win.size <= ink_frac_max):
        return float(t), True
    return float(win.min()) - 1, False


def adaptive_otsu(gray, block=BLOCK, C=C, return_tiles=False):
    """Local Otsu: ink where gray <= T, T interpolated from per-window Otsu thresholds.

    Windows are block x block (reflect-padded), centred on a grid with stride
    block // 2. A window failing the `tile_otsu` check (blank paper, shading,
    texture) is all paper (threshold = its min - 1).
    Returns (binary ink = 255, threshold map T), plus a dict with the tile
    grid (centres, thresholds, valid mask) when return_tiles=True.
    """
    if block < 3 or block % 2 == 0:
        raise ValueError(f"block must be odd and >= 3, got {block}")
    r, stride = block // 2, max(1, block // 2)
    p = np.pad(gray, r, mode="reflect")
    cy, cx = tile_centres(gray.shape[0], stride), tile_centres(gray.shape[1], stride)
    G = np.empty((len(cy), len(cx)))
    valid = np.zeros(G.shape, bool)
    for i, y in enumerate(cy):
        for j, x in enumerate(cx):
            G[i, j], valid[i, j] = tile_otsu(p[y:y + block, x:x + block], C)
    T = interp_grid(G, cy, cx, gray.shape)
    binary = np.where(gray <= T, 255, 0).astype(np.uint8)
    if return_tiles:
        return binary, T, {"cy": cy, "cx": cx, "thresholds": G, "valid": valid}
    return binary, T


def run_adaptive(img_or_path, height=HEIGHT, return_params=False):
    """Full process: grayscale -> resize -> blur -> estimate params -> adaptive Otsu.

    Block and C are always estimated for this image (`estimate_image_params`);
    the frozen BLOCK / C / STROKE_W are only the first pass and the fallback.
    Returns the binary image (ink = 255), or (binary, params) with
    return_params=True. params["stroke_w"] is the stroke width in px at this
    `height` scale (same scale as the binary), for use by later steps.
    """
    gray = prepare(img_or_path, height)
    params = estimate_image_params(gray)
    binary, _ = adaptive_otsu(gray, params["block"], params["C"])
    return (binary, params) if return_params else binary


# ---- Parameter estimation ---------------------------------------------------
def estimate_noise_sigma(gray, mask, win):
    """sigma_n = median local std over win x win windows that contain no ink.

    Same idea as the std of a hand-picked blank paper patch, done automatically.
    Use win = block, so sigma_n covers the same variation (noise + shading)
    that a block x block threshold window sees. None if no ink-free window.
    """
    mean = local_mean(gray, win)
    var = local_mean(gray.astype(np.int64) ** 2, win) - mean ** 2
    blank = local_mean((mask > 0).astype(np.int64), win) == 0
    if not blank.any():
        return None
    return float(np.median(np.sqrt(np.maximum(var[blank], 0))))


def estimate_image_params(gray):
    """Per-image stroke width, noise, block and C.

    A first adaptive-Otsu pass with the frozen BLOCK / C gives the ink mask;
    from it: w = median ink-run length, sigma_n = median std of ink-free
    windows, block = odd(8 w), C = 4 sigma_n. Falls back to frozen values.
    """
    mask, _ = adaptive_otsu(gray)
    try:
        w = estimate_stroke_width(gray, mask=mask)
    except ValueError:                     # no ink in the first pass
        w = STROKE_W
    block = odd(8 * w)
    sigma_n = estimate_noise_sigma(gray, mask, block)
    c = max(1.0, round(4 * sigma_n, 1)) if sigma_n is not None else C
    return {"stroke_w": w, "sigma_n": sigma_n, "block": block, "C": c, "estimated": True}


def estimate_stroke_width(gray, mask=None, n_rows=20, n_cols=20, seed=0, return_runs=False):
    """w = median ink-run length in ~20 random rows/cols of an ink mask.

    mask=None uses the baseline Otsu mask (spec); `gray` is the prepared
    (already blurred) image, so Otsu runs without extra blur and `w` is
    measured at the adaptive-thresholding scale.
    """
    if mask is None:
        mask, _ = otsu_binarize(gray, blur_ksize=0)
    rng = np.random.default_rng(seed)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    rows = rng.choice(rows, min(n_rows, len(rows)), replace=False)
    cols = rng.choice(cols, min(n_cols, len(cols)), replace=False)

    def runs_of(line):
        edges = np.flatnonzero(np.diff(np.r_[0, line > 0, 0].astype(np.int8)))
        return edges[1::2] - edges[::2]

    runs = np.concatenate([runs_of(mask[r]) for r in rows] + [runs_of(mask[:, c]) for c in cols] + [[]])
    if runs.size == 0:
        raise ValueError("Otsu mask contains no ink; cannot estimate stroke width")
    w = float(np.median(runs))
    return (w, runs, mask, rows, cols) if return_runs else w
