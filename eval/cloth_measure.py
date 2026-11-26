"""Cloth pixels of a cloth_sim frame (numpy + cv2 only).

`cloth_mask` is the cloth-pixel rule of the DINO-WM cloth-size evaluation: an HSV test for the orange of the cloth's front (OpenCV hue 8-16, saturation > 120, value > 80)
and the pink of its back (hue 158-170, saturation > 60, value > 80). It is copied so that the LPWM environment does not need hydra, and it gave the same masks and
pixel counts as the original on the same frames. `boot` is the bootstrap of the mean over episodes used there. `ratio_of_means` is the pooled size ratio of that evaluation.
"""
import cv2
import numpy as np

MIN_PX = 6  # an object with fewer pixels counts as not visible (IoU of a union below this is NaN)


def hue(hsv, lo, hi, s, v=80):
    h = hsv[..., 0]
    m = (h >= lo) & (h <= hi) if lo <= hi else ((h >= lo) | (h <= hi))
    return m & (hsv[..., 1] > s) & (hsv[..., 2] > v)


def cloth_mask(rgb):
    """rgb (h, w, 3) uint8 -> bool (h, w)"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return hue(hsv, 8, 16, 120) | hue(hsv, 158, 170, 60)


def cloth_px(rgb):
    return int(cloth_mask(rgb).sum())


def iou_masks(a, b):
    """IoU of two bool masks, NaN when the union is below MIN_PX"""
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union >= MIN_PX else float("nan")


def boot(vals, n=2000, seed_=0):
    """[mean, 2.5 %, 97.5 %] of the mean over episodes (bootstrap of the finite values), as in the DINO-WM evaluation"""
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [None, None, None]
    idx = np.random.RandomState(seed_).randint(0, len(x), (n, len(x)))
    b = x[idx].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def ratio_of_means(pred, real, steps, n_boot=2000, seed=0):
    """pred, real (episodes, steps) -> [ratio, 2.5 %, 97.5 %]: the episode mean of pred summed over `steps` divided by the same of real
    (the size ratio of the DINO-WM evaluation, pooled over episodes); the interval redraws the episodes (n_boot draws)."""
    p = np.asarray(pred, dtype=float)[:, steps]
    r = np.asarray(real, dtype=float)[:, steps]
    with np.errstate(all="ignore"):
        point = np.nanmean(p, 0).sum() / np.nanmean(r, 0).sum()
        idx = np.random.default_rng(seed).integers(0, len(p), (n_boot, len(p)))
        draws = np.nanmean(p[idx], 1).sum(-1) / np.nanmean(r[idx], 1).sum(-1)
    if not np.isfinite(point):
        return [None, None, None]
    return [float(point), float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


def ratio_episode_mean(pred, real, steps, n_boot=2000, seed=0):
    """[mean, 2.5 %, 97.5 %] of the per-episode ratio sum(pred over steps) / sum(real over steps) (`boot` over episodes)"""
    p = np.asarray(pred, dtype=float)[:, steps]
    r = np.asarray(real, dtype=float)[:, steps]
    with np.errstate(all="ignore"):
        return boot(p.sum(1) / r.sum(1), n_boot, seed)
