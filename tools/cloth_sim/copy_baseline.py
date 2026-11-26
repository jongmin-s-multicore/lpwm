"""LPWM cloth_sim: the copy baseline (frame 0 kept for 12 steps).

Uses the dataset class and the measure of the evaluation (datasets/cloth_sim_ds.py, eval/cloth_measure.py) on the
same test episodes and frames. Prints, per size, copy P (pixels of frame 0 x 12 / Real pixels of steps 1..12, sum / sum)
and the cloth-mask IoU of frame 0 against the real frames of steps 1..12 (mean over episodes and steps, NaN left out).
The frames come from the cache of datasets/cloth_sim_ds.py (env CLOTH_SIM_CACHE, default cache/cloth_sim).
Usage (cwd = the repo root): python tools/cloth_sim/copy_baseline.py <run>/hparams.json <eval dir>/<epoch tag>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datasets.cloth_sim_ds import ClothSimVideo, SIZES, N_MODEL  # noqa: E402
from eval.cloth_measure import cloth_mask, iou_masks  # noqa: E402

AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.00, "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}


def to_u8(x):
    # the rounding of the evaluation script
    return (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()


def main(config_path, part_dir):
    config = json.load(open(config_path))
    rows = {}
    for size in SIZES:
        ds = ClothSimVideo(config["root"], mode="test", sample_length=N_MODEL, image_size=config["image_size"], size=size)
        part = np.load(f"{part_dir}/parts/{size}.npz", allow_pickle=False)
        E = len(ds)
        px = np.zeros((E, N_MODEL))
        iou = np.full((E, N_MODEL), np.nan)
        for i in range(E):
            masks = np.stack([cloth_mask(f) for f in to_u8(ds[i][0])])
            px[i] = masks.sum((1, 2))
            for k in range(1, N_MODEL):
                iou[i, k] = iou_masks(masks[0], masks[k])
        same = bool((px == part["px/real"]).all())
        m = px.mean(0)
        copy_p = 12 * m[0] / m[1:].sum()
        rows[size] = (copy_p, float(np.nanmean(iou[:, 1:])), [float(np.nanmean(iou[:, k])) for k in (1, 2, 4, 8, 12)],
                      int(np.isnan(iou[:, 1:]).sum()), same)
    print("| size | copy P | copy IoU | copy IoU step 1 | step 2 | step 4 | step 8 | step 12 | NaN cells | Real px same as the part |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for size in SIZES:
        p, i, steps, n_nan, same = rows[size]
        print(f"| {AREA[size]:.2f} | {p:.3f} | {i:.3f} | " + " | ".join(f"{v:.3f}" for v in steps) + f" | {n_nan} | {same} |")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(sys.argv[1], sys.argv[2])
