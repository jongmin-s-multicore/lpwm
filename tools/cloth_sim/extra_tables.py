"""LPWM cloth_sim: tables that go with the judgement.

Reads the part files of the evaluated checkpoints (parts/<size>.npz of eval/eval_cloth_size.py) and the DINO-WM ind-only file
(reference/dino_wm_ind_only_eval.npz, runs s0, s1, s2) and prints
  1. whether both files hold the same test episodes (names, ratio of the Real pixel counts),
  2. rollout IoU per size: LPWM (every checkpoint tag given) and DINO-WM (three runs),
  3. per step (1, 2, 4, 8, 12): pred / Real cloth pixels, the value of a cloth drawn at the ind size,
     u per step (point value, same formula as the judgement with the step's own values) and IoU.
The copy baseline is in tools/cloth_sim/copy_baseline.py. Numbers are means over the 100 test episodes of a size.

Usage (cwd = the repo root): python tools/cloth_sim/extra_tables.py <eval dir> <tag> [<tag> ...]
The last tag is the one used for the per-step tables.
"""
import sys
from pathlib import Path

import numpy as np

SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.00,
        "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}
DINO = str(Path(__file__).resolve().parents[2] / "reference" / "dino_wm_ind_only_eval.npz")
RUNS = ("s0", "s1", "s2")
STEPS = [1, 2, 4, 8, 12]


def load(eval_dir, tag):
    return {s: np.load(f"{eval_dir}/{tag}/parts/{s}.npz", allow_pickle=False) for s in SIZES}


def cells(values, fmt="{:.3f}"):
    return " | ".join(fmt.format(v) for v in values)


def same_episodes(parts, dino):
    lo, hi, names = np.inf, -np.inf, True
    for s in SIZES:
        r = dino[f"{s}/px/real"].mean(0) / parts[s]["px/real"].mean(0)
        lo, hi = min(lo, r.min()), max(hi, r.max())
        names = names and list(parts[s]["names"]) == list(dino[f"{s}/names"])
    print(f"episode names equal in both files: {names}")
    print(f"Real px (DINO-WM file) / Real px (LPWM evaluation), per size and step: {lo:.3f} to {hi:.3f}")


def iou_table(all_parts, tags, dino):
    print("| size | LPWM rollout IoU (" + ", ".join(tags) + ") | DINO-WM rollout IoU (s0, s1, s2) | LPWM Enc-Dec IoU | DINO-WM Enc-Dec IoU |")
    print("|---|---|---|---|---|")
    for s in SIZES:
        lp = [np.nanmean(all_parts[t][s]["iou/rollout"][:, 1:]) for t in tags]
        dw = [np.nanmean(dino[f"{s}/iou/{r}"][:, 1:]) for r in RUNS]
        lr = np.nanmean(all_parts[tags[-1]][s]["iou/recon"][:, 1:])
        dr = np.nanmean(dino[f"{s}/iou/recon"][:, 1:])
        print(f"| {AREA[s]:.2f} | " + ", ".join(f"{v:.3f}" for v in lp) + " | " + ", ".join(f"{v:.3f}" for v in dw)
              + f" | {lr:.3f} | {dr:.3f} |")


def u_step(pred, recon, real, ind_real):
    # u at one step: -ln(P / P_ED) / d with the step's own pixel means
    return -np.log((pred / real) / (recon / real)) / np.log(real / ind_real)


def per_step(parts, dino, tag):
    ind_real = parts["ind"]["px/real"].mean(0)
    dind_real = dino["ind/px/real"].mean(0)
    head = "| size | what | " + " | ".join(f"step {t}" for t in STEPS) + " |\n|---|---|" + "---|" * len(STEPS)

    print(f"\npred / Real cloth pixels per step ({tag})\n" + head)
    for s in ["a026", "ind", "a248"]:
        real = parts[s]["px/real"].mean(0)
        roll = parts[s]["px/rollout"].mean(0)
        print(f"| {AREA[s]:.2f} | LPWM | " + cells(roll[t] / real[t] for t in STEPS) + " |")
        dreal = dino[f"{s}/px/real"].mean(0)
        row = [", ".join(f"{dino[f'{s}/px/{r}'].mean(0)[t] / dreal[t]:.3f}" for r in RUNS) for t in STEPS]
        print(f"| {AREA[s]:.2f} | DINO-WM s0, s1, s2 | " + " | ".join(row) + " |")
        if s != "ind":
            print(f"| {AREA[s]:.2f} | drawn at the ind size | " + cells(ind_real[t] / real[t] for t in STEPS) + " |")

    print(f"\nu per step, point values ({tag})\n" + head)
    for s in ["a026", "a248"]:
        real = parts[s]["px/real"].mean(0)
        roll = parts[s]["px/rollout"].mean(0)
        rec = parts[s]["px/recon"].mean(0)
        print(f"| {AREA[s]:.2f} | LPWM | " + cells(u_step(roll[t], rec[t], real[t], ind_real[t]) for t in STEPS) + " |")
        dreal = dino[f"{s}/px/real"].mean(0)
        drec = dino[f"{s}/px/recon"].mean(0)
        row = []
        for t in STEPS:
            row.append(", ".join(f"{u_step(dino[f'{s}/px/{r}'].mean(0)[t], drec[t], dreal[t], dind_real[t]):.3f}" for r in RUNS))
        print(f"| {AREA[s]:.2f} | DINO-WM s0, s1, s2 | " + " | ".join(row) + " |")

    print(f"\nrollout IoU per step ({tag})\n" + head)
    for s in ["a026", "ind", "a248"]:
        print(f"| {AREA[s]:.2f} | LPWM | " + cells(np.nanmean(parts[s]["iou/rollout"][:, t]) for t in STEPS) + " |")
        row = [", ".join(f"{np.nanmean(dino[f'{s}/iou/{r}'][:, t]):.3f}" for r in RUNS) for t in STEPS]
        print(f"| {AREA[s]:.2f} | DINO-WM s0, s1, s2 | " + " | ".join(row) + " |")

    print(f"\none-step prediction of the evaluation (ahead1) at the ind size ({tag})\n" + head)
    real = parts["ind"]["px/real"].mean(0)
    one = np.nanmean(parts["ind"]["px/ahead1"][:, 1:], 0)
    print("| 1.00 | pred / Real | " + cells(one[t - 1] / real[t] for t in STEPS) + " |")
    print("| 1.00 | IoU | " + cells(np.nanmean(parts["ind"]["iou/ahead1"][:, t]) for t in STEPS) + " |")

    print(f"\nmean cloth pixels, 128 x 128 ({tag})")
    for s in ["a026", "ind", "a248"]:
        real = parts[s]["px/real"].mean(0)
        roll = parts[s]["px/rollout"].mean(0)
        print(f"{AREA[s]:.2f}: frame 0 Real {real[0]:.0f}, LPWM {roll[0]:.0f}; step 12 Real {real[12]:.0f}, LPWM {roll[12]:.0f}")


if __name__ == "__main__":
    eval_dir, tags = sys.argv[1], sys.argv[2:]
    if not Path(DINO).exists():
        raise SystemExit(f"{DINO} not found: get reference/dino_wm_ind_only_eval.npz from the Hugging Face repo hanbin5/lpwm-cloth-sim (same path)")
    dino = np.load(DINO, allow_pickle=False)
    all_parts = {t: load(eval_dir, t) for t in tags}
    print(f"## {eval_dir}: {', '.join(tags)}\n")
    same_episodes(all_parts[tags[-1]], dino)
    print()
    iou_table(all_parts, tags, dino)
    per_step(all_parts[tags[-1]], dino, tags[-1])
