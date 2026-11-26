"""LPWM on the nine cloth sizes of cloth_sim (Cloth Move): do predicted cloths keep the size of the real cloth? (the definitions follow the cloth-size evaluation of DINO-WM)

Per test episode (100 per size, `<size>_test`, model frames 0..12 = raw frames 0, 5, ..., 60, 128x128) the script makes five image sequences and counts the cloth pixels of each
(eval/cloth_measure.py, the HSV rule of the DINO-WM evaluation; the real frames and the predictions are measured at the same 128x128, predictions as round(255 x clamp(x, 0, 1))):
  real     the cached frames
  recon    Enc -> Dec: the real sequence through the model's own forward (posterior, deterministic), no dynamics
  rollout  the main protocol. Model frame 0 only (the other real frames are not passed to the model) and the 12 ground-truth actions; the latent actions of the future
           steps come from the latent policy, deterministic=True (its mean). Step 0 is the reconstruction of frame 0, steps 1..12 are predicted.
  ahead1   one step: frame k predicted from the real frame k-1 and action k-1 (k = 1..12; step 0 is NaN). Step 1 is the same input as rollout step 1.
  ctx      reference only: like rollout, but the latent actions are taken from the real future frames (sample_from_x use_all_ctx=True). It sees the future, so it is
           not a prediction; it shows what the dynamics can do when the latent actions are right.
Numbers per size and kind, steps 1..12 (ahead1: steps 2..12 as DINO-WM, the first step starts from the brighter frame 0; steps 1..12 are given as well):
  size_ratio          pred / Real cloth pixels, the episode mean of each step summed over the steps for both (the size ratio of the DINO-WM evaluation, so the numbers can be
                      set beside its size-ratio table), [ratio, 2.5 %, 97.5 %] of 2,000 bootstrap draws of the episodes
  size_ratio_episode  the mean over episodes of the per-episode ratio sum(pred) / sum(Real), [mean, 2.5 %, 97.5 %] with `boot` (eval/cloth_measure.py)
  iou                 cloth-mask IoU of the kind against Real, mean over steps 1..12 and episodes, [mean, 2.5 %, 97.5 %]
  curves              mean cloth pixels per step (13 values) of every kind, mean IoU per step
Outputs: per checkpoint (tag = the checkpoint's file name without .pth, e.g. epoch_0012) in --out_dir/<tag>/: parts/<size>.npz (arrays px/<kind>, iou/<kind> of shape (episodes, 13),
names, ckpt_epoch_index, ckpt_path, frames of the first --save_frames episodes), eval_summary.json, videos/<size>_ep<NN>.mp4 (Real | LPWM, first --n_videos episodes, 3 frames per second =
real time; for the last checkpoint only unless --videos all). Over all checkpoints: judgement.json and judgement.md (eval/cloth_judgement.py: P, P_ED, d, u with episode bootstrap, the class
of a026 and a248, the same values for the three ind-only DINO-WM runs of reference/dino_wm_ind_only_eval.npz and the comparison; ind is always evaluated because every u needs Real_ind).
Nothing is overwritten: an existing part is read back, the summaries, videos and judgement refuse an existing file.

usage (cwd = repo root; env CLOTH_SIM_CACHE if the frame cache is not in cache/cloth_sim):
  python eval/eval_cloth_size.py --config <run>/hparams.json --checkpoints <run>/checkpoints/epoch_0010.pth <...>/epoch_0011.pth <...>/epoch_0012.pth --out_dir <dir> [--sizes a026,ind] [--max_eps 2] [--device cuda]
  bash tools/cloth_sim/eval_last3.sh <run dir>      (the three newest epoch checkpoints of a run)
  --checkpoint none runs the untrained model (pipeline check only).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from datasets.cloth_sim_ds import ClothSimVideo, SIZES, N_MODEL  # noqa: E402
from eval.cloth_judgement import judgement, markdown  # noqa: E402
from eval.cloth_measure import MIN_PX, boot, cloth_mask, iou_masks, ratio_episode_mean, ratio_of_means  # noqa: E402
from eval.eval_gen_metrics import load_dlp_from_config  # noqa: E402

AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.00, "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}
KINDS = ["real", "recon", "rollout", "ahead1", "ctx"]
STEPS = list(range(1, N_MODEL))              # rollout steps 1..12
STEPS_ONE = list(range(2, N_MODEL))          # one-step ratio: steps 2..12 (analyze.py size_ratio_1)
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_model(config, checkpoint, device):
    model = load_dlp_from_config(config, None, "gddlp")      # (its own checkpoint loading swallows errors, so the weights are loaded here)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def to_u8(x):
    """float (..., 3, h, w) in [0, 1] -> uint8 (..., h, w, 3), the rounding used for every prediction"""
    return (x.clamp(0, 1) * 255).round().byte().permute(*range(x.dim() - 3), x.dim() - 2, x.dim() - 1, x.dim() - 3).cpu().numpy()


@torch.no_grad()
def predict_all(model, x, a, pair_chunk=48):
    """x (B, 13, 3, h, w), a (B, 13, 30) on the device -> dict of float tensors (B, 13, 3, h, w) [ahead1 step 0 is zeros]"""
    B = x.shape[0]
    out = {}
    out["rollout"] = model.sample_from_x(x[:, :1], num_steps=N_MODEL - 1, cond_steps=1, deterministic=True, use_all_ctx=False, actions=a, n_pred_eq_gt=False)
    out["ctx"] = model.sample_from_x(x, num_steps=N_MODEL - 1, cond_steps=1, deterministic=True, use_all_ctx=True, actions=a)
    out["recon"] = model(x, actions=a, deterministic=True, with_loss=False)["rec_rgb"].reshape(B, N_MODEL, *x.shape[2:])
    cond = x[:, :-1].reshape(B * (N_MODEL - 1), 1, *x.shape[2:])                         # real frame k-1 of every pair, k = 1..12
    act = torch.stack([a[:, k - 1:k + 1] for k in range(1, N_MODEL)], 1).reshape(B * (N_MODEL - 1), 2, a.shape[-1])
    pred = []
    for s in range(0, cond.shape[0], pair_chunk):
        r = model.sample_from_x(cond[s:s + pair_chunk], num_steps=1, cond_steps=1, deterministic=True, use_all_ctx=False, actions=act[s:s + pair_chunk], n_pred_eq_gt=False)
        pred.append(r[:, 1])
    pred = torch.cat(pred).reshape(B, N_MODEL - 1, *x.shape[2:])
    out["ahead1"] = torch.cat([torch.zeros_like(pred[:, :1]), pred], 1)
    return out


def measure_sequences(frames_u8):
    """uint8 (E, 13, h, w, 3) -> px (E, 13) float, masks bool (E, 13, h, w)"""
    masks = np.stack([[cloth_mask(f) for f in ep] for ep in frames_u8])
    return masks.sum((2, 3)).astype(float), masks


def eval_size(model, ds, device, batch_size, save_frames):
    """-> dict of arrays: px/<kind>, iou/<kind> (E, 13), names, frames/<kind> (first save_frames episodes, uint8), diff/one_step_vs_rollout_step1 (max abs, float)"""
    E = len(ds)
    px = {k: np.full((E, N_MODEL), np.nan) for k in KINDS}
    iou = {k: np.full((E, N_MODEL), np.nan) for k in KINDS if k != "real"}
    frames = {}
    max_diff = 0.0
    for s in range(0, E, batch_size):
        batch = [ds[i] for i in range(s, min(s + batch_size, E))]
        x = torch.stack([b[0] for b in batch]).to(device)
        a = torch.stack([b[1] for b in batch]).to(device)
        pred = predict_all(model, x, a)
        max_diff = max(max_diff, float((pred["ahead1"][:, 1].clamp(0, 1) - pred["rollout"][:, 1].clamp(0, 1)).abs().max()))
        real_u8 = to_u8(x)
        px["real"][s:s + len(batch)], real_masks = measure_sequences(real_u8)
        for kind, p in pred.items():
            u8 = to_u8(p)
            c, m = measure_sequences(u8)
            px[kind][s:s + len(batch)] = c
            for e in range(len(batch)):
                for k in range(N_MODEL):
                    iou[kind][s + e, k] = iou_masks(m[e, k], real_masks[e, k])
            if kind == "ahead1":
                px[kind][s:s + len(batch), 0] = np.nan
                iou[kind][s:s + len(batch), 0] = np.nan
            if s < save_frames:
                n = min(save_frames - s, len(batch))
                frames.setdefault(kind, []).append(u8[:n])
        if s < save_frames:
            n = min(save_frames - s, len(batch))
            frames.setdefault("real", []).append(real_u8[:n])
    out = {f"px/{k}": v for k, v in px.items()}
    out.update({f"iou/{k}": v for k, v in iou.items()})
    out["names"] = np.array(ds.names)[[ds.locate(i)[0] for i in range(E)]]
    out["diff/one_step_vs_rollout_step1"] = np.array(max_diff)
    for k, v in frames.items():
        out[f"frames/{k}"] = np.concatenate(v)
    return out


def nan_to_none(v):
    if isinstance(v, (list, tuple)):
        return [nan_to_none(x) for x in v]
    if isinstance(v, dict):
        return {k: nan_to_none(x) for k, x in v.items()}
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    return v


def summarize_size(part, size, seed, n_boot=2000):
    """arrays of one size -> the json block"""
    px = {k: part[f"px/{k}"] for k in KINDS}
    iou = {k: part[f"iou/{k}"] for k in KINDS if k != "real"}
    si = list(SIZES).index(size)
    blk = {"area": AREA[size], "n_episodes": int(px["real"].shape[0]), "kinds": {}}
    for ki, kind in enumerate(k for k in KINDS if k != "real"):
        steps = STEPS_ONE if kind == "ahead1" else STEPS
        rng_seed = seed * 1000 + si * 10 + ki
        d = {"steps": [steps[0], steps[-1]],
             "size_ratio": ratio_of_means(px[kind], px["real"], steps, n_boot, rng_seed),
             "size_ratio_episode": ratio_episode_mean(px[kind], px["real"], steps, n_boot, rng_seed),
             "iou": boot(np.nanmean(iou[kind][:, steps], 1), n_boot, rng_seed)}
        if kind == "ahead1":
            d["size_ratio_steps_1_12"] = ratio_of_means(px[kind], px["real"], STEPS, n_boot, rng_seed)
        d["px_sum_mean"] = float(np.nanmean(px[kind][:, steps].sum(1)))
        blk["kinds"][kind] = d
    blk["real_px_sum_mean"] = {"steps_1_12": float(px["real"][:, STEPS].sum(1).mean()), "steps_2_12": float(px["real"][:, STEPS_ONE].sum(1).mean())}
    blk["curves"] = {"px": {k: np.nanmean(px[k], 0).tolist() for k in KINDS}, "iou": {k: np.nanmean(iou[k], 0).tolist() for k in iou}}
    blk["one_step_vs_rollout_step1_max_abs_diff"] = float(part["diff/one_step_vs_rollout_step1"])
    return blk


# ----------------------------------------------------------------------------------------------------------------------------------
# videos
# ----------------------------------------------------------------------------------------------------------------------------------
def label_box(img, text):
    """black box with white text in the top-left corner, the formula of planning.evaluator.label_video_panels"""
    img = np.ascontiguousarray(img).copy()
    ph = img.shape[0]
    scale, thick, pad = ph / 500, max(1, round(ph / 224)), max(2, round(ph / 112))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(img, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (0, 0, 0), -1)
    cv2.putText(img, text, (pad, pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return img


def write_mp4(frames, path, fps=3):
    H, W = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16",
           "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(np.stack(frames)).tobytes(), check=True)


def write_videos(part, size, out_dir, n_videos, scale):
    n = min(n_videos, part["frames/real"].shape[0])
    paths = []
    for e in range(n):
        path = Path(out_dir) / "videos" / f"{size}_ep{e:02d}.mp4"
        if path.exists():
            raise SystemExit(f"{path} exists: videos are never overwritten")
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = []
        for k in range(N_MODEL):
            panels = []
            for kind, label in (("real", "Real"), ("rollout", "LPWM")):
                im = part[f"frames/{kind}"][e, k]
                if scale != 1:
                    im = cv2.resize(im, (im.shape[1] * scale, im.shape[0] * scale), interpolation=cv2.INTER_LINEAR)
                panels.append(label_box(im, label))
            frames.append(np.concatenate(panels, 1))
        write_mp4(frames, path)
        paths.append(str(path))
    return paths


# ----------------------------------------------------------------------------------------------------------------------------------
def checkpoint_tag(path, used):
    stem = Path(path).stem if path else "untrained"
    tag, i = stem, 2
    while tag in used:
        tag, i = f"{stem}_{i}", i + 1
    return tag


def load_dino_wm(path):
    """reference/dino_wm_ind_only_eval.npz (the DINO-WM cloth-size evaluation: arrays `<size>/px/real`, `<size>/px/recon`, `<size>/px/<run>` and a json `meta` with `sizes` and `models`)
    -> {run: {size: {"real", "pred", "recon"}}} of the ind-only runs"""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return {m: {s: {"real": z[f"{s}/px/real"], "pred": z[f"{s}/px/{m}"], "recon": z[f"{s}/px/recon"]} for s in meta["sizes"]} for m in meta["models"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="hparams.json of the run (or configs/cloth_sim.json)")
    ap.add_argument("--checkpoints", nargs="+", default=None, help="state_dict .pth files (the last three epoch checkpoints of a run for the judgement), or `none`")
    ap.add_argument("--checkpoint", default=None, help="one checkpoint (same as --checkpoints PATH), or none (untrained model, pipeline check)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--max_eps", type=int, default=None, help="first N episodes of every size (default: all 100)")
    ap.add_argument("--batch_size", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_videos", type=int, default=3)
    ap.add_argument("--videos", choices=["last", "all", "none"], default="last", help="videos of the last checkpoint only (default), of all, or none")
    ap.add_argument("--video_scale", type=int, default=2)
    ap.add_argument("--save_frames", type=int, default=None, help="episodes per size whose frames are kept in the part (default: n_videos)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap draws")
    ap.add_argument("--dino_npz", default=str(REPO / "reference" / "dino_wm_ind_only_eval.npz"),
                    help="DINO-WM ind-only runs for the comparison of u (default reference/dino_wm_ind_only_eval.npz of the repo; Hugging Face repo hanbin5/lpwm-cloth-sim, same path)")
    ap.add_argument("--no_dino", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    ckpts = a.checkpoints if a.checkpoints else ([a.checkpoint] if a.checkpoint else None)
    if not ckpts:
        raise SystemExit("give --checkpoints (or --checkpoint)")
    ckpts = [None if c == "none" else c for c in ckpts]
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    sizes = a.sizes.split(",")
    assert all(s in SIZES for s in sizes), sizes
    if "ind" not in sizes:
        sizes.append("ind")                                   # Real_ind and the Enc -> Dec of ind are part of every judgement value
    if not a.no_dino and not os.path.exists(a.dino_npz):
        print(f"warning: {a.dino_npz} not found: judgement.json is made without the DINO-WM comparison. Get reference/dino_wm_ind_only_eval.npz from the "
              f"Hugging Face repo hanbin5/lpwm-cloth-sim (same path), or pass --no_dino.", flush=True)
    out_dir = Path(a.out_dir)
    judge_path = out_dir / "judgement.json"
    if judge_path.exists():
        raise SystemExit(f"{judge_path} exists: choose a new --out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_frames = a.n_videos if a.save_frames is None else a.save_frames
    config = json.load(open(a.config))
    device = torch.device(a.device)
    t0 = time.time()
    tags, arrays = [], {}
    for ci, ckpt in enumerate(ckpts):
        tag = checkpoint_tag(ckpt, tags)
        tags.append(tag)
        cdir = out_dir / tag
        if (cdir / "eval_summary.json").exists():
            raise SystemExit(f"{cdir / 'eval_summary.json'} exists: choose a new --out_dir")
        (cdir / "parts").mkdir(parents=True, exist_ok=True)
        model = load_model(a.config, ckpt, device)
        ep = re.search(r"epoch_(\d+)\.pth$", ckpt or "")
        result = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": "eval/eval_cloth_size.py", "script_sha256": sha256_file(__file__), "tag": tag,
                  "measure_sha256": sha256_file(REPO / "eval" / "cloth_measure.py"), "request": "README.md",
                  "config": {"path": os.path.abspath(a.config), "sha256": sha256_file(a.config), "ds": config["ds"], "root": config["root"], "timestep_horizon": config["timestep_horizon"],
                             "cond_steps": config["cond_steps"]},
                  "checkpoint": None if ckpt is None else {"path": os.path.abspath(ckpt), "sha256": sha256_file(ckpt), "epoch_index": int(ep.group(1)) if ep else None},
                  "untrained_model": ckpt is None, "device": str(device), "torch": torch.__version__, "seed": a.seed, "bootstrap_draws": 2000, "batch_size": a.batch_size,
                  "protocol": {"frames": "model frames 0..12 = raw frames 0, 5, ..., 60, 128x128", "rollout": "frame 0 + 12 actions, latent policy deterministic=True, use_all_ctx=False",
                               "ahead1": "real frame k-1 + action k-1 -> frame k", "recon": "model forward on the real sequence, posterior deterministic",
                               "ctx": "reference: latent actions from the real future (use_all_ctx=True)", "ratio_steps": "1..12 (ahead1: 2..12)"},
                  "sizes": {}, "videos": {}}
        arrays[tag] = {}
        for si, size in enumerate(sizes):
            part_path = cdir / "parts" / f"{size}.npz"
            ds = ClothSimVideo(config["root"], mode="test", sample_length=N_MODEL, image_size=config["image_size"], size=size)
            if a.max_eps:
                ds.episodes = ds.episodes[:a.max_eps]
            if part_path.exists():
                print(f"{tag} {size}: reading {part_path}")
            else:
                t = time.time()
                part = eval_size(model, ds, device, a.batch_size, save_frames)
                part["ckpt_epoch_index"] = np.array(int(ep.group(1)) if ep else -1)
                part["ckpt_path"] = np.array(os.path.abspath(ckpt) if ckpt else "none")
                np.savez_compressed(str(part_path) + ".tmp.npz", **part)
                os.replace(str(part_path) + ".tmp.npz", part_path)
                print(f"{tag} {size}: {len(ds)} episodes in {time.time() - t:.0f} s")
            part = dict(np.load(part_path, allow_pickle=False))
            arrays[tag][size] = {"real": part["px/real"], "pred": part["px/rollout"], "recon": part["px/recon"]}
            result["sizes"][size] = summarize_size(part, size, a.seed)
            if a.n_videos > 0 and a.videos != "none" and (a.videos == "all" or ci == len(ckpts) - 1) and "frames/real" in part:
                result["videos"][size] = write_videos(part, size, cdir, a.n_videos, a.video_scale)
        result["seconds"] = round(time.time() - t0, 1)
        with open(str(cdir / "eval_summary.json") + ".tmp", "w") as f:
            json.dump(nan_to_none(result), f, indent=1)
        os.replace(str(cdir / "eval_summary.json") + ".tmp", cdir / "eval_summary.json")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    dino = None
    if not a.no_dino and os.path.exists(a.dino_npz):
        dino = load_dino_wm(a.dino_npz)
    J = judgement(arrays, dino, seed=a.seed)
    J["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    J["inputs"] = {"checkpoints": [None if c is None else os.path.abspath(c) for c in ckpts], "tags": tags, "dino_npz": a.dino_npz if dino else None, "sizes": sizes, "max_eps": a.max_eps}
    with open(str(judge_path) + ".tmp", "w") as f:
        json.dump(nan_to_none(J), f, indent=1)
    os.replace(str(judge_path) + ".tmp", judge_path)
    (out_dir / "judgement.md").write_text(markdown(nan_to_none(J)))
    print((out_dir / "judgement.md").read_text())
    print(f"judgement: {judge_path}; per checkpoint: {out_dir}/<tag>/eval_summary.json")


if __name__ == "__main__":
    main()
