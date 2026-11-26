"""cloth_sim (PyFleX Cloth Move, nine cloth sizes) as an LPWM dataset.

Source, read once by `build_cache`: <root>/<split>/episode_%05d.mp4 (512x512, 65 frames, 16 fps, H.264) and <root>/<split>/metadata.pt
(`actions` (64, 8) per episode, actions[t] takes raw frame t to raw frame t+1). Splits: ind_train (2,000 episodes) and <size>_test
(100 episodes each) for the nine sizes a026 a040 a060 a080 ind a125 a160 a200 a248.
<root> is --root of the `build` command, else env CLOTH_SIM_ROOT, else <repo>/data/cloth_sim. The datasets, and so training and evaluation, read the cache only:
the `root` of a config is used only in the message that asks for the cache.

Cache (env CLOTH_SIM_CACHE, default <repo>/cache/cloth_sim; one decode, then only numpy reads):
  ind_train_frames.npy     (2000, 65, 128, 128, 3) uint8  every raw frame, RGB, 512 -> 128 with cv2.INTER_AREA
  <size>_test_frames.npy   (100, 13, 128, 128, 3) uint8   raw frames 0, 5, ..., 60 (the evaluation sequence, o = 0)
  <split>_actions.npy      (E, 64, 6) float32             raw actions of dims [0, 1, 2, 4, 5, 6] (dims 3 and 7 are 1.0 in every episode)
  <split>_names.json       video file names, in metadata order
  split.json               training / validation episodes of ind_train: torch.randperm(2000, generator seed 42), [:1800] and [1800:]
                           (the rule of DINO-WM's split_traj_datasets with train_fraction 0.9, so the same episodes as its training run)
  action_stats.json        mean and std of the 1,800 training episodes (std unbiased, + 1e-6 as in DINO-WM), also the same of all 2,000
  cache_meta.json          what was built, from where, sha256 of every file

Sequence. Model frame k = raw frame o + 5k, k = 0..12 (frameskip 5, 13 frames, raw frames o .. o+60). Training o = 0..4 (five sequences per
training episode), validation and test o = 0. `sample_length` L (<= 13) returns the first L model frames.
Action of model step t. The 5 raw actions o+5t .. o+5t+4, 6 dims each, normalized, concatenated: 30 dims, the order of DINO-WM's
rearrange "(n f) d -> n (f d)". action[t] goes with frame t and takes it to frame t+1: models.py hands the dynamics actions[:, :-1] for
the particles z[:, :-1] in training, and DLPDynamics.sample pairs the last action it gets with the last particle state it holds.
The array has as many entries as there are frames. Nothing follows frame 12, so the last entry has no raw action. It is the padding the other
LPWM datasets use (raw zeros, here normalized with the same mean and std). The dynamics never reads it; the context encoder of the training
forward gets all 13 entries.
Returns (img (L, 3, 128, 128) float32 in [0, 1], actions (L, 30) float32, episode number, offset o).

Env CLOTH_SIM_MAX_EPISODES=N (smoke tests only, unset = all): every split keeps its first N episodes.

CLI:  python -m datasets.cloth_sim_ds build [--root DIR] [--cache DIR] [--workers N]   (decode once)
      python -m datasets.cloth_sim_ds info [--cache DIR]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
ACTION_DIMS = [0, 1, 2, 4, 5, 6]
FRAMESKIP = 5
N_RAW = 65                      # raw frames of an episode
N_MODEL = 13                    # model frames of a sequence: raw frames o, o + 5, ..., o + 60
RES = 128
SPLIT_SEED = 42
SPLIT_RATIO = 0.9
TRAIN_SPLIT = "ind_train"
FORMAT_VERSION = 1
REPO = Path(__file__).resolve().parent.parent


def default_root():
    """folder of the source videos: env CLOTH_SIM_ROOT, else <repo>/data/cloth_sim"""
    return os.environ.get("CLOTH_SIM_ROOT") or str(REPO / "data" / "cloth_sim")


def default_cache_dir():
    """env CLOTH_SIM_CACHE, else <repo>/cache/cloth_sim"""
    return os.environ.get("CLOTH_SIM_CACHE") or str(REPO / "cache" / "cloth_sim")


def dino_wm_split(n_episodes=2000, train_fraction=SPLIT_RATIO, seed=SPLIT_SEED):
    """the episodes DINO-WM's split_traj_datasets (datasets/traj_dset.py) puts into train and validation: -> (train, val) lists of episode numbers"""
    lengths = [int(train_fraction * n_episodes), n_episodes - int(train_fraction * n_episodes)]
    indices = torch.randperm(sum(lengths), generator=torch.Generator().manual_seed(seed)).tolist()
    return indices[:lengths[0]], indices[lengths[0]:]


def action_stats_of(raw_actions):
    """raw_actions (n, 64, 6) float32 -> (mean (6,), std (6,)) as DINO-WM's ACWMPhysDataset: torch mean and unbiased std over all rows, std + 1e-6"""
    rows = torch.from_numpy(np.ascontiguousarray(raw_actions)).reshape(-1, raw_actions.shape[-1]).float()
    return rows.mean(0), rows.std(0) + 1e-6


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------------------------
# cache building
# ----------------------------------------------------------------------------------------------------------------------------------
def read_video_frames(path, res=RES, keep=None):
    """-> uint8 (n, res, res, 3) RGB of the frames in `keep` (None = all 65), 512 -> res with INTER_AREA; checks 65 frames of 512x512"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    frames = []
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if bgr.shape != (512, 512, 3):
            raise RuntimeError(f"{path}: frame {i} has shape {bgr.shape}, expected (512, 512, 3)")
        if keep is None or i in keep:
            frames.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (res, res), interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    if i != N_RAW:
        raise RuntimeError(f"{path}: {i} frames, expected {N_RAW}")
    return np.stack(frames)


def _decode_chunk(job):
    path_tmp, split_dir, names, start, stop, keep, res = job
    cv2.setNumThreads(1)
    out = np.load(path_tmp, mmap_mode="r+")
    for e in range(start, stop):
        out[e] = read_video_frames(Path(split_dir) / names[e], res, keep)
    out.flush()
    del out
    return stop - start


def _build_frames(pool, root, split, out_path, keep, res, workers, log):
    """decode every episode of <root>/<split> into out_path (uint8 (E, len(keep) or 65, res, res, 3)); the file appears only when it is complete"""
    meta = torch.load(Path(root) / split / "metadata.pt", map_location="cpu", weights_only=True)
    names = [Path(m["video_path"]).name for m in meta]
    keep_list = sorted(keep) if keep is not None else list(range(N_RAW))
    tmp = out_path + ".tmp"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(names), len(keep_list), res, res, 3))
    del arr
    step = max(1, len(names) // (workers * 8))
    jobs = [(tmp, str(Path(root) / split), names, s, min(s + step, len(names)), set(keep_list) if keep is not None else None, res)
            for s in range(0, len(names), step)]
    done = 0
    t0 = time.time()
    for n in pool.imap_unordered(_decode_chunk, jobs):
        done += n
        if done == len(names) or done % (step * workers) < step:
            log(f"  {split}: {done}/{len(names)} episodes ({time.time() - t0:.0f} s)")
    os.replace(tmp, out_path)
    return meta, names


def _write_new(path, obj, log=print):
    """write a .npy (ndarray) or .json (anything else) file next to `path` and move it into place; an existing file is kept"""
    if os.path.exists(path):
        log(f"  {path} exists, kept")
        return
    tmp = path + ".tmp"
    if path.endswith(".npy"):
        with open(tmp, "wb") as f:
            np.save(f, obj)
    else:
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def build_cache(root=None, cache=None, workers=6, res=RES, log=print):
    """decode the videos once. A file that exists is kept (never overwritten): to rebuild, use a new cache folder."""
    import multiprocessing as mp
    root = root or default_root()
    cache = cache or default_cache_dir()
    os.makedirs(cache, exist_ok=True)
    t_start = time.time()
    record = {"format_version": FORMAT_VERSION, "root": str(root), "res": res, "interp": "cv2.INTER_AREA", "decoder": "cv2.VideoCapture (FFmpeg), BGR -> RGB",
              "frameskip": FRAMESKIP, "action_dims": ACTION_DIMS, "split_seed": SPLIT_SEED, "split_ratio": SPLIT_RATIO, "files": {}}
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        # the training split: all 65 frames
        jobs = [(TRAIN_SPLIT, None)] + [(f"{s}_test", set(range(0, FRAMESKIP * (N_MODEL - 1) + 1, FRAMESKIP))) for s in SIZES]
        metas = {}
        for split, keep in jobs:
            out = os.path.join(cache, f"{split}_frames.npy")
            if os.path.exists(out):
                log(f"  {out} exists, kept")
                meta = torch.load(Path(root) / split / "metadata.pt", map_location="cpu", weights_only=True)
                names = [Path(m["video_path"]).name for m in meta]
            else:
                log(f"decoding {split} -> {out}")
                meta, names = _build_frames(pool, root, split, out, keep, res, workers, log)
            metas[split] = (meta, names)
    # actions and names
    for split, (meta, names) in metas.items():
        raw = torch.stack([m["actions"] for m in meta])[:, :, ACTION_DIMS].float().numpy()
        assert raw.shape[1:] == (N_RAW - 1, len(ACTION_DIMS)), raw.shape
        _write_new(os.path.join(cache, f"{split}_actions.npy"), raw, log)
        _write_new(os.path.join(cache, f"{split}_names.json"), names, log)
    # split and action statistics
    n = len(metas[TRAIN_SPLIT][0])
    train, val = dino_wm_split(n)
    raw_all = np.load(os.path.join(cache, f"{TRAIN_SPLIT}_actions.npy"))
    mean_tr, std_tr = action_stats_of(raw_all[train])
    mean_all, std_all = action_stats_of(raw_all)
    names_tr = metas[TRAIN_SPLIT][1]
    _write_new(os.path.join(cache, "split.json"),
               {"rule": "torch.randperm(n, generator=torch.Generator().manual_seed(seed)); train = first int(ratio * n), val = the rest (DINO-WM split_traj_datasets)",
                "seed": SPLIT_SEED, "train_fraction": SPLIT_RATIO, "n_episodes": n, "train": train, "val": val,
                "train_names": [names_tr[i] for i in train], "val_names": [names_tr[i] for i in val]}, log)
    _write_new(os.path.join(cache, "action_stats.json"),
               {"dims": ACTION_DIMS, "source": "the 1,800 training episodes of split.json (64 raw actions each)", "n_episodes": len(train),
                "n_rows": len(train) * raw_all.shape[1], "mean": mean_tr.tolist(), "std": std_tr.tolist(), "std_unbiased": True, "std_eps": 1e-6,
                "all_episodes": {"n_episodes": n, "mean": mean_all.tolist(), "std": std_all.tolist(),
                                 "note": "what DINO-WM's normalize_action uses (all 2,000 episodes before the split); not used here"}}, log)
    # record
    for f in sorted(os.listdir(cache)):
        if f != "cache_meta.json" and not f.endswith(".tmp"):
            record["files"][f] = {"bytes": os.path.getsize(os.path.join(cache, f)), "sha256": sha256_file(os.path.join(cache, f))}
    record["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    record["seconds"] = round(time.time() - t_start, 1)
    record["python"], record["numpy"], record["cv2"], record["torch"] = sys.version.split()[0], np.__version__, cv2.__version__, torch.__version__
    _write_new(os.path.join(cache, "cache_meta.json"), record, log)
    return record


# ----------------------------------------------------------------------------------------------------------------------------------
# datasets
def frames_to_tensor(frames):
    """uint8 (n, h, w, 3) -> float32 (n, 3, h, w) in [0, 1], contiguous. (A permuted view turned into float keeps the channels-last strides, and the
    background encoder of models.py then fails on .view.)"""
    return torch.from_numpy(np.ascontiguousarray(np.asarray(frames).transpose(0, 3, 1, 2))).float().div_(255.0)


# ----------------------------------------------------------------------------------------------------------------------------------
class ClothSimVideo(Dataset):
    """Sequences of model frames with their actions (see the module docstring). mode: 'train' (1,800 episodes x 5 offsets), 'val' / 'valid' (200 episodes,
    o = 0), 'test' (the 100 episodes of <size>_test, o = 0; `size` is one of SIZES)."""

    def __init__(self, root=None, mode="train", sample_length=N_MODEL, image_size=RES, size="ind", cache_dir=None):
        root = root or default_root()
        if mode == "val":
            mode = "valid"
        assert mode in ("train", "valid", "test"), mode
        if image_size != RES:
            raise ValueError(f"the cache holds {RES}x{RES} frames, image_size {image_size} was asked")
        if not 1 <= sample_length <= N_MODEL:
            raise ValueError(f"sample_length {sample_length} is outside 1..{N_MODEL}")
        self.root, self.mode, self.sample_length, self.size = root, mode, sample_length, size
        self.cache_dir = cache_dir or default_cache_dir()
        c = self.cache_dir
        if not os.path.exists(os.path.join(c, "cache_meta.json")):
            raise FileNotFoundError(f"{c}/cache_meta.json not found: build the cache once with `python -m datasets.cloth_sim_ds build --root {root} --cache {c}`")
        stats = json.load(open(os.path.join(c, "action_stats.json")))
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["std"], dtype=torch.float32)
        if mode == "test":
            assert size in SIZES, size
            self.split = f"{size}_test"
            self.episodes = list(range(len(json.load(open(os.path.join(c, f"{self.split}_names.json"))))))
            self.offsets = [0]
        else:
            self.split = TRAIN_SPLIT
            sp = json.load(open(os.path.join(c, "split.json")))
            self.episodes = sp["train"] if mode == "train" else sp["val"]
            self.offsets = list(range(FRAMESKIP)) if mode == "train" else [0]
        n_max = int(os.environ.get("CLOTH_SIM_MAX_EPISODES", "0"))
        if n_max > 0:                                       # smoke tests only: the first N episodes of the split (train, valid or test)
            self.episodes = self.episodes[:n_max]
        self.names = json.load(open(os.path.join(c, f"{self.split}_names.json")))
        raw = torch.from_numpy(np.load(os.path.join(c, f"{self.split}_actions.npy")))          # (E, 64, 6)
        self.actions_norm = ((raw - self.mean) / self.std).contiguous()                       # normalized per raw action, same formula as DINO-WM
        self.pad_action = ((torch.zeros(len(ACTION_DIMS)) - self.mean) / self.std).repeat(FRAMESKIP)   # 30 dims: a raw zero action, normalized
        self._frames = None                                                                      # opened lazily (np.memmap does not pickle by reference)

    @property
    def frames(self):
        if self._frames is None:
            self._frames = np.load(os.path.join(self.cache_dir, f"{self.split}_frames.npy"), mmap_mode="r")
        return self._frames

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_frames"] = None
        return d

    def __len__(self):
        return len(self.episodes) * len(self.offsets)

    def locate(self, index):
        """dataset index -> (episode number in the source split, offset o)"""
        return self.episodes[index // len(self.offsets)], self.offsets[index % len(self.offsets)]

    def get_frames(self, e, o):
        """uint8 (L, 128, 128, 3): model frames 0..L-1 of episode e at offset o"""
        L = self.sample_length
        if self.mode == "test":                                         # the test cache holds the 13 model frames (o = 0) only
            return np.ascontiguousarray(self.frames[e, :L])
        return np.ascontiguousarray(self.frames[e, o:o + FRAMESKIP * (L - 1) + 1:FRAMESKIP])

    def get_actions(self, e, o):
        """float32 (L, 30): the 5 raw actions of every model step (normalized), the last model frame has the padding action"""
        a = self.actions_norm[e, o:o + FRAMESKIP * (N_MODEL - 1)].reshape(N_MODEL - 1, FRAMESKIP * len(ACTION_DIMS))     # (12, 30), "(n f) d -> n (f d)"
        a = torch.cat([a, self.pad_action[None]], 0)                                                                   # (13, 30)
        return a[:self.sample_length].contiguous()

    def __getitem__(self, index):
        e, o = self.locate(index)
        img = frames_to_tensor(self.get_frames(e, o))
        return img, self.get_actions(e, o), torch.tensor(e), torch.tensor(o)


class ClothSimImage(ClothSimVideo):
    """Single frames (or `sample_length` consecutive raw frames) for the image-only trainers (train_dlp.py). train / val: every raw frame of the training / validation
    episodes (65 per episode, consecutive frames one raw frame apart); test: the 13 cached model frames. Returns (img (L, 3, 128, 128), raw action of every frame (L, 6)
    normalized, episode number, first raw frame)."""

    def __init__(self, root=None, mode="train", sample_length=1, image_size=RES, size="ind", cache_dir=None):
        super().__init__(root, mode, sample_length=1, image_size=image_size, size=size, cache_dir=cache_dir)
        self.sample_length = sample_length
        self.n_frames = N_MODEL if self.mode == "test" else N_RAW
        if not 1 <= sample_length <= self.n_frames:
            raise ValueError(f"sample_length {sample_length} is outside 1..{self.n_frames}")
        self.per_episode = self.n_frames - sample_length + 1

    def __len__(self):
        return len(self.episodes) * self.per_episode

    def locate(self, index):
        return self.episodes[index // self.per_episode], index % self.per_episode

    def __getitem__(self, index):
        e, f = self.locate(index)
        L = self.sample_length
        img = frames_to_tensor(self.frames[e, f:f + L])
        if self.mode == "test":
            act = torch.zeros(L, len(ACTION_DIMS))                      # the test cache keeps model frames only: no per-raw-frame action
        else:
            last = torch.zeros(1, len(ACTION_DIMS))
            act = torch.cat([self.actions_norm[e], (last - self.mean) / self.std], 0)[f:f + L]    # frame 64 has no action: padding as in the video dataset
        return img, act, torch.tensor(e), torch.tensor(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", default=None, help="folder of the source videos (default: env CLOTH_SIM_ROOT, else <repo>/data/cloth_sim)")
    b.add_argument("--cache", default=None, help="cache folder (default: env CLOTH_SIM_CACHE, else <repo>/cache/cloth_sim)")
    b.add_argument("--workers", type=int, default=6)
    i = sub.add_parser("info")
    i.add_argument("--cache", default=None, help="cache folder (default: env CLOTH_SIM_CACHE, else <repo>/cache/cloth_sim)")
    a = ap.parse_args()
    if a.cmd == "build":
        rec = build_cache(a.root, a.cache, a.workers)
        print(json.dumps({k: v for k, v in rec.items() if k != "files"}, indent=1))
        for f, v in rec["files"].items():
            print(f"{v['sha256'][:16]}  {v['bytes']:>12}  {f}")
    else:
        c = a.cache or default_cache_dir()
        print(open(os.path.join(c, "cache_meta.json")).read())


if __name__ == "__main__":
    main()
