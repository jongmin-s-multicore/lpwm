"""Checkpoint, seed, resume and state-hash helpers of train_core.py (train_lpwm.py and train_lpwm_accelerate.py).

Files of a run, <run dir>/checkpoints/:
  epoch_<NNNN>.pth   weights only (plain state_dict, 449 MB), written once after epoch NNNN (the number of the log line `epoch #NNNN`, counted from 0; NNNN + 1 epochs are done)
                     every --ckpt_every epochs and after the last epoch. Never overwritten. Eval scripts take it with --checkpoint.
  resume.pth         everything needed to continue (below), rewritten at the end of every epoch and every --ckpt_every_steps steps. resume_prev.pth is the file it replaced.
Writing is atomic: <name>.tmp first, then os.replace, so a reader never sees a half-written file and `epoch_*.pth` matches finished files only. load_resume() reads resume.pth and,
when that cannot be read, resume_prev.pth.
resume.pth holds: model, optimizer (Adam moments, param_groups), scheduler, config, loss histories of finished epochs (`hist`) and of the running epoch (`hist_partial`), best-so-far
records, epoch, whether the epoch is finished, the number of global batches already done in it, global_step, the data seed, world size and per-rank batch, and the RNG states of python, numpy,
torch (CPU and the current CUDA device) of every rank. It is taken after validation and plots, at the very end of the epoch (or right after the optimizer step for a mid-epoch file), so a
resumed run draws the same numbers as an uninterrupted one. Loaded with weights_only=True: only tensors, numbers, strings, lists, dicts.
"""
import hashlib
import json
import os
import random
import time

import numpy as np
import torch

FORMAT = 2
# keys of the config that may differ between a run and its resume: they change what runs next, not the model, the loss or the data
RESUME_MAY_DIFFER = {"num_epochs", "device", "root", "eval_epoch_freq", "start_epoch", "load_model", "pretrained_path", "batch_size",
                     "animation_fps", "topk", "iou_thresh", "eval_im_metrics", "ctx_for_eval", "_placeholders", "seed"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_rng_state():
    s = np.random.get_state()
    out = {"python": random.getstate(), "numpy": (s[0], s[1].tolist(), int(s[2]), int(s[3]), float(s[4])), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state()
    return out


def set_rng_state(state):
    py = state["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"].cpu())


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_resume(path, state):
    """resume.pth: temporary file, the file it replaces is kept as <name>_prev.pth, then the new file takes the name"""
    tmp = path + ".tmp"
    torch.save(state, tmp)
    if os.path.exists(path):
        os.replace(path, path[:-4] + "_prev.pth")
    os.replace(tmp, path)


def load_resume(path):
    """-> (state, the file it was read from). Tries `path`, then <name>_prev.pth"""
    errors = []
    for p in (path, path[:-4] + "_prev.pth"):
        if not os.path.exists(p):
            continue
        try:
            state = torch.load(p, map_location="cpu", weights_only=True)
            if state.get("format") != FORMAT:
                raise ValueError(f"resume file format {state.get('format')}, this code reads {FORMAT}")
            return state, p
        except Exception as e:
            errors.append(f"{p}: {type(e).__name__}: {e}")
    raise SystemExit("no readable resume file: " + ("; ".join(errors) if errors else f"{path} does not exist"))


def config_differences(saved, current, may_differ=RESUME_MAY_DIFFER):
    """{key: (saved value, current value)} of the keys that differ and may not (a key that one side lacks counts as None)"""
    out = {}
    for k in sorted(set(saved) | set(current)):
        if k in may_differ:
            continue
        a, b = saved.get(k), current.get(k)
        if a != b:
            out[k] = (a, b)
    return out


def _plain(v):
    """numpy scalars -> python numbers (weights_only loading accepts no numpy objects)"""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


def resume_state(model, optimizer, scheduler, config, epoch, epoch_complete, batches_done, global_step, hist, hist_partial, scalars, rng_states, data_seed, world_size, per_rank_batch):
    """the dict train_core.py saves; `model` is the unwrapped module; hist and hist_partial = {name: list of floats}, scalars = {name: float / int}, rng_states = one get_rng_state() per rank"""
    return {"format": FORMAT, "epoch": int(epoch), "epoch_complete": bool(epoch_complete), "batches_done": int(batches_done), "global_step": int(global_step),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict() if scheduler is not None else None, "config": dict(config),
            "hist": {k: [float(v) for v in vs] for k, vs in hist.items()}, "hist_partial": {k: [float(v) for v in vs] for k, vs in hist_partial.items()},
            "scalars": {k: _plain(v) for k, v in scalars.items()}, "rng": list(rng_states), "data_seed": int(data_seed), "world_size": int(world_size),
            "per_rank_batch": int(per_rank_batch), "torch": str(torch.__version__), "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def tensor_sha256(t):
    """sha256 of the bytes of a tensor (any dtype, any device)"""
    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def state_hashes(model, optimizer):
    """per-tensor sha256 of the model state_dict and of the optimizer state (every state tensor, indexed by parameter position) and sha256 of the param_groups json"""
    out = {"model": {k: tensor_sha256(v) for k, v in model.state_dict().items()}, "optimizer": {}}
    sd = optimizer.state_dict()
    out["optimizer"]["param_groups"] = hashlib.sha256(json.dumps(sd["param_groups"], sort_keys=True, default=str).encode()).hexdigest()
    out["optimizer"]["state"] = {str(i): {k: (tensor_sha256(v) if torch.is_tensor(v) else hashlib.sha256(repr(v).encode()).hexdigest()) for k, v in st.items()} for i, st in sd["state"].items()}
    return out
