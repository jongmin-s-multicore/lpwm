"""GPU smoke of the LPWM cloth_sim training: GPU memory and three speeds (real training, one batch kept on the GPU, the DataLoader alone) for several batch sizes.
The script itself uses no GPU number: the caller gives CUDA_VISIBLE_DEVICES; the first visible device is cuda:0 (cuda:LOCAL_RANK with several processes).

  one GPU:   cd <repo> && CUDA_VISIBLE_DEVICES=0 python tools/smoke_cloth_sim.py --mode single --batches 1,2,3 --out smoke/gpu1.json
  two GPUs:  cd <repo> && CUDA_VISIBLE_DEVICES=0,1 accelerate launch --config_file accel_conf_2gpu.yml tools/smoke_cloth_sim.py --mode ddp --batches 2,4,6 --context_mib 1000 --out smoke/gpu2.json
  (--batches are GLOBAL batches; the per-process batch is batch / processes. In ddp mode the same global batches as the one-GPU run give the 1 GPU against 2 GPU comparison.
   On the 24 GB RTX 3090 / 3090 Ti one sequence needs about 6 GB of activations (measured: global batch 2 = 15.6 GB reserved, 4 = out of memory), so the lists are short.)
  CPU dry run of the script: CUDA_VISIBLE_DEVICES= python tools/smoke_cloth_sim.py --config configs/cloth_sim_tiny.json --batches 2,4 --steps 3 --warmup_steps 1 --out <json>

For every batch size a fresh model and optimizer are built (peak memory counters reset) and, with no `.item()` or other GPU read in the timed loops (one synchronize at the end):
  train_*        the real DataLoader (the data order and the workers of train_core.py, --num_workers per process): training step/s and sequences/s (= global batch x step/s)
  gpu_batch_*    one batch kept on the GPU and trained on repeatedly: the speed without data loading (the upper bound of train_*)
  loader_*       the DataLoader alone, no model (batch/s, sequences/s)
  memory         torch max_memory_reserved / max_memory_allocated of every process, `proc_used_mib` = what nvidia-smi --query-compute-apps reports for the process (CUDA context included),
                 `est_mib` = max(reserved + 500, proc_used_mib) of the largest process
  oom            a batch size that runs out of memory is recorded and the sweep STOPS there (a larger batch needs more memory); so does a batch whose est_mib is over --limit_mib.
                 The PyTorch allocator is capped at limit_mib - context_mib (torch.cuda.set_per_process_memory_fraction), so the out of memory comes from PyTorch and is caught here before
                 the GPU has no free memory left (a job that fills the GPU completely can be stopped by the driver or a memory watchdog before it writes anything).
                 context_mib (CUDA context, NCCL buffers: memory outside the allocator) starts at --context_mib and grows to the overhead measured on the first batch (nvidia-smi - reserved) + 100.
                 In ddp mode both ranks see the same size, so both fail the same step; if only one rank fails the other waits for --ddp_timeout_s.
progress         every finished batch size is also appended to <out>.progress.jsonl at once (never overwritten, one line per batch and run), so a stopped job keeps its numbers.
Result json: made_utc, mode, world_size, gpus, limit_mib, memory_cap_mib, stopped (why the sweep ended), results[] (one entry per global batch, keys above), largest_batch_under_limit (the largest global batch without
OOM whose est_mib <= limit_mib), best_train_seq_per_s = max over results of train_seq_per_s. A 1 GPU file (gpu1.json) and a 2 GPU file (gpu2.json) are compared at the same global batch through
results[i].train_seq_per_s.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import train_core as core  # noqa: E402
from datasets.get_dataset import get_video_dataset  # noqa: E402
from eval.eval_gen_metrics import build_dlp_from_config  # noqa: E402
from utils.loss_functions import LossLPIPS, calc_reconstruction_loss  # noqa: E402
from utils.train_data import ShardedEpochBatches  # noqa: E402


def mib(n):
    return None if n is None else round(n / 2 ** 20, 1)


def proc_used_mib():
    """nvidia-smi's number for this process (all GPUs it can see), or None"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        for line in out.splitlines():
            pid, used = [t.strip() for t in line.split(",")]
            if int(pid) == os.getpid():
                return float(used)
    except Exception:
        pass
    return None


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def one_step(model, optimizer, backend, x, a, cfg, loss_func):
    out = model(x, actions=a, lang_embed=None, warmup=False, with_loss=True, beta_kl=cfg['beta_kl'], beta_dyn=cfg['beta_dyn'], beta_rec=cfg['beta_rec'], kl_balance=cfg['kl_balance'],
                dynamic_discount=None, recon_loss_type=cfg['recon_loss_type'], recon_loss_func=loss_func, beta_dyn_rec=cfg['beta_dyn_rec'], beta_obj=cfg.get('beta_obj', 0.0),
                done_mask=None, x_goal=None)
    loss = out['loss_dict']['loss']
    optimizer.zero_grad()
    backend.backward(loss)
    optimizer.step()
    return loss.detach()


def set_cap(device, limit_mib, context_mib):
    """caps the PyTorch allocator of this process at limit_mib - context_mib, so that PyTorch raises the OOM before the GPU memory is full; returns the cap in MiB"""
    # set_per_process_memory_fraction wants an integer index (or a torch.device WITH an index), not torch.device("cuda") (which raised a ValueError)
    idx = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    total = torch.cuda.mem_get_info(idx)[1] / 2 ** 20            # the total the allocator takes the fraction of (cudaMemGetInfo), a little below the nvidia-smi total
    cap = max(limit_mib - context_mib, 1024.0)
    torch.cuda.set_per_process_memory_fraction(float(min(cap / total, 1.0)), idx)
    return round(cap, 1)


def measure(cfg, backend, global_batch, steps, warmup_steps, num_workers, fake_oom_at=0):
    device, world, rank = backend.device, backend.world, backend.rank
    b = global_batch // world
    res = {"global_batch": global_batch, "per_rank_batch": b, "oom": False}
    model = optimizer = dl = it = bt = None
    try:
        if fake_oom_at and global_batch >= fake_oom_at:       # test only: the path of a real out of memory on a CPU
            raise torch.OutOfMemoryError(f"fake out of memory at global batch {global_batch} (--debug_fake_oom_at)")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model = build_dlp_from_config(cfg, 'gddlp')
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], betas=cfg['adam_betas'], eps=cfg['adam_eps'], weight_decay=cfg['weight_decay'])
        model, optimizer = backend.prepare(model, optimizer)
        model.train()
        loss_func = LossLPIPS(normalized_rgb=cfg['normalize_rgb']).to(device) if cfg['recon_loss_type'] == 'vgg' else calc_reconstruction_loss
        ds = get_video_dataset(cfg['ds'], cfg['root'], seq_len=cfg['timestep_horizon'] + 1, mode='train', image_size=cfg['image_size'])
        need = steps + warmup_steps
        sampler = ShardedEpochBatches(len(ds), b, world_size=world, rank=rank, seed=0)
        if sampler.batches_per_epoch < need:
            raise SystemExit(f"{len(ds)} sequences give {sampler.batches_per_epoch} steps of global batch {global_batch}; {need} are needed (use --steps / CLOTH_SIM_MAX_EPISODES)")
        sampler.set_epoch(0)
        dl = DataLoader(ds, batch_sampler=sampler, num_workers=num_workers, pin_memory=True)
        # (1) the real DataLoader
        it = iter(dl)
        for _ in range(warmup_steps):
            bt = next(it)
            one_step(model, optimizer, backend, bt[0].to(device, non_blocking=True), bt[1].to(device, non_blocking=True), cfg, loss_func)
        sync(device)
        backend.wait()
        t = time.time()
        for _ in range(steps):
            bt = next(it)
            one_step(model, optimizer, backend, bt[0].to(device, non_blocking=True), bt[1].to(device, non_blocking=True), cfg, loss_func)
        sync(device)
        backend.wait()
        res["train_steps_per_s"] = steps / (time.time() - t)
        res["train_seq_per_s"] = res["train_steps_per_s"] * global_batch
        del it
        # (2) one batch on the GPU
        x, a = bt[0].to(device), bt[1].to(device)
        for _ in range(warmup_steps):
            one_step(model, optimizer, backend, x, a, cfg, loss_func)
        sync(device)
        backend.wait()
        t = time.time()
        for _ in range(steps):
            one_step(model, optimizer, backend, x, a, cfg, loss_func)
        sync(device)
        backend.wait()
        res["gpu_batch_steps_per_s"] = steps / (time.time() - t)
        res["gpu_batch_seq_per_s"] = res["gpu_batch_steps_per_s"] * global_batch
        res["train_vs_gpu_batch"] = res["train_steps_per_s"] / res["gpu_batch_steps_per_s"]
        # memory of the training loops
        if device.type == "cuda":
            res["max_memory_reserved_mib"] = mib(torch.cuda.max_memory_reserved(device))
            res["max_memory_allocated_mib"] = mib(torch.cuda.max_memory_allocated(device))
            res["proc_used_mib"] = proc_used_mib()
            res["est_mib"] = max(res["max_memory_reserved_mib"] + 500, res["proc_used_mib"] or 0)
        del model, optimizer, x, a, bt
        # (3) the DataLoader alone
        dl2 = DataLoader(ds, batch_sampler=sampler, num_workers=num_workers, pin_memory=True)
        sampler.set_epoch(1)
        it2 = iter(dl2)
        for _ in range(warmup_steps):
            next(it2)
        t = time.time()
        for _ in range(steps):
            next(it2)
        res["loader_batches_per_s"] = steps / (time.time() - t)
        res["loader_seq_per_s"] = res["loader_batches_per_s"] * global_batch
        del it2, dl2
    except torch.OutOfMemoryError as e:
        res["oom"] = True
        res["oom_message"] = str(e).splitlines()[0][:200]
        if device.type == "cuda":
            res["max_memory_reserved_mib"] = mib(torch.cuda.max_memory_reserved(device))
    finally:
        model = optimizer = dl = it = bt = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["single", "ddp"], default="single")
    ap.add_argument("--config", default=str(REPO / "configs" / "cloth_sim.json"))
    ap.add_argument("--batches", default="1,2,3", help="GLOBAL batch sizes, ascending (the sweep stops at the first out of memory)")
    ap.add_argument("--context_mib", type=float, default=600.0, help="memory outside the PyTorch allocator (CUDA context, NCCL): the allocator cap is limit_mib - this (use about 1000 with two GPUs)")
    ap.add_argument("--no_cap", action="store_true", help="do not cap the allocator (then a real out of memory may stop the job before anything is written)")
    ap.add_argument("--debug_fake_oom_at", type=int, default=0, help="test only: from this global batch on, raise torch.OutOfMemoryError instead of running")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup_steps", type=int, default=3)
    ap.add_argument("--num_workers", type=int, default=8, help="DataLoader workers per process")
    ap.add_argument("--limit_mib", type=float, default=22500.0, help="GPU memory the sweep may use in MiB (the default is for a 24 GB GPU)")
    ap.add_argument("--ddp_timeout_s", type=int, default=600)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", required=True)
    return ap


def main():
    a = make_parser().parse_args()
    cfg = json.load(open(a.config))
    if a.mode == "ddp":
        backend = core.AccelBackend(cpu=a.cpu, timeout_s=a.ddp_timeout_s)
    else:
        backend = core.SingleBackend("cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda")
    if backend.is_main and os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: not overwritten")
    if backend.is_main:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)       # the progress file is written after every batch size, long before the end
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = backend.device
    context_mib, cap_mib = a.context_mib, None
    if device.type == "cuda" and not a.no_cap:
        cap_mib = set_cap(device, a.limit_mib, context_mib)
    progress = a.out + ".progress.jsonl"
    run_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if backend.is_main:
        print(f"memory limit {a.limit_mib:.0f} MiB, allocator cap {cap_mib} MiB (context allowance {context_mib:.0f} MiB), global batches {a.batches}", flush=True)
    results, stopped = [], "the batch list is finished"
    for g in [int(v) for v in a.batches.split(",")]:
        if g % backend.world:
            if backend.is_main:
                print(f"global batch {g} is not a multiple of {backend.world} processes: skipped", flush=True)
            continue
        if backend.is_main:
            print(f"global batch {g}: start", flush=True)
        r = measure(cfg, backend, g, a.steps, a.warmup_steps, a.num_workers, a.debug_fake_oom_at)
        per_rank = backend.gather_object({k: r.get(k) for k in ("oom", "oom_message", "max_memory_reserved_mib", "max_memory_allocated_mib", "proc_used_mib", "est_mib")})
        r_out = dict(r)
        for k in ("max_memory_reserved_mib", "max_memory_allocated_mib", "proc_used_mib"):
            r_out[k] = [p.get(k) for p in per_rank]
        r_out["est_mib"] = max([p["est_mib"] for p in per_rank if p.get("est_mib") is not None], default=None)
        r_out["oom"] = any(p["oom"] for p in per_rank)
        results.append(r_out)
        if backend.is_main:
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r_out.items()}), flush=True)
            try:
                with open(progress, "a") as f:                   # kept even if the job is stopped later
                    f.write(json.dumps({"run_utc": run_utc, "mode": a.mode, "world_size": backend.world, **r_out}) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            except OSError as e:                                 # a progress file that cannot be written must not stop the sweep
                print(f"warning: progress file {progress} not written: {e}", flush=True)
        # the same decision in every process: per_rank is the gathered list
        if r_out["oom"]:
            stopped = f"out of memory at global batch {g}; the larger batches are not tried"
            break
        if r_out["est_mib"] is not None and r_out["est_mib"] > a.limit_mib:
            stopped = f"est_mib {r_out['est_mib']} is over limit_mib {a.limit_mib:.0f} at global batch {g}; the larger batches are not tried"
            break
        heads = [p["proc_used_mib"] - p["max_memory_reserved_mib"] for p in per_rank if p.get("proc_used_mib") is not None and p.get("max_memory_reserved_mib") is not None]
        if heads and cap_mib is not None and max(heads) + 100 > context_mib:
            context_mib = max(heads) + 100
            cap_mib = set_cap(device, a.limit_mib, context_mib)
            if backend.is_main:
                print(f"memory outside the allocator is {max(heads):.0f} MiB: allocator cap now {cap_mib} MiB", flush=True)
    if backend.is_main:
        ok = [r for r in results if not r["oom"] and (r["est_mib"] is None or r["est_mib"] <= a.limit_mib)]
        best = max((r["train_seq_per_s"] for r in results if "train_seq_per_s" in r), default=None)
        out = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": "tools/smoke_cloth_sim.py", "mode": a.mode, "world_size": backend.world, "config": os.path.abspath(a.config),
               "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch": str(torch.__version__), "limit_mib": a.limit_mib, "steps": a.steps,
               "warmup_steps": a.warmup_steps, "num_workers": a.num_workers, "memory_cap_mib": cap_mib, "context_mib_final": context_mib, "stopped": stopped,
               "progress_file": progress, "results": results, "largest_batch_under_limit": max((r["global_batch"] for r in ok), default=None),
               "best_train_seq_per_s": best, "throughput_key": "results[i].train_seq_per_s (sequences per second, global batch x step/s) at the same global_batch in the 1 GPU and the 2 GPU file"}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out + ".tmp", "w") as f:
            json.dump(out, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
        print(f"largest batch under {a.limit_mib:.0f} MiB: {out['largest_batch_under_limit']}; best train_seq_per_s {best}; written {a.out}", flush=True)
    backend.wait()


if __name__ == "__main__":
    main()
