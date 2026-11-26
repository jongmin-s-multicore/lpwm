"""
Main LPWM training function for multi-GPU machines (DDP with HuggingFace Accelerate: https://huggingface.co/docs/accelerate/index).
The loop is train_core.py, shared with train_lpwm.py. The number of processes is `num_processes` of the accelerate config (accel_conf_2gpu.yml: 2). The GPUs are not named here:
the caller gives CUDA_VISIBLE_DEVICES (the original script set it to GPUS = ["0", "1", "2", "3"] and overrode the caller).
  CUDA_VISIBLE_DEVICES=0,1 accelerate launch --config_file accel_conf_2gpu.yml train_lpwm_accelerate.py -d configs/cloth_sim.json --log_root DIR --run_name NAME --global_batch_size 8
  (CPU check with gloo: torchrun --nproc_per_node 2 train_lpwm_accelerate.py --cpu ...)
The global batch of the config's `batch_size` per process, or --global_batch_size G divided by the processes, so that 1 and 2 processes see the same global batches.
--ddp_timeout_s is the time a process waits for the others (a dead rank makes the rest fail at the next collective or after this time); it must exceed the longest validation of the
main process, during which the others wait at a barrier.
"""
import train_core as core

if __name__ == "__main__":
    parser = core.make_parser("LPWM multi-GPU training (accelerate)")
    parser.add_argument("--cpu", action="store_true", help="run on CPU (gloo) for checks")
    parser.add_argument("--ddp_timeout_s", type=int, default=1800, help="timeout of the process group in seconds")
    args = parser.parse_args()
    core.run(args, core.AccelBackend(cpu=args.cpu, timeout_s=args.ddp_timeout_s))
