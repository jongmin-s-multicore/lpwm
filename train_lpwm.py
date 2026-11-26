"""
Single-GPU (or CPU) training of LPWM.
The loop is train_core.py, shared with train_lpwm_accelerate.py (DDP). Options (--log_root, --run_name, --resume, --ckpt_every, --ckpt_every_steps, --seed, --global_batch_size,
--num_workers, --log_every, --stop_after_steps, --log_steps, --log_state_hash, --no_noise) are described by --help and at the top of train_core.py.
"""
import os

import train_core as core
from utils.util_func import get_config

if __name__ == "__main__":
    parser = core.make_parser("LPWM Single-GPU Training")
    args = parser.parse_args()
    conf_path = args.dataset if args.dataset.endswith('json') else os.path.join('./configs', f'{args.dataset}.json')
    try:
        device_name = get_config(conf_path)['device']
    except FileNotFoundError:
        raise SystemExit("config file not found")
    core.run(args, core.SingleBackend(device_name))
