"""
Training loop of LPWM for the cloth_sim runs, shared by train_lpwm.py (one process) and train_lpwm_accelerate.py (DDP with HuggingFace Accelerate).
The model, the loss, the optimizer, the epoch summary and the validation are those of the original train_lpwm.py. Added:
  run folder      --log_root DIR, --run_name NAME (folder DIR/NAME, a path known in advance; without it DDMMYY_HHMMSS_<ds>_gddlp as before)
  data order      utils/train_data.py: the order of an epoch is a function of (data seed, epoch); a global batch is the same for 1 process of batch 2B and 2 processes of batch B
                  (--global_batch_size G sets the per-process batch to G / processes)
  checkpoints     <run>/checkpoints/epoch_NNNN.pth (weights, every --ckpt_every epochs) and resume.pth (everything, every epoch and every --ckpt_every_steps steps), utils/train_ckpt.py
  resume          --resume PATH|auto continues in the same run folder; at an epoch end or in the middle of an epoch (the batches already done are skipped in the same order);
                  model, Adam, histories, RNG of every rank, data order are restored. A resumed run draws the same numbers as an uninterrupted one (checked on CPU)
  DDP             only model and optimizer go through accelerate.prepare; the data sharding is ours. Validation, figures and files are written by the main process only; the other
                  processes wait at a barrier (--ddp_timeout_s must exceed the longest validation). A dead rank makes the others fail at the next collective or at the timeout.
  stdout          one line every --log_every steps (GPU values are read only then); tqdm writes to stderr
  checks          --log_steps PATH (per step and rank: dataset indices, episodes, offsets, loss; PATH.rank<r>.jsonl), --log_state_hash PATH (per-tensor sha256 of model and optimizer after a
                  resume and at every resume file; PATH.rank<r>.jsonl), --no_noise (posterior mean instead of sampling, dropout 0), --stop_after_steps N (save a resume file and exit)
"""
import argparse
import json
import os
import time
from datetime import timedelta

import matplotlib
import numpy as np
import torch
import torch.optim as optim
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.get_dataset import get_video_dataset
from eval.eval_gen_metrics import build_dlp_from_config, eval_lpwm_im_metric
from eval.eval_model import evaluate_validation_elbo_dyn, animate_trajectory_lpwm
from utils import train_ckpt as tc
from utils.loss_functions import calc_reconstruction_loss, LossLPIPS
from utils.train_data import ShardedEpochBatches
from utils.util_func import plot_keypoints_on_image_batch, prepare_logdir, save_config, log_line, \
    plot_bb_on_image_batch_from_z_scale_nms, plot_bb_on_image_batch_from_masks_nms, create_segmentation_map, get_config, \
    LinearWithWarmupScheduler, format_epoch_summary, plot_training_metrics, save_metrics_data, save_code_backup

matplotlib.use("Agg")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

METERS = ['loss', 'loss_rec', 'kl', 'kl_kp', 'kl_feat', 'kl_dyn', 'kl_scale', 'kl_depth', 'kl_obj_on', 'kl_context', 'psnr']
LOSS_KEY = {'loss': 'loss', 'loss_rec': 'loss_rec', 'kl': 'kl', 'kl_kp': 'loss_kl_kp', 'kl_feat': 'loss_kl_feat', 'kl_dyn': 'kl_dyn', 'kl_scale': 'loss_kl_scale',
            'kl_depth': 'loss_kl_depth', 'kl_obj_on': 'loss_kl_obj_on', 'kl_context': 'loss_kl_context', 'psnr': 'psnr'}


class Meter:
    """per-step scalars: add() keeps the device tensor, flush() reads all pending values with one host sync. `values` are python floats (the float32 values)"""

    def __init__(self):
        self.values, self._pending = [], []

    def add(self, t):
        t = t if torch.is_tensor(t) else torch.tensor(float(t))
        self._pending.append(t.detach().reshape(()))

    def flush(self):
        if self._pending:
            self.values.extend(torch.stack([p.float() for p in self._pending]).cpu().tolist())
            self._pending = []
        return self.values


class SingleBackend:
    """one process; the device comes from the config ('cuda...' -> that device if CUDA is available, else cpu)"""
    is_main, rank, world = True, 0, 1

    def __init__(self, device_name):
        self.device = torch.device(device_name if ('cuda' in device_name and torch.cuda.is_available()) else 'cpu')

    def prepare(self, model, optimizer):
        return model.to(self.device), optimizer

    def backward(self, loss):
        loss.backward()

    def unwrap(self, model):
        return model

    def wait(self):
        pass

    def gather_object(self, obj):
        return [obj]

    def broadcast_object(self, obj):
        return obj


class AccelBackend:
    """DDP through accelerate (accelerate launch, or torchrun with --cpu for the gloo checks). Only model and optimizer are prepared: the data sharding is utils/train_data.py"""

    def __init__(self, cpu=False, timeout_s=1800):
        from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        self.acc = Accelerator(cpu=cpu, kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False), InitProcessGroupKwargs(timeout=timedelta(seconds=timeout_s))])
        self.device, self.rank, self.world, self.is_main = self.acc.device, self.acc.process_index, self.acc.num_processes, self.acc.is_main_process

    def prepare(self, model, optimizer):
        return self.acc.prepare(model, optimizer)

    def backward(self, loss):
        self.acc.backward(loss)

    def unwrap(self, model):
        return self.acc.unwrap_model(model)

    def wait(self):
        self.acc.wait_for_everyone()

    def gather_object(self, obj):
        from accelerate.utils import gather_object
        return gather_object([obj])

    def broadcast_object(self, obj):
        from accelerate.utils import broadcast_object_list
        box = [obj]
        broadcast_object_list(box, from_process=0)
        return box[0]


def make_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("-d", "--dataset", type=str, default='balls_occlusion', help="dataset name (configs/<name>.json) or the path of a config .json")
    p.add_argument("--log_root", type=str, default='./', help="folder that gets the run folder (default: the current folder)")
    p.add_argument("--run_name", type=str, default=None, help="run folder name inside --log_root (default: DDMMYY_HHMMSS_<ds>_gddlp<prefix>)")
    p.add_argument("--resume", type=str, default=None, help="<run>/checkpoints/resume.pth to continue from, or `auto` (with --run_name): continue if the run folder has a resume file, else start")
    p.add_argument("--ckpt_every", type=int, default=1, help="weights file checkpoints/epoch_NNNN.pth every this many epochs (and after the last)")
    p.add_argument("--ckpt_every_steps", type=int, default=0, help="also write resume.pth every this many global steps in the middle of an epoch (0: only at epoch ends)")
    p.add_argument("--seed", type=int, default=None, help="seed of python, numpy, torch and of the data order (default: not seeded; the data order then uses seed 0)")
    p.add_argument("--global_batch_size", type=int, default=None, help="global batch; the per-process batch is this divided by the number of processes (default: config batch_size per process)")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader workers per process")
    p.add_argument("--log_every", type=int, default=50, help="one stdout line every this many steps")
    p.add_argument("--stop_after_steps", type=int, default=0, help="save a resume file and exit after this many global steps (0: off)")
    p.add_argument("--log_steps", type=str, default=None, help="per step and rank jsonl log (PATH.rank<r>.jsonl): dataset indices, episodes, offsets, loss (reads the loss every step)")
    p.add_argument("--log_steps_first", type=int, default=0, help="log only the first N global steps (0: all)")
    p.add_argument("--log_state_hash", type=str, default=None, help="jsonl of per-tensor sha256 of model and optimizer after a resume and at every resume file (PATH.rank<r>.jsonl)")
    p.add_argument("--no_noise", action="store_true", help="posterior mean instead of sampling in the forward (deterministic=True) and dropout 0")
    p.add_argument("--debug_die_at_step", type=int, default=0, help="test only: process --debug_die_rank exits (or hangs) at this global step")
    p.add_argument("--debug_die_rank", type=int, default=1)
    p.add_argument("--debug_dump_grads", type=str, default=None, help="test only: save the gradients of the first step to PATH.rank<r>.pt")
    p.add_argument("--debug_die_mode", choices=["exit", "hang"], default="exit")
    return p


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def train_ddlp(args, backend):
    conf_path = args.dataset if args.dataset.endswith('json') else os.path.join('./configs', f'{args.dataset}.json')
    # load config
    try:
        config = get_config(conf_path)
    except FileNotFoundError:
        raise SystemExit("config file not found")
    if args.ckpt_every < 1:
        raise SystemExit("--ckpt_every must be at least 1")
    world, rank = backend.world, backend.rank
    if args.global_batch_size is not None:
        if args.global_batch_size % world:
            raise SystemExit(f"--global_batch_size {args.global_batch_size} is not a multiple of the {world} processes")
        config['batch_size'] = args.global_batch_size // world
    if args.no_noise:
        config['dropout'] = 0.0
    if args.seed is not None:
        tc.set_seed(args.seed)                                  # the same initial weights in every process (DDP also broadcasts rank 0)
        config['seed'] = args.seed
    data_seed = args.seed if args.seed is not None else 0
    hparams = config  # to save a copy of the hyper-parameters
    device = backend.device

    # data and general
    ds = config['ds']
    ch = config['ch']  # image channels
    image_size = config['image_size']
    n_views = config.get('n_views', 1)
    root = config['root']  # dataset root
    run_prefix = config['run_prefix']
    load_model = config['load_model']
    pretrained_path = config['pretrained_path']  # path of pretrained model to load, if None, train from scratch

    # model
    timestep_horizon = config['timestep_horizon']
    pad_mode = config['pad_mode']
    n_kp_per_patch = config['n_kp_per_patch']  # kp per patch in prior, best to leave at 1
    n_kp_prior = config['n_kp_prior']  # number of prior kp to filter for the kl
    n_kp_enc = config['n_kp_enc']  # total posterior kp
    patch_size = config['patch_size']  # prior patch size
    anchor_s = config['anchor_s']  # posterior patch/glimpse ratio of image size

    # visual latent features
    features_dist = config.get('features_dist', 'gauss')
    learned_feature_dim = config['learned_feature_dim']
    learned_bg_feature_dim = config.get('learned_bg_feature_dim', learned_feature_dim)
    n_fg_categories = config.get('n_fg_categories', 8)  # Number of foreground feature categories (if categorical)
    n_fg_classes = config.get('n_fg_classes', 4)  # Number of foreground feature classes per category
    n_bg_categories = config.get('n_bg_categories', 4)  # Number of background feature categories
    n_bg_classes = config.get('n_bg_classes', 4)

    # latent context
    context_dist = config.get('context_dist', 'gauss')
    context_dim = config['context_dim']
    ctx_pool_mode = config.get("ctx_pool_mode", "none")
    n_ctx_categories = config.get('n_ctx_categories', 8)  # Number of context feature categories (if categorical)
    n_ctx_classes = config.get('n_ctx_classes', 4)  # Number of context feature classes per category

    dropout = config['dropout']
    use_resblock = config['use_resblock']

    # optimization
    batch_size = config['batch_size']
    lr = config['lr']
    num_epochs = config['num_epochs']
    start_epoch = config.get('start_epoch', 0)
    weight_decay = config['weight_decay']
    adam_betas = config['adam_betas']
    adam_eps = config['adam_eps']
    use_scheduler = config['use_scheduler']
    scheduler_gamma = config['scheduler_gamma']
    warmup_epoch = config['warmup_epoch']
    recon_loss_type = config['recon_loss_type']
    beta_kl = config['beta_kl']
    beta_dyn = config['beta_dyn']
    beta_rec = config['beta_rec']
    beta_dyn_rec = config['beta_dyn_rec']
    beta_obj = config.get('beta_obj', 0.0)  # beta_reg in the paper
    kl_balance = config['kl_balance']  # balance between visual features and the other particle attributes
    num_static_frames = config['num_static_frames']  # frames for which kl is calculated w.r.t constant prior params

    # priors
    scale_std = config['scale_std']
    offset_std = config['offset_std']
    obj_on_alpha = config['obj_on_alpha']  # transparency beta distribution "a"
    obj_on_beta = config['obj_on_beta']  # transparency beta distribution "b"

    # evaluation
    eval_epoch_freq = config['eval_epoch_freq']
    eval_im_metrics = config['eval_im_metrics']
    cond_steps = config['cond_steps']  # conditional frames for the dynamics module during inference
    ctx_for_eval = config.get('ctx_for_eval', False)

    # visualization
    iou_thresh = config['iou_thresh']  # threshold for NMS for plotting bounding boxes
    topk = min(config['topk'], config['n_kp_enc'])  # top-k particles to plot
    animation_horizon = config['animation_horizon']

    # transformer - PINT
    pint_enc_layers = config['pint_enc_layers']
    pint_enc_heads = config['pint_enc_heads']
    pint_ctx_layers = config['pint_ctx_layers']
    pint_ctx_heads = config['pint_ctx_heads']
    pint_dyn_layers = config['pint_dyn_layers']
    pint_dyn_heads = config['pint_dyn_heads']
    pint_dim = config['pint_dim']

    predict_delta = config['predict_delta']  # dynamics module predicts the delta from previous step

    normalize_rgb = config['normalize_rgb']
    obj_res_from_fc = config["obj_res_from_fc"]
    obj_ch_mult = config["obj_ch_mult"]
    obj_ch_mult_prior = config.get("obj_ch_mult_prior", obj_ch_mult)
    obj_base_ch = config["obj_base_ch"]
    obj_final_cnn_ch = config["obj_final_cnn_ch"]
    bg_res_from_fc = config["bg_res_from_fc"]
    bg_ch_mult = config["bg_ch_mult"]
    bg_base_ch = config["bg_base_ch"]
    bg_final_cnn_ch = config["bg_final_cnn_ch"]
    num_res_blocks = config["num_res_blocks"]
    cnn_mid_blocks = config.get('cnn_mid_blocks', False)
    mlp_hidden_dim = config.get('mlp_hidden_dim', 256)
    use_ep_done_mask = config.get('ep_done_mask', False)  # original
    # use_ep_done_mask = config.get('use_ep_done_mask', False)  # correct

    # actions
    action_condition = config.get('action_condition', False)
    action_dim = config.get('action_dim', 0)
    null_action_embed = config.get('null_action_embed', False)

    random_action_condition = config.get('random_action_condition', False)
    random_action_dim = config.get('random_action_dim', 0)

    # language
    language_condition = config.get('language_condition', False)
    language_embed_dim = config.get('language_embed_dim', 0)
    language_max_len = config.get('language_max_len', 32)

    # image goal condition
    img_goal_condition = config.get('image_goal_condition', False)

    # load data
    dataset = get_video_dataset(ds, root, seq_len=timestep_horizon + 1, mode='train', image_size=image_size)
    sampler = ShardedEpochBatches(len(dataset), batch_size, world_size=world, rank=rank, seed=data_seed)
    dataloader = DataLoader(dataset, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    global_batch = batch_size * world
    # model
    model = build_dlp_from_config(config, 'gddlp')
    model_info = model.info()
    if backend.is_main:
        print(model_info)

    # prepare saving location
    run_name = f'{ds}_gddlp' + run_prefix
    resume_state, resume_file = None, None
    if args.resume == 'auto':
        if args.run_name is None:
            raise SystemExit("--resume auto needs --run_name")
        auto = os.path.join(args.log_root, args.run_name, 'checkpoints', 'resume.pth')
        resume_file = auto if (os.path.exists(auto) or os.path.exists(auto[:-4] + '_prev.pth')) else None
    elif args.resume is not None:
        resume_file = args.resume
    if resume_file is None:
        if backend.is_main:
            if args.run_name is None:
                log_dir = prepare_logdir(runname=run_name, src_dir=args.log_root)
            else:
                log_dir = os.path.join(args.log_root, args.run_name)
                if os.path.exists(os.path.join(log_dir, 'checkpoints', 'resume.pth')):
                    raise SystemExit(f"{log_dir} already has a resume file: use --resume auto to continue it, or another --run_name")
                for sub in ('figures', 'saves'):
                    os.makedirs(os.path.join(log_dir, sub), exist_ok=True)
            os.makedirs(os.path.join(log_dir, 'checkpoints'), exist_ok=True)
        else:
            log_dir = None
        log_dir = backend.broadcast_object(log_dir)
        fig_dir, save_dir, ckpt_dir = (os.path.join(log_dir, s) for s in ('figures', 'saves', 'checkpoints'))
        if backend.is_main:
            save_config(log_dir, hparams)
            log_line(log_dir, model_info)
            # save a backup of the code for this run
            backup_info = save_code_backup('.', backup_dir=os.path.join(log_dir, 'saves', 'code_backup'))
            log_line(log_dir, backup_info)
            print(backup_info)
    else:
        # continue the run that wrote `resume_file`: same folder, next epoch (or the rest of the epoch)
        resume_state, used_file = tc.load_resume(resume_file)
        differences = tc.config_differences(resume_state['config'], hparams)
        if differences:
            raise SystemExit(f"config differs from the run that wrote {used_file} in keys that change the model, the loss or the data: {differences}")
        if resume_state['per_rank_batch'] * resume_state['world_size'] != global_batch:
            raise SystemExit(f"global batch {global_batch} differs from the {resume_state['per_rank_batch'] * resume_state['world_size']} of the run that wrote {used_file}")
        ckpt_dir = os.path.dirname(os.path.abspath(used_file))
        assert os.path.basename(ckpt_dir) == 'checkpoints', f"{used_file} is not in a run's checkpoints/ folder"
        log_dir = os.path.dirname(ckpt_dir)
        fig_dir, save_dir = os.path.join(log_dir, 'figures'), os.path.join(log_dir, 'saves')
        data_seed = resume_state['data_seed']
        if args.seed is not None and args.seed != data_seed:
            print(f"warning: --seed {args.seed} differs from the data seed {data_seed} of the run; the run's seed is used for the data order")
        sampler.seed = data_seed
        if backend.is_main:
            n_prev = len([f for f in os.listdir(log_dir) if f.startswith('hparams_resume')])
            save_config(log_dir, hparams, fname=f'hparams_resume_{n_prev + 1}')
            log_str = f'\nresumed from {os.path.abspath(used_file)}: epoch {resume_state["epoch"]}, {resume_state["batches_done"]} batches done, complete {resume_state["epoch_complete"]}, ' \
                      f'global step {resume_state["global_step"]} (saved {resume_state["saved_utc"]}, torch {resume_state["torch"]}); {world} processes\n'
            log_line(log_dir, log_str)
            print(log_str)
    resume_path = os.path.join(ckpt_dir, 'resume.pth')

    # get the range of the keypoints, it is [-1, 1] by default
    kp_range = model.kp_range
    # prepare loss functions
    if recon_loss_type == "vgg":
        recon_loss_func = LossLPIPS(normalized_rgb=normalize_rgb).to(device)
    else:
        recon_loss_func = calc_reconstruction_loss

    # optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=adam_betas, eps=adam_eps, weight_decay=weight_decay)
    if use_scheduler:
        scheduler = LinearWithWarmupScheduler(optimizer, gamma=scheduler_gamma, verbose=False,
                                              steps=(max(warmup_epoch, 1), max(warmup_epoch, 1) + 1),
                                              factors=(1.0, 1.0, 1.0 * scheduler_gamma))
    else:
        scheduler = None
    model, optimizer = backend.prepare(model, optimizer)
    model_u = backend.unwrap(model)
    if args.seed is not None:
        tc.set_seed(args.seed + 1000 * rank)                    # every process draws its own dropout and sampling noise

    if load_model and pretrained_path is not None and resume_state is None:
        try:
            model_u.load_state_dict(torch.load(pretrained_path, map_location=device, weights_only=False))
            print("loaded model from checkpoint")
        except:
            print("model checkpoint not found")

    # log statistics
    losses, losses_rec, losses_kl, losses_kl_kp, losses_kl_feat = [], [], [], [], []
    losses_kl_dyn, losses_kl_scale, losses_kl_depth, losses_kl_obj_on, losses_kl_context = [], [], [], [], []

    # initialize validation statistics
    valid_loss = best_valid_loss = 1e8
    valid_losses = []
    best_valid_epoch = 0

    # save PSNR values of the reconstruction
    psnrs = []

    # image metrics
    if eval_im_metrics:
        val_lpipss = []
        best_val_lpips_epoch = 0
        val_lpips = best_val_lpips = 1e8

    # iteration counter for the warmup epochs
    iter_per_epoch = sampler.batches_per_epoch
    global_step = 0
    warmup_iteration = 0
    max_warmup_iterations = int(0.8 * iter_per_epoch)

    def history():
        h = {'losses': losses, 'losses_rec': losses_rec, 'losses_kl': losses_kl, 'losses_kl_kp': losses_kl_kp,
             'losses_kl_feat': losses_kl_feat, 'losses_kl_dyn': losses_kl_dyn, 'losses_kl_scale': losses_kl_scale,
             'losses_kl_depth': losses_kl_depth, 'losses_kl_obj_on': losses_kl_obj_on,
             'losses_kl_context': losses_kl_context, 'valid_losses': valid_losses, 'psnrs': psnrs}
        if eval_im_metrics:
            h['val_lpipss'] = val_lpipss
        return h

    def scalars():
        s = {'valid_loss': valid_loss, 'best_valid_loss': best_valid_loss, 'best_valid_epoch': best_valid_epoch, 'warmup_iteration': warmup_iteration}
        if eval_im_metrics:
            s.update({'val_lpips': val_lpips, 'best_val_lpips': best_val_lpips, 'best_val_lpips_epoch': best_val_lpips_epoch})
        return s

    start_epoch, skip_batches, partial, pending_rng = config.get('start_epoch', 0), 0, None, None
    if resume_state is not None:
        # model, optimizer, histories, best-so-far records, RNG of this rank and the position in the data order
        model_u.load_state_dict(resume_state['model'])
        optimizer.load_state_dict(resume_state['optimizer'])
        if scheduler is not None and resume_state['scheduler'] is not None:
            scheduler.load_state_dict(resume_state['scheduler'])
        for name, values in resume_state['hist'].items():
            if name in history():  # val_lpipss is absent when the metrics are switched off
                history()[name][:] = values
        sc = resume_state['scalars']
        valid_loss, best_valid_loss, best_valid_epoch = sc['valid_loss'], sc['best_valid_loss'], sc['best_valid_epoch']
        warmup_iteration = sc['warmup_iteration']
        if eval_im_metrics and 'val_lpips' in sc:
            val_lpips, best_val_lpips, best_val_lpips_epoch = sc['val_lpips'], sc['best_val_lpips'], sc['best_val_lpips_epoch']
        global_step = resume_state['global_step']
        if resume_state['epoch_complete']:
            start_epoch = resume_state['epoch'] + 1
        else:
            start_epoch, skip_batches, partial = resume_state['epoch'], resume_state['batches_done'], resume_state['hist_partial']
        rngs = resume_state['rng']
        if len(rngs) != world:
            print(f"warning: the run was saved with {len(rngs)} processes, now {world}: the dropout and sampling noise cannot continue the same streams")
        if resume_state['epoch_complete'] and backend.is_main:
            e = resume_state['epoch']
            missing = os.path.join(ckpt_dir, f'epoch_{e:04d}.pth')
            if ((e + 1) % args.ckpt_every == 0 or e == num_epochs - 1) and not os.path.exists(missing):
                tc.atomic_save(resume_state['model'], missing)             # the run was stopped between the resume file and the epoch file: same weights
                print(f"wrote {missing}: the stop came after resume.pth and before this epoch file", flush=True)
        my_rng = rngs[rank] if rank < len(rngs) else rngs[0]
        if partial is None:
            tc.set_rng_state(my_rng)                            # epoch boundary: the next epoch draws its loader seed from this state, as in an uninterrupted run
        else:
            pending_rng = my_rng                                # mid-epoch: set below, after the loader of the running epoch has drawn its seed
        del resume_state
        if args.log_state_hash:
            append_jsonl(f"{args.log_state_hash}.rank{rank}.jsonl", {"event": "after_resume", "rank": rank, "world": world, "epoch": start_epoch, "skip_batches": skip_batches,
                                                                   "global_step": global_step, **tc.state_hashes(model_u, optimizer)})

    meters = {}

    def save_state(epoch, epoch_complete, batches_done):
        """resume.pth (all processes call: the RNG states are gathered, the main process writes)"""
        for m in meters.values():
            m.flush()
        rng_states = backend.gather_object(tc.get_rng_state())
        if backend.is_main:
            tc.write_resume(resume_path, tc.resume_state(model_u, optimizer, scheduler, hparams, epoch, epoch_complete, batches_done, global_step, history(),
                                                         {k: m.values for k, m in meters.items()}, scalars(), rng_states, data_seed, world, batch_size))
        if args.log_state_hash:
            append_jsonl(f"{args.log_state_hash}.rank{rank}.jsonl", {"event": "saved", "rank": rank, "world": world, "epoch": epoch, "epoch_complete": epoch_complete,
                                                                   "batches_done": batches_done, "global_step": global_step, **tc.state_hashes(model_u, optimizer)})
        backend.wait()

    if backend.is_main:
        print(f"training {ds}: {len(dataset)} sequences, global batch {global_batch} ({world} x {batch_size}), {iter_per_epoch} steps per epoch, epochs {start_epoch}..{num_epochs - 1}, "
              f"data seed {data_seed}, run folder {log_dir}", flush=True)
    stop_after_epoch = False
    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()
        sampler.set_epoch(epoch, skip=skip_batches if epoch == start_epoch else 0)
        model.train()
        meters.clear()
        meters.update({name: Meter() for name in METERS})
        if epoch == start_epoch and partial is not None:
            for name, values in partial.items():
                meters[name].values = list(values)
        step_in_epoch = sampler.skip
        t_log, n_since_log = time.time(), 0
        stop_now = False

        data_iter = iter(dataloader)                            # draws the loader's base seed from the global RNG
        if epoch == start_epoch and pending_rng is not None:
            tc.set_rng_state(pending_rng)                       # the RNG state saved in the middle of this epoch
        pbar = tqdm(iterable=data_iter, total=len(dataloader), disable=not backend.is_main, mininterval=30)
        for batch in pbar:
            x = batch[0].to(device, non_blocking=True)
            actions = None if not action_condition else batch[1].to(device, non_blocking=True)
            lang_str = None if not language_condition else batch[2]
            lang_embed = None if not language_condition else batch[3].to(device)
            ep_done_mask = None if not use_ep_done_mask else batch[-1].to(device)
            x_goal = None if not img_goal_condition else batch[3].to(device)
            warmup = (epoch < warmup_epoch)
            discount = None
            if n_views > 1:
                # expect: [bs, T, n_views, ...]
                x = x.permute(0, 2, 1, 3, 4, 5)
                x = x.reshape(-1, *x.shape[2:])  # [bs * n_views, T, ...]
                if x_goal is not None:
                    x_goal = x_goal.reshape(-1, *x_goal.shape[2:])  # [bs * n_views, ...]
                if actions is not None:
                    actions = actions.permute(0, 2, 1, 3)
                    actions = actions.reshape(-1, *actions.shape[2:])
                if ep_done_mask is not None:
                    ep_done_mask = ep_done_mask.permute(0, 2, 1)
                    ep_done_mask - ep_done_mask.reshape(-1, *ep_done_mask.shape[2:])
            model_output = model(x, actions=actions, lang_embed=lang_embed, warmup=warmup, with_loss=True,
                                 beta_kl=beta_kl,
                                 beta_dyn=beta_dyn, beta_rec=beta_rec, kl_balance=kl_balance,
                                 dynamic_discount=discount, recon_loss_type=recon_loss_type,
                                 recon_loss_func=recon_loss_func, beta_dyn_rec=beta_dyn_rec, beta_obj=beta_obj,
                                 done_mask=ep_done_mask, x_goal=x_goal, deterministic=args.no_noise)
            # calculate loss
            all_losses = model_output['loss_dict']
            loss = all_losses['loss']
            optimizer.zero_grad()
            backend.backward(loss)
            if args.debug_dump_grads and global_step == 0:      # test only: the gradients of the first step, after the all-reduce
                torch.save({n: p.grad.detach().cpu() for n, p in model_u.named_parameters() if p.grad is not None}, f"{args.debug_dump_grads}.rank{rank}.pt")
            optimizer.step()
            global_step += 1
            step_in_epoch += 1
            n_since_log += 1
            if args.debug_die_at_step and global_step == args.debug_die_at_step and rank == args.debug_die_rank:
                if args.debug_die_mode == "exit":
                    os._exit(1)
                while True:
                    time.sleep(1)
            # the per-step values stay on the device until the next log line (no host sync per step)
            for name in METERS:
                meters[name].add(all_losses[LOSS_KEY[name]])
            if args.log_steps and (args.log_steps_first == 0 or global_step <= args.log_steps_first):
                eps = batch[2].tolist() if torch.is_tensor(batch[2]) and batch[2].dim() == 1 else None
                ofs = batch[3].tolist() if torch.is_tensor(batch[3]) and batch[3].dim() == 1 else None
                append_jsonl(f"{args.log_steps}.rank{rank}.jsonl", {"epoch": epoch, "global_step": global_step, "step_in_epoch": step_in_epoch, "rank": rank, "world": world,
                                                                  "indices": sampler.batch_indices(epoch, step_in_epoch - 1), "episodes": eps, "offsets": ofs,
                                                                  "loss": float(loss.detach()), "loss_rec": float(all_losses['loss_rec']), "kl": float(all_losses['kl']),
                                                                  "kl_dyn": float(all_losses['kl_dyn'])})
            if global_step % args.log_every == 0:
                now = time.time()
                for m in meters.values():
                    m.flush()
                if backend.is_main:
                    w = {k: float(np.mean(m.values[-n_since_log:])) for k, m in meters.items()}
                    rate = n_since_log / max(now - t_log, 1e-9)
                    line = (f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z] epoch {epoch} step {step_in_epoch}/{iter_per_epoch} global {global_step} loss {w['loss']:.4g} "
                            f"rec {w['loss_rec']:.4g} kl {w['kl']:.4g} kl_dyn {w['kl_dyn']:.4g} psnr {w['psnr']:.3f} {rate:.2f} step/s {rate * global_batch:.1f} seq/s")
                    print(line, flush=True)
                    pbar.set_description_str(f'epoch #{epoch}' + (' (warmup)' if warmup else ''))
                t_log, n_since_log = now, 0
            epoch_ends_here = step_in_epoch == sampler.batches_per_epoch
            warmup_break = False
            if warmup:
                warmup_iteration += 1
                if warmup_iteration > max_warmup_iterations:     # the warmup epoch stops after 80 % of its steps
                    warmup_iteration = 0
                    warmup_break = epoch_ends_here = True
            want_stop = args.stop_after_steps > 0 and global_step >= args.stop_after_steps
            if not epoch_ends_here and (want_stop or (args.ckpt_every_steps > 0 and global_step % args.ckpt_every_steps == 0)):
                save_state(epoch, False, step_in_epoch)
                if want_stop:
                    stop_now = True
                    break
            elif want_stop:
                stop_after_epoch = True                          # the last step of the epoch: finish the epoch (end checkpoint) first
            if warmup_break:
                break
        pbar.close()
        if stop_now:
            if backend.is_main:
                print(f"stopped after {global_step} steps (--stop_after_steps), resume file {resume_path}", flush=True)
            return model_u
        for m in meters.values():
            m.flush()
        # unpack the last batch for the summary and the figures
        mu_p = model_output['kp_p']
        z_base = model_output['z_base']
        mu_offset = model_output['mu_offset']
        logvar_offset = model_output['logvar_offset']
        rec_x = model_output['rec_rgb']
        mu_scale = model_output['mu_scale']
        mu_depth = model_output['mu_depth']
        dec_objects_original = model_output['dec_objects_original']
        cropped_objects_original = model_output['cropped_objects_original']
        obj_on = model_output['obj_on']  # [batch_size, n_kp]
        alpha_masks = model_output['alpha_masks']  # [batch_size, n_kp, 1, h, w]
        # for plotting, confidence calculation
        mu_tot = z_base + mu_offset
        mu_tot = mu_tot.view(-1, *mu_tot.shape[2:])
        logvar_tot = logvar_offset
        logvar_tot = logvar_tot.view(-1, *logvar_tot.shape[2:])
        losses.append(np.mean(meters['loss'].values))
        losses_rec.append(np.mean(meters['loss_rec'].values))
        losses_kl.append(np.mean(meters['kl'].values))
        losses_kl_kp.append(np.mean(meters['kl_kp'].values))
        losses_kl_feat.append(np.mean(meters['kl_feat'].values))
        losses_kl_dyn.append(np.mean(meters['kl_dyn'].values))
        losses_kl_scale.append(np.mean(meters['kl_scale'].values))
        losses_kl_depth.append(np.mean(meters['kl_depth'].values))
        losses_kl_obj_on.append(np.mean(meters['kl_obj_on'].values))
        losses_kl_context.append(np.mean(meters['kl_context'].values))
        if len(meters['psnr'].values) > 0:
            psnrs.append(np.mean(meters['psnr'].values))
        # scheduler
        if use_scheduler:
            scheduler.step()
            if backend.is_main:
                curr_lr = scheduler.get_lr()
                lr_str = f'learning rate: {curr_lr}'
                print(curr_lr)
                log_line(log_dir, lr_str)

        if backend.is_main:
            # epoch summary
            log_str = format_epoch_summary(
                epoch=epoch,
                loss=losses[-1],
                loss_rec=losses_rec[-1],
                loss_kl=losses_kl[-1],
                kl_balance=kl_balance,
                loss_kl_kp=losses_kl_kp[-1],
                loss_kl_feat=losses_kl_feat[-1],
                loss_kl_scale=losses_kl_scale[-1],
                loss_kl_depth=losses_kl_depth[-1],
                loss_kl_obj_on=losses_kl_obj_on[-1],
                mu_tot=mu_tot,
                mu_offset=mu_offset,
                valid_loss=valid_loss,
                best_valid_loss=best_valid_loss,
                best_valid_epoch=best_valid_epoch,
                obj_on=obj_on,
                mu_scale=mu_scale,
                mu_depth=mu_depth,
                eval_epoch_freq=eval_epoch_freq,
                val_lpips=val_lpips if eval_im_metrics else None,
                best_val_lpips=best_val_lpips if eval_im_metrics else None,
                best_val_lpips_epoch=best_val_lpips_epoch if eval_im_metrics else None,
                psnr=psnrs[-1] if len(psnrs) > 0 else None,
                loss_kl_dyn=losses_kl_dyn[-1],
                loss_kl_context=losses_kl_context[-1]
            )
            print(log_str)
            log_line(log_dir, log_str)

        # validation, figures and animations: the main process only, on the unwrapped model; the other processes wait below
        if backend.is_main:
            if epoch % eval_epoch_freq == 0 or epoch == num_epochs - 1:
                x = x.view(-1, *x.shape[2:])
                # for plotting purposes
                mu_plot = mu_tot.clamp(min=kp_range[0], max=kp_range[1])
                max_imgs = 8
                img_with_kp = plot_keypoints_on_image_batch(mu_plot, x, radius=3,
                                                            thickness=1, max_imgs=max_imgs, kp_range=kp_range)
                img_with_kp_p = plot_keypoints_on_image_batch(mu_p, x, radius=3, thickness=1, max_imgs=max_imgs,
                                                              kp_range=kp_range)
                # top-k
                with torch.no_grad():
                    z_base_var = model_output['z_base_var']
                    z_base_var = z_base_var.view(-1, *z_base_var.shape[2:])
                    logvar_sum = z_base_var.sum(-1) * obj_on.view(-1, *obj_on.shape[2:]).squeeze(-1)  # [bs, n_kp]
                    logvar_topk = torch.topk(logvar_sum, k=topk, dim=-1, largest=False)
                    indices = logvar_topk[1]  # [batch_size, topk]
                    batch_indices = torch.arange(mu_tot.shape[0]).view(-1, 1).to(mu_tot.device)
                    topk_kp = mu_tot[batch_indices, indices]
                    # bounding boxes
                    bb_scores = -1 * logvar_sum
                    hard_threshold = None

                kp_batch = mu_plot
                scale_batch = mu_scale.view(-1, *mu_scale.shape[2:])
                img_with_masks_nms, nms_ind = plot_bb_on_image_batch_from_z_scale_nms(kp_batch, scale_batch, x,
                                                                                      scores=bb_scores,
                                                                                      iou_thresh=iou_thresh,
                                                                                      thickness=1, max_imgs=max_imgs,
                                                                                      hard_thresh=hard_threshold)
                alpha_masks = torch.where(alpha_masks < 0.05, 0.0, 1.0)
                if alpha_masks.shape[1] != bb_scores.shape[1]:
                    bb_scores = -1 * torch.topk(logvar_sum, k=alpha_masks.shape[1], dim=-1, largest=False)[0]
                img_with_masks_alpha_nms, _ = plot_bb_on_image_batch_from_masks_nms(alpha_masks, x, scores=bb_scores,
                                                                                    iou_thresh=iou_thresh, thickness=1,
                                                                                    max_imgs=max_imgs,
                                                                                    hard_thresh=hard_threshold)
                img_with_seg_maps = create_segmentation_map(x=x, masks=alpha_masks, scores=bb_scores, alpha=0.7)
                # hard_thresh: a general threshold for bb scores (set None to not use it)
                bb_str = f'\nbb scores: max: {bb_scores.max():.2f}, min: {bb_scores.min():.2f},' \
                         f' mean: {bb_scores.mean():.2f}\n'
                print(bb_str)
                log_line(log_dir, bb_str)
                img_with_kp_topk = plot_keypoints_on_image_batch(topk_kp.clamp(min=kp_range[0], max=kp_range[1]), x,
                                                                 radius=3, thickness=1, max_imgs=max_imgs,
                                                                 kp_range=kp_range)
                dec_objects = model_output['dec_objects']
                bg = model_output['bg_rgb']
                vutils.save_image(torch.cat([x[:max_imgs, -3:], img_with_kp[:max_imgs, -3:].to(device),
                                             rec_x[:max_imgs, -3:], img_with_kp_p[:max_imgs, -3:].to(device),
                                             img_with_kp_topk[:max_imgs, -3:].to(device),
                                             dec_objects[:max_imgs, -3:],
                                             img_with_masks_nms[:max_imgs, -3:].to(device),
                                             img_with_masks_alpha_nms[:max_imgs, -3:].to(device),
                                             img_with_seg_maps[:max_imgs, -3:],
                                             bg[:max_imgs, -3:]],
                                            dim=0).data.cpu(), '{}/image_{}.jpg'.format(fig_dir, epoch),
                                  nrow=8, pad_value=1)

                torch.save(model_u.state_dict(), os.path.join(save_dir, f'{ds}_gddlp{run_prefix}.pth'))
                animate_trajectory_lpwm(model_u, config, epoch, device=device, fig_dir=fig_dir,
                                        timestep_horizon=animation_horizon, num_trajetories=1,
                                        train=True, cond_steps=cond_steps)
                print("validation step...")
                valid_loss = evaluate_validation_elbo_dyn(model_u, config, epoch, batch_size=batch_size,
                                                          recon_loss_type=recon_loss_type, device=device,
                                                          save_image=True, fig_dir=fig_dir, topk=topk,
                                                          recon_loss_func=recon_loss_func, beta_rec=beta_rec,
                                                          beta_dyn=beta_dyn, iou_thresh=iou_thresh,
                                                          timestep_horizon=timestep_horizon, beta_dyn_rec=beta_dyn_rec,
                                                          beta_kl=beta_kl, kl_balance=kl_balance,
                                                          animation_horizon=animation_horizon, beta_obj=beta_obj)
                log_str = f'validation loss: {valid_loss:.3f}\n'
                print(log_str)
                log_line(log_dir, log_str)
                if best_valid_loss > valid_loss:
                    log_str = f'validation loss updated: {best_valid_loss:.3f} -> {valid_loss:.3f}\n'
                    print(log_str)
                    log_line(log_dir, log_str)
                    best_valid_loss = valid_loss
                    best_valid_epoch = epoch
                    torch.save(model_u.state_dict(),
                               os.path.join(save_dir,
                                            f'{ds}_gddlp{run_prefix}_best.pth'))
                torch.cuda.empty_cache()
                if eval_im_metrics and epoch > 0:
                    valid_imm_results = eval_lpwm_im_metric(model_u, device, config,
                                                            timestep_horizon=animation_horizon, val_mode='val',
                                                            eval_dir=log_dir, use_all_ctx=ctx_for_eval,
                                                            cond_steps=cond_steps, batch_size=batch_size)
                    log_str = f'validation: lpips: {valid_imm_results["lpips"]:.3f}, '
                    log_str += f'psnr: {valid_imm_results["psnr"]:.3f}, ssim: {valid_imm_results["ssim"]:.3f}\n'
                    val_lpips = valid_imm_results['lpips']
                    print(log_str)
                    log_line(log_dir, log_str)
                    if (not torch.isinf(torch.tensor(val_lpips))) and (best_val_lpips > val_lpips):
                        log_str = f'validation lpips updated: {best_val_lpips:.3f} -> {val_lpips:.3f}\n'
                        print(log_str)
                        log_line(log_dir, log_str)
                        best_val_lpips = val_lpips
                        best_val_lpips_epoch = epoch
                        torch.save(model_u.state_dict(),
                                   os.path.join(save_dir, f'{ds}_gddlp{run_prefix}_best_lpips.pth'))
                    torch.cuda.empty_cache()
        backend.wait()
        valid_losses.append(valid_loss)
        if eval_im_metrics:
            val_lpipss.append(val_lpips)
        # plot graphs
        if backend.is_main and epoch > start_epoch:
            metrics_data = [
                (losses[1:], "Total Loss", "#2d72bc", True),
                (losses_kl[1:], "KL Loss", "#c92a2a", True),
                (losses_rec[1:], "Reconstruction Loss", "#087f5b", True),
                (valid_losses[1:], "Validation Loss", "#862e9c", True),
            ]
            save_metrics_data(metrics_data, run_name, save_dir=os.path.join(save_dir, 'metrics'))
            plot_training_metrics(metrics_data, run_name, fig_dir, max_plots_per_figure=4)

        # end of the epoch: the resume file first (it takes the RNG states), then the weights file and one line of epochs.jsonl. A runner that stops the run as soon as a new
        # epoch_NNNN.pth appears therefore finds resume.pth already final.
        save_state(epoch, True, 0)
        ckpt_name = None
        if backend.is_main:
            if (epoch + 1) % args.ckpt_every == 0 or epoch == num_epochs - 1:
                ckpt_name = f'epoch_{epoch:04d}.pth'
                tc.atomic_save(model_u.state_dict(), os.path.join(ckpt_dir, ckpt_name))
            entry = {'epoch': epoch, 'epochs_done': epoch + 1, 'global_step': global_step, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                     'seconds': round(time.time() - epoch_start_time, 1), 'world_size': world, 'global_batch': global_batch, 'loss': float(losses[-1]),
                     'loss_rec': float(losses_rec[-1]), 'loss_kl': float(losses_kl[-1]), 'loss_kl_dyn': float(losses_kl_dyn[-1]),
                     'psnr': float(psnrs[-1]) if len(psnrs) > 0 else None, 'valid_loss': float(valid_loss), 'best_valid_loss': float(best_valid_loss),
                     'best_valid_epoch': best_valid_epoch, 'ckpt': ckpt_name}
            if eval_im_metrics:
                entry.update({'val_lpips': float(val_lpips), 'best_val_lpips': float(best_val_lpips), 'best_val_lpips_epoch': best_val_lpips_epoch})
            append_jsonl(os.path.join(log_dir, 'epochs.jsonl'), entry)
        if stop_after_epoch:
            if backend.is_main:
                print(f"stopped after epoch {epoch} ({global_step} steps, --stop_after_steps), resume file {resume_path}", flush=True)
            return model_u
    if backend.is_main:
        print(f"training done: {num_epochs} epochs, {global_step} steps", flush=True)
    return model_u


def run(args, backend):
    return train_ddlp(args, backend)
