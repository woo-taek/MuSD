# Copyright (c) 2024, Mingyuan Zhou. All rights reserved.
# Modifications copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Train a MuSD few-step student of Stable Diffusion 3.5 Medium.

The defaults are the released 1024 px recipe (2 steps, t = 1000 and 700). Build the latent/text cache
with ``prepare_cache.py`` first; training reads only the cache. Example (one node, 2 GPUs)::

    torchrun --standalone --nproc_per_node 2 train.py --outdir runs/musd-1024 \\
        --cache data/cache/part0 --cache data/cache/part1 \\
        --model stabilityai/stable-diffusion-3.5-medium --seed 0
"""

import json
import os

# torchrun sets OMP_NUM_THREADS=1; MKL's own nested threading then races in some VML kernels on first use.
os.environ.setdefault("MKL_NUM_THREADS", "1")
import re  # noqa: E402

import click  # noqa: E402
import torch  # noqa: E402

from musd import utils  # noqa: E402
from musd.training_loop import training_loop  # noqa: E402


class CommaSeparatedList(click.ParamType):
    name = "list"

    def convert(self, value, param, ctx):
        if value is None or str(value).lower() == "none" or value == "":
            return []
        return str(value).split(",")


def find_latest_checkpoint(path):
    """``path`` itself if it is a file, else the newest ``training-state-*.pt`` below it."""

    if path is None or os.path.isfile(path):
        return path
    latest, latest_number = None, -1
    for root, _dirs, files in os.walk(path):
        for file in files:
            m = re.fullmatch(r"training-state-(\d+).pt", file)
            if m and int(m.group(1)) > latest_number:
                latest, latest_number = os.path.join(root, file), int(m.group(1))
    return latest


@click.command()
# I/O
@click.option("--outdir", type=str, required=True, help="Run directory (created if missing).")
@click.option("--cache", "cache_path", type=str, required=True, multiple=True,
              help="Latent/text cache directory; repeat to mix several.")
@click.option("--cache-weights", type=str, default=None, help="Comma list of per-cache weights (default: by size).")
@click.option("--model", type=str, default="stabilityai/stable-diffusion-3.5-medium", show_default=True,
              help="Diffusers repo or folder of the teacher (the student starts from it).")
@click.option("--resume", type=str, default=None, help="Run directory or training-state-*.pt to resume from.")
@click.option("--seed", type=int, default=None, help="Random seed (default: drawn at random).")
@click.option("-n", "--dry-run", is_flag=True, help="Print the options and exit.")
# data
@click.option("--workers", type=click.IntRange(min=0), default=4, show_default=True)
@click.option("--max-size", type=int, default=None, help="Use only the first N pairs of each cache.")
@click.option("--resample-latents", type=bool, default=True, show_default=True,
              help="Draw a fresh VAE latent sample per item (needs latent_std.npy).")
@click.option("--xflip", type=bool, default=False, show_default=True)
@click.option("--caption-dropout", type=click.FloatRange(min=0, max=1), default=0.1, show_default=True)
# schedule
@click.option("--batch", type=click.IntRange(min=1), default=256, show_default=True, help="Global batch size.")
@click.option("--batch-gpu", type=click.IntRange(min=1), default=None, help="Per-GPU micro-batch (gradient accumulation).")
@click.option("--duration", type=click.FloatRange(min=0, min_open=True), default=0.5, show_default=True,
              help="Training length in millions of images.")
@click.option("--lr", type=click.FloatRange(min=0, min_open=True), default=4e-5, show_default=True, help="Critic lr.")
@click.option("--glr", type=click.FloatRange(min=0, min_open=True), default=1e-4, show_default=True, help="Student lr.")
@click.option("--g-beta1", type=click.FloatRange(min=0, max=1), default=0.0, show_default=True)
@click.option("--g-beta2", type=click.FloatRange(min=0, max=1), default=0.99, show_default=True)
@click.option("--weight-decay", type=float, default=0.0, show_default=True)
@click.option("--ema", type=click.FloatRange(min=0), default=0.5, show_default=True,
              help="EMA half-life in millions of images.")
@click.option("--ema-rampup", type=float, default=0.05, show_default=True,
              help="EMA half-life ramp-up ratio (half-life <= ratio x images seen); <= 0 disables it.")
@click.option("--grad-clip", type=float, default=1.0, show_default=True)
@click.option("--amp", type=click.Choice(["bf16", "fp16", "none"]), default="bf16", show_default=True)
@click.option("--grad-checkpointing", type=bool, default=True, show_default=True)
@click.option("--ema-on-cpu", type=bool, default=False, show_default=True)
# student
@click.option("--gen-timesteps", type=CommaSeparatedList(), default="1000,700", show_default=True,
              help="Few-step student timesteps (first must be 1000).")
@click.option("--lora-rank", type=click.IntRange(min=0), default=64, show_default=True, help="0 = full fine-tuning.")
@click.option("--lora-alpha", type=float, default=64.0, show_default=True)
@click.option("--lora-dropout", type=float, default=0.0, show_default=True)
@click.option("--lora-targets", type=str, default="to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2", show_default=True)
@click.option("--gen-cls-weight", type=click.FloatRange(min=0), default=1.0, show_default=True,
              help="Teacher CFG pull, relative to the adversarial gradient norm (0 = off).")
@click.option("--gen-cls-t-min", type=int, default=500, show_default=True)
@click.option("--gen-cls-t-max", type=int, default=980, show_default=True)
# critic
@click.option("--feature-layers", type=CommaSeparatedList(), default="10,12", show_default=True,
              help="1-based MMDiT joint blocks the critic reads.")
@click.option("--readout-dim", type=int, default=256, show_default=True)
@click.option("--final-dim", type=int, default=256, show_default=True)
@click.option("--critic-groups", type=int, default=32, show_default=True)
@click.option("--critic-scales", type=click.IntRange(min=1), default=4, show_default=True)
@click.option("--critic-stage-stride", type=int, default=2, show_default=True)
@click.option("--critic-final-agg", type=click.Choice(["concat", "pool"]), default="concat", show_default=True)
@click.option("--critic-band-pass", type=click.FloatRange(min=0, max=1), default=0.5, show_default=True)
@click.option("--critic-step-embed", type=bool, default=True, show_default=True)
@click.option("--critic-sigma-mode", type=click.Choice(["beta", "uniform", "logitnormal"]), default="beta",
              show_default=True)
@click.option("--critic-beta-alpha", type=float, default=1.0, show_default=True)
@click.option("--critic-beta-beta", type=float, default=3.0, show_default=True)
@click.option("--critic-logit-mean", type=float, default=0.0, show_default=True)
@click.option("--critic-logit-std", type=float, default=1.0, show_default=True)
@click.option("--critic-t-min", type=click.IntRange(min=0, max=999), default=10, show_default=True)
@click.option("--critic-t-max", type=click.IntRange(min=0, max=999), default=999, show_default=True)
@click.option("--critic-step-t-min", type=CommaSeparatedList(), default="700,10", show_default=True,
              help="Per generator step critic t_min ('none' = --critic-t-min for every step).")
@click.option("--critic-step-t-max", type=CommaSeparatedList(), default="999,999", show_default=True)
@click.option("--critic-loss-type", type=click.Choice(["hinge", "bce"]), default="hinge", show_default=True)
# logging
@click.option("--tick", type=click.IntRange(min=1), default=20, show_default=True, help="kimg per status line.")
@click.option("--snap", type=click.IntRange(min=1), default=2, show_default=True, help="Ticks per student snapshot.")
@click.option("--dump", type=click.IntRange(min=1), default=5, show_default=True, help="Ticks per training state.")
@click.option("--dump-early", type=int, default=2, show_default=True, help="Ticks per state until --dump-early-until.")
@click.option("--dump-early-until", type=int, default=10, show_default=True)
@click.option("--grid-samples", type=int, default=8, show_default=True)
def main(**kwargs):
    opts = utils.EasyDict(kwargs)
    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    utils.dist_init()
    device = torch.device("cuda", utils.get_local_rank())

    c = utils.EasyDict()
    c.cache_path = list(opts.cache_path)
    c.cache_weights = [float(x) for x in opts.cache_weights.split(",")] if opts.cache_weights else None
    if c.cache_weights is not None and len(c.cache_weights) != len(c.cache_path):
        raise click.ClickException(f"--cache-weights has {len(c.cache_weights)} entries for {len(c.cache_path)} caches.")
    c.model_path = opts.model
    c.device = device
    c.dataset_kwargs = utils.EasyDict(max_size=opts.max_size, resample_latents=opts.resample_latents,
                                      caption_dropout=opts.caption_dropout, xflip=opts.xflip)
    c.data_loader_kwargs = utils.EasyDict(pin_memory=True, num_workers=opts.workers,
                                          prefetch_factor=2 if opts.workers > 0 else None,
                                          persistent_workers=opts.workers > 0)
    c.batch_size = opts.batch
    c.batch_gpu = opts.batch_gpu
    c.total_kimg = max(int(opts.duration * 1000), 1)
    c.ema_halflife_kimg = max(opts.ema * 1000, 1e-3)
    c.ema_rampup_ratio = opts.ema_rampup if opts.ema_rampup > 0 else None
    c.critic_optimizer_kwargs = utils.EasyDict(name="Adam", lr=opts.lr, betas=[0.0, 0.99], eps=1e-8)
    c.g_optimizer_kwargs = utils.EasyDict(name="AdamW", lr=opts.glr, betas=[opts.g_beta1, opts.g_beta2],
                                          weight_decay=opts.weight_decay, eps=1e-8)
    c.feature_layers = tuple(int(x) for x in opts.feature_layers)
    c.readout_dim = opts.readout_dim
    c.final_dim = opts.final_dim
    c.critic_groups = opts.critic_groups
    c.critic_scales = opts.critic_scales
    c.critic_stage_stride = opts.critic_stage_stride
    c.critic_final_agg = opts.critic_final_agg
    c.critic_band_pass = opts.critic_band_pass
    c.critic_step_embed = opts.critic_step_embed
    c.critic_step_t_min = [int(t) for t in opts.critic_step_t_min] or None
    c.critic_step_t_max = [int(t) for t in opts.critic_step_t_max] or None
    c.gen_timesteps = [int(t) for t in opts.gen_timesteps]
    c.gen_cls_weight = opts.gen_cls_weight
    c.gen_cls_t_min = opts.gen_cls_t_min
    c.gen_cls_t_max = opts.gen_cls_t_max
    c.lora_rank = opts.lora_rank
    c.lora_alpha = opts.lora_alpha
    c.lora_dropout = opts.lora_dropout
    c.lora_targets = opts.lora_targets
    c.loss_kwargs = utils.EasyDict(critic_sigma_mode=opts.critic_sigma_mode, critic_beta_alpha=opts.critic_beta_alpha,
                                   critic_beta_beta=opts.critic_beta_beta, critic_logit_mean=opts.critic_logit_mean,
                                   critic_logit_std=opts.critic_logit_std, critic_t_min=opts.critic_t_min,
                                   critic_t_max=opts.critic_t_max, critic_loss_type=opts.critic_loss_type)
    c.grad_clip = opts.grad_clip
    c.amp_dtype = opts.amp if opts.amp != "none" else "fp32"
    c.grad_checkpointing = opts.grad_checkpointing
    c.ema_on_cpu = opts.ema_on_cpu
    c.num_grid_samples = opts.grid_samples
    c.kimg_per_tick = opts.tick
    c.snapshot_ticks = opts.snap
    c.state_dump_ticks = opts.dump
    c.dump_early = opts.dump_early
    c.dump_early_until = opts.dump_early_until

    if opts.seed is not None:
        c.seed = opts.seed
    else:
        seed = torch.randint(1 << 31, size=[], device=device)
        if utils.get_world_size() > 1:
            torch.distributed.broadcast(seed, src=0)
        c.seed = int(seed)
    c.run_dir = opts.outdir

    resume = find_latest_checkpoint(opts.resume)
    if opts.resume is not None and resume is None:
        raise click.ClickException(f"No training-state-*.pt found under {opts.resume}.")
    if resume is not None:
        c.resume_training = resume
        m = re.fullmatch(r"training-state-(\d+).pt", os.path.basename(resume))
        if m:
            c.resume_kimg = int(m.group(1))

    printable = {k: (str(v) if k == "device" else v) for k, v in c.items()}
    utils.print0()
    utils.print0("Training options:")
    utils.print0(json.dumps(printable, indent=2))
    utils.print0()
    utils.print0(f"Output directory:   {c.run_dir}")
    utils.print0(f"Number of GPUs:     {utils.get_world_size()}")
    utils.print0(f"Global batch size:  {c.batch_size}")
    utils.print0()
    if opts.dry_run:
        utils.print0("Dry run; exiting.")
        return

    if utils.get_rank() == 0:
        os.makedirs(c.run_dir, exist_ok=True)
        with open(os.path.join(c.run_dir, "training_options.json"), "wt", encoding="utf-8") as f:
            json.dump(printable, f, indent=2)
        utils.Logger(file_name=os.path.join(c.run_dir, "log.txt"), file_mode="a", should_flush=True)
    if utils.get_world_size() > 1:
        torch.distributed.barrier()
    training_loop(**c)


if __name__ == "__main__":
    main()
