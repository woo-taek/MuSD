# Copyright (c) 2024, Mingyuan Zhou. All rights reserved.
# Modifications copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""MuSD training loop: adversarial distribution matching of a few-step SD3.5 student.

Per iteration (global batch ``batch_size``, split into ``batch_gpu`` rounds per GPU):

1. Critic step. For each round draw a generator step ``k ~ U{1..K}``, sample the first ``k`` student
   steps without gradients, and train the MRD heads to tell real latents from those fakes at noise
   levels ``t`` in that step's range (hinge loss).
2. Generator step. For each round draw ``k`` (shared by all ranks), run the first ``k - 1`` steps
   without gradients and the ``k``-th with gradients, and descend ``-D`` of the frozen critic. With
   ``gen_cls_weight > 0`` a gradient hook adds the teacher's CFG direction with a norm of
   ``gen_cls_weight`` times the adversarial gradient (per sample).
3. EMA of the student.

Every ``kimg_per_tick`` kimg: print a status line, append ``stats.jsonl``; every ``snapshot_ticks``
ticks save a merged bf16 EMA student (``student-ema-<kimg>``); every ``state_dump_ticks`` ticks save a
resumable ``training-state-<kimg>.pt`` (LoRA tensors only when LoRA is on).
"""

from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import PIL.Image
import psutil
import torch

from . import utils
from .critic import CriticCall, MRDCritic
from .dataset import InfiniteSampler, build_dataset, load_null_embeddings
from .loss import MuSDLoss, make_branch_weights, make_cfg_hook
from .networks import (FlowMatchSchedule, SD3Denoiser, SD3FewStepGenerator, decode_sd3_latents,
                       load_sd3_transformer, load_sd3_vae, sd3_num_layers, truncate_sd3_transformer)
from .sampling import few_step_sample, next_input


def save_image_grid(img, fname, drange, grid_size):
    lo, hi = drange
    img = np.asarray(img, dtype=np.float32)
    img = np.rint((img - lo) * (255 / (hi - lo))).clip(0, 255).astype(np.uint8)
    gw, gh = grid_size
    _n, c, h, w = img.shape
    img = img[: gw * gh].reshape(gh, gw, c, h, w).transpose(0, 3, 1, 4, 2).reshape(gh * h, gw * w, c)
    PIL.Image.fromarray(img[:, :, 0] if c == 1 else img).save(fname)


def _ema_update(ema_model, model, beta):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p.detach().to(device=p_ema.device, dtype=p_ema.dtype), 1 - beta)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


@torch.no_grad()
def _decode_chunked(vae, lat, per_512=16):
    """VAE decode in chunks (one-shot decoding of a 1024 px grid costs tens of GB)."""

    n = max(1, per_512 * 64 * 64 // (lat.shape[-2] * lat.shape[-1]))
    return torch.cat([decode_sd3_latents(vae, lat[i:i + n]) for i in range(0, lat.shape[0], n)])


def training_loop(
    run_dir=".",
    cache_path=None,                 # one or more cache directories (prepare_cache.py)
    cache_weights=None,              # per-cache sampling weights; None = proportional to size
    model_path="stabilityai/stable-diffusion-3.5-medium",
    dataset_kwargs={},
    data_loader_kwargs={},
    batch_size=256,
    batch_gpu=None,
    total_kimg=500,
    ema_halflife_kimg=500,
    ema_rampup_ratio=0.05,           # EMA half-life = min(ema_halflife_kimg, ramp-up ratio x images seen)
    critic_optimizer_kwargs={},
    g_optimizer_kwargs={},
    seed=0,
    cudnn_benchmark=True,
    kimg_per_tick=20,
    snapshot_ticks=2,
    state_dump_ticks=5,
    dump_early=None,                 # denser state dumps until tick dump_early_until
    dump_early_until=10,
    resume_training=None,
    resume_kimg=0,
    # critic
    feature_layers=(10, 12),
    readout_dim=256,
    final_dim=256,
    critic_groups=32,
    critic_final_agg="concat",
    critic_scales=4,
    critic_stage_stride=2,
    critic_band_pass=0.5,
    critic_step_embed=True,
    critic_step_t_min=None,          # per generator step critic t range, e.g. [700, 10] / [999, 999]
    critic_step_t_max=None,
    # generator
    gen_timesteps=(1000, 700),
    gen_cls_weight=1.0,              # teacher CFG pull, relative to the adversarial gradient norm
    gen_cls_t_min=500,
    gen_cls_t_max=980,
    lora_rank=64,
    lora_alpha=64.0,
    lora_dropout=0.0,
    lora_targets="to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2",
    init_sigma=1.0,
    shift=3.0,
    lambda_gan=1.0,
    loss_kwargs={},
    grad_clip=1.0,
    amp_dtype="bf16",
    grad_checkpointing=True,
    ema_on_cpu=False,
    truncate_teacher=None,
    num_grid_samples=8,
    device=torch.device("cuda"),
):
    start_time = time.time()
    rank, world_size = utils.get_rank(), utils.get_world_size()
    print0 = utils.print0

    np.random.seed((seed * world_size + rank) % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32 = True

    batch_gpu_total = batch_size // world_size
    if batch_gpu is None or batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * world_size

    cur_nimg = resume_kimg * 1000
    amp_enabled = amp_dtype in ("bf16", "fp16")
    amp_torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    # ---------------------------------------------------------------- data
    print0(f"Loading cached dataset from {cache_path}...")
    dataset_obj = build_dataset(cache_path, weights=cache_weights, **dataset_kwargs)
    print0(f"  {len(dataset_obj)} draws/epoch | latents {dataset_obj.latent_shape} | "
           f"prompt_embeds [{dataset_obj.embed_seq_len}, {dataset_obj.embed_dim}]")
    for src in dataset_obj.meta.get("sources", []):
        print0(f"    source {os.path.basename(os.path.normpath(src['path'])):32s} "
               f"{src['num_samples']:7d} pairs   weight {src['weight']:.3f}")
    dataset_sampler = InfiniteSampler(dataset=dataset_obj, rank=rank, num_replicas=world_size, seed=seed,
                                      start_idx=cur_nimg)
    dataset_iterator = iter(torch.utils.data.DataLoader(dataset=dataset_obj, sampler=dataset_sampler,
                                                        batch_size=batch_gpu, **data_loader_kwargs))
    first_cache = cache_path[0] if isinstance(cache_path, (list, tuple)) else cache_path
    null_prompt_embeds, null_pooled = load_null_embeddings(first_cache, device=device)

    # ---------------------------------------------------------------- models
    schedule = FlowMatchSchedule(shift=shift)
    print0(f"Loading SD3 teacher from {model_path}...")
    teacher = load_sd3_transformer(model_path, dtype=torch.bfloat16, device=device)
    teacher.eval().requires_grad_(False)
    num_layers = sd3_num_layers(teacher)
    print0(f"  MMDiT blocks: {num_layers} | feature layers (1-based): {tuple(feature_layers)}")
    if max(feature_layers) > num_layers:
        raise ValueError(f"feature_layers {tuple(feature_layers)} exceed the {num_layers} available blocks.")

    use_cls = float(gen_cls_weight) > 0
    if truncate_teacher is None:
        truncate_teacher = not use_cls
    if truncate_teacher and use_cls:
        raise ValueError("truncate_teacher=True is incompatible with gen_cls_weight > 0 (needs the full teacher).")
    if truncate_teacher:
        truncate_sd3_transformer(teacher, max(feature_layers))
        print0(f"  teacher truncated to the first {max(feature_layers)} blocks (critic-only mode)")

    print0("Building the few-step student (initialised from the teacher)...")
    student_transformer = load_sd3_transformer(model_path, subfolder="transformer", dtype=torch.float32,
                                               device=device)
    if lora_rank:
        from peft import LoraConfig, get_peft_model  # pylint: disable=import-outside-toplevel

        targets = [t.strip() for t in lora_targets.split(",") if t.strip()]
        student_transformer = get_peft_model(student_transformer, LoraConfig(
            r=int(lora_rank), lora_alpha=float(lora_alpha), lora_dropout=float(lora_dropout),
            target_modules=targets, init_lora_weights="gaussian"))
        n_tr = sum(p.numel() for p in student_transformer.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in student_transformer.parameters())
        print0(f"  LoRA r={lora_rank} alpha={lora_alpha} on {targets}")
        print0(f"  trainable {n_tr / 1e6:.1f}M / {n_all / 1e9:.2f}B ({n_tr / n_all * 100:.2f}%)")

    G = SD3FewStepGenerator(student_transformer, init_sigma=init_sigma, schedule=schedule).train().to(device)
    if not lora_rank:
        G.requires_grad_(True)
    # Toggle exactly the parameters that were trainable at construction (not the frozen LoRA base).
    g_trainable = [p for p in G.parameters() if p.requires_grad]
    if grad_checkpointing:
        G.enable_gradient_checkpointing()

    def set_g_trainable(flag: bool):
        for p in g_trainable:
            p.requires_grad_(flag)

    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    if ema_on_cpu:
        G_ema = G_ema.to("cpu")

    num_gen_steps = len(gen_timesteps)
    if use_cls:
        if null_prompt_embeds is None:
            raise ValueError("gen_cls_weight > 0 needs null_embeds.pt in the cache.")
        if lambda_gan <= 0:
            raise ValueError("gen_cls_weight is relative to the adversarial gradient; it needs lambda_gan > 0.")
        if not 0 <= int(gen_cls_t_min) <= int(gen_cls_t_max) <= 999:
            raise ValueError(f"bad gen_cls t range [{gen_cls_t_min}, {gen_cls_t_max}].")
        print0(f"  teacher CFG pull: |pull| = {gen_cls_weight} x |GAN gradient| per sample, "
               f"teacher t in [{gen_cls_t_min}, {gen_cls_t_max}]")
    critic = MRDCritic(
        teacher, feature_layers=feature_layers, readout_dim=readout_dim, final_dim=final_dim, schedule=schedule,
        gradient_checkpointing=grad_checkpointing, groups=critic_groups, latent_size=dataset_obj.latent_size,
        final_agg=critic_final_agg, scales=critic_scales, stage_stride=critic_stage_stride,
        band_pass=critic_band_pass, num_steps=num_gen_steps if critic_step_embed else 0,
    ).to(device)
    critic.Dh.to(torch.float32).train().requires_grad_(True)
    print0(f"  readout heads: {sum(p.numel() for p in critic.Dh.parameters()) / 1e6:.2f}M trainable parameters")
    cls_teacher = SD3Denoiser(teacher, schedule=schedule).eval().requires_grad_(False) if use_cls else None

    gen_sigmas = [float(t) / 1000.0 for t in gen_timesteps]
    if abs(gen_sigmas[0] - 1.0) > 1e-6:
        raise ValueError(f"gen_timesteps[0] must be 1000 (pure noise), got {gen_timesteps[0]}.")
    if any(b >= a for a, b in zip(gen_sigmas, gen_sigmas[1:])):
        raise ValueError(f"gen_timesteps must be strictly decreasing, got {gen_timesteps}.")
    print0(f"Few-step student: sigmas {gen_sigmas}, k ~ U{{1..{num_gen_steps}}}")

    def draw_step():
        return int(torch.randint(1, num_gen_steps + 1, (1,), device=device).item())

    loss_fn = MuSDLoss(shift=shift, **loss_kwargs)
    branch_weights = make_branch_weights(feature_layers, scales=critic_scales)
    if set(branch_weights) != set(critic.Dh.branch_keys()):
        raise RuntimeError(f"branch weights {sorted(branch_weights)} != critic outputs {sorted(critic.Dh.branch_keys())}")

    # Per-step critic timestep range: step k's output is scored at t in [t_min[k-1], t_max[k-1]].
    step_t_range = None
    if critic_step_t_min is not None or critic_step_t_max is not None:
        tmins = list(critic_step_t_min) if critic_step_t_min is not None else [loss_fn.critic_t_min] * num_gen_steps
        tmaxs = list(critic_step_t_max) if critic_step_t_max is not None else [loss_fn.critic_t_max] * num_gen_steps
        if len(tmins) != num_gen_steps or len(tmaxs) != num_gen_steps:
            raise ValueError(f"critic_step_t_min/max need {num_gen_steps} entries, got {tmins} / {tmaxs}.")
        step_t_range = {}
        for k, (a, b) in enumerate(zip(tmins, tmaxs), start=1):
            if not 0 <= int(a) <= int(b) <= 999:
                raise ValueError(f"step {k}: bad critic t range [{a}, {b}].")
            step_t_range[k] = (int(a), int(b))
            print0(f"  step {k}/{num_gen_steps}: critic t in [{a}, {b}]")

    # ---------------------------------------------------------------- DDP, optimisers
    if world_size > 1:
        Dh_ddp = torch.nn.parallel.DistributedDataParallel(critic.Dh, device_ids=[device], broadcast_buffers=False)
        G_ddp = torch.nn.parallel.DistributedDataParallel(G, device_ids=[device], broadcast_buffers=False,
                                                          find_unused_parameters=False)
    else:
        Dh_ddp, G_ddp = critic.Dh, G
    critic_train = CriticCall(critic, Dh_ddp)
    critic_frozen = CriticCall(critic, critic.Dh)

    def build_optimizer(params, kwargs):
        kwargs = dict(kwargs)
        cls = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[kwargs.pop("name")]
        return cls(params, **kwargs)

    critic_optimizer = build_optimizer(critic.Dh.parameters(), critic_optimizer_kwargs)
    g_optimizer = build_optimizer(g_trainable, g_optimizer_kwargs)

    def g_state(module):
        """The LoRA tensors only when LoRA is on (the full student is 2.5B parameters)."""
        sd = module.state_dict()
        return {k: v for k, v in sd.items() if "lora_" in k} if lora_rank else sd

    if resume_training is not None:
        print0(f"Resuming training state from {resume_training}")
        checkpoint = torch.load(resume_training, map_location="cpu", weights_only=False)
        critic.Dh.load_state_dict(checkpoint["Dh_state"])
        G.load_state_dict(checkpoint["G_state"], strict=not lora_rank)
        G_ema.load_state_dict(checkpoint["G_ema_state"], strict=not lora_rank)
        critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state"])
        g_optimizer.load_state_dict(checkpoint["g_optimizer_state"])
        # The configured generator learning rate and betas win over the checkpoint's (Adam moments are kept).
        for pg in g_optimizer.param_groups:
            pg["lr"] = float(g_optimizer_kwargs["lr"])
            pg["betas"] = tuple(float(b) for b in g_optimizer_kwargs["betas"])
        del checkpoint

    # ---------------------------------------------------------------- fixed grid (rank 0)
    grid_size = grid_prompt = grid_pooled = grid_noise = vae = None
    if rank == 0:
        gw = int(np.floor(np.sqrt(num_grid_samples)))
        gh = num_grid_samples // gw
        grid_size = (gw, gh)
        _latents, grid_prompt, grid_pooled = dataset_obj.get_batch(list(range(gw * gh)))
        grid_prompt, grid_pooled = grid_prompt.to(device), grid_pooled.to(device)
        grid_noise = torch.randn(gw * gh, *dataset_obj.latent_shape,
                                 generator=torch.Generator(device="cpu").manual_seed(1234)).to(device)
        vae = load_sd3_vae(model_path, dtype=torch.float32, device=device)
        with torch.no_grad():
            reals = _decode_chunked(vae, _latents.to(device)).cpu().numpy()
        save_image_grid(reals, os.path.join(run_dir, "reals_vae.png"), drange=[-1, 1], grid_size=grid_size)

    # Every rank must report the same statistic names; these depend on the per-rank draw of k.
    for k in range(1, num_gen_steps + 1):
        utils.report(f"D_step/k{k}/margin", [])
        utils.report(f"G_step/k{k}/loss_gan", [])
        if use_cls:
            for name in ("score", "cos"):
                utils.report(f"G_step/k{k}/cls_{name}", [])

    # ---------------------------------------------------------------- train
    print0(f"Training for {total_kimg} kimg ({total_kimg * 1000 // batch_size} steps at batch {batch_size})...")
    cur_tick = 0
    tick_start_nimg = cur_nimg
    tick_start_time = time.time()

    def next_batch():
        latents, prompt_embeds, pooled = next(dataset_iterator)
        return (latents.to(device, non_blocking=True).to(torch.float32),
                prompt_embeds.to(device, non_blocking=True).to(torch.float32),
                pooled.to(device, non_blocking=True).to(torch.float32))

    while True:
        lossD_accum = lossG_accum = 0.0
        d_real_mean_print = d_fake_mean_print = 0.0
        batches = [next_batch() for _ in range(num_accumulation_rounds)]

        # ---------------------------------------------------------- critic step
        critic.Dh.train().requires_grad_(True)
        set_g_trainable(False)
        critic_optimizer.zero_grad(set_to_none=True)
        for round_idx in range(num_accumulation_rounds):
            real_latents, prompt_embeds, pooled = batches[round_idx]
            with torch.no_grad():
                z = torch.randn_like(real_latents)
                k = draw_step()
                fake_latents = few_step_sample(G, z, prompt_embeds, pooled, gen_sigmas, k, amp_torch_dtype,
                                               amp_enabled).detach().float()
            d_loss, branch_stats = loss_fn.critic_loss(
                critic_train, real_latents, fake_latents, prompt_embeds, pooled, branch_weights,
                step_index=k if critic_step_embed else None,
                critic_t_range=step_t_range[k] if step_t_range else None)
            utils.report(f"D_step/k{k}/margin", torch.stack([st["margin"] for st in branch_stats.values()]).mean())
            loss = d_loss / num_accumulation_rounds
            if world_size > 1 and round_idx < num_accumulation_rounds - 1:
                with Dh_ddp.no_sync():
                    loss.backward()
            else:
                loss.backward()
            lossD_accum += d_loss.item() / num_accumulation_rounds
            if round_idx == num_accumulation_rounds - 1:
                d_real_mean_print = float(np.mean([s["D_real_mean"].item() for s in branch_stats.values()]))
                d_fake_mean_print = float(np.mean([s["D_fake_mean"].item() for s in branch_stats.values()]))
                for key, st in branch_stats.items():
                    utils.report(f"D_branch/{key}/margin", st["margin"])
                    for c in ("calib_real", "calib_fake"):
                        if c in st:
                            utils.report(f"D_branch/{key}/{c}", st[c])
        torch.nn.utils.clip_grad_norm_(critic.Dh.parameters(), grad_clip)
        critic_optimizer.step()
        critic_optimizer.zero_grad(set_to_none=True)

        # ------------------------------------------------------- generator step
        critic.Dh.eval().requires_grad_(False)
        G.train()
        set_g_trainable(True)
        g_optimizer.zero_grad(set_to_none=True)
        G_call = G_ddp if world_size > 1 else G
        for round_idx in range(num_accumulation_rounds):
            real_latents, prompt_embeds, pooled = batches[round_idx]
            z = torch.randn_like(real_latents)
            k = draw_step()
            if world_size > 1:
                # DDP needs the same graph on every rank, so all ranks train the same step.
                k_dist = torch.tensor([k], device=device)
                torch.distributed.broadcast(k_dist, src=0)
                k = int(k_dist.item())
            s = gen_sigmas[k - 1]
            inp = z
            if k > 1:
                # The first k-1 steps go through the bare module: DDP allows one graph-building forward per backward.
                x = few_step_sample(G, z, prompt_embeds, pooled, gen_sigmas, k - 1, amp_torch_dtype, amp_enabled)
                inp = next_input(x, s)
            with torch.autocast(device_type=device.type, dtype=amp_torch_dtype, enabled=amp_enabled):
                fake_latents = G_call(inp, prompt_embeds, pooled, sigma=s)
            fake_latents = fake_latents.float()

            loss_gan = loss_fn.generator_loss(
                critic_frozen, fake_latents, prompt_embeds, pooled, branch_weights,
                step_index=k if critic_step_embed else None,
                critic_t_range=step_t_range[k] if step_t_range else None)
            utils.report(f"G_step/k{k}/loss_gan", loss_gan.detach())
            cls_stats = {}
            if use_cls:
                d_cls, cls_score = loss_fn.teacher_cfg_direction(
                    cls_teacher, fake_latents, prompt_embeds, pooled, null_prompt_embeds, null_pooled,
                    t_range=(gen_cls_t_min, gen_cls_t_max))
                cls_stats["score"] = cls_score.mean()
                fake_latents.register_hook(make_cfg_hook(d_cls, gen_cls_weight, cls_stats))
            loss = lambda_gan * loss_gan / num_accumulation_rounds
            if world_size > 1 and round_idx < num_accumulation_rounds - 1:
                with G_ddp.no_sync():
                    loss.backward()
            else:
                loss.backward()
            for name, val in cls_stats.items():          # "cos" is filled in by the hook during backward
                utils.report(f"G_cls/{name}", val)
                utils.report(f"G_step/k{k}/cls_{name}", val)
            lossG_accum += float(loss_gan.item()) / num_accumulation_rounds

        for param in G.parameters():
            if param.grad is not None:
                torch.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
        torch.nn.utils.clip_grad_norm_(G.parameters(), grad_clip)
        g_optimizer.step()
        g_optimizer.zero_grad(set_to_none=True)
        set_g_trainable(False)
        batches = None

        # ------------------------------------------------------------------ EMA
        ema_halflife_nimg = ema_halflife_kimg * 1000
        if ema_rampup_ratio is not None:
            ema_halflife_nimg = min(ema_halflife_nimg, cur_nimg * ema_rampup_ratio)
        _ema_update(G_ema, G, 0.5 ** (batch_size / max(ema_halflife_nimg, 1e-8)))

        cur_nimg += batch_size
        done = cur_nimg >= total_kimg * 1000
        if (not done) and (cur_tick != 0) and (cur_nimg < tick_start_nimg + kimg_per_tick * 1000):
            continue

        # ------------------------------------------------------------- logging
        tick_end_time = time.time()
        utils.report("D_Loss/loss", lossD_accum)
        utils.report("G_Loss/gan", lossG_accum)
        fields = [
            f"tick {utils.report0('Progress/tick', cur_tick):<5d}",
            f"kimg {utils.report0('Progress/kimg', cur_nimg / 1e3):<9.1f}",
            f"time {utils.format_time(utils.report0('Timing/total_sec', tick_end_time - start_time)):<12s}",
            f"sec/tick {utils.report0('Timing/sec_per_tick', tick_end_time - tick_start_time):<7.1f}",
            f"sec/kimg {utils.report0('Timing/sec_per_kimg', (tick_end_time - tick_start_time) / max(cur_nimg - tick_start_nimg, 1) * 1e3):<7.2f}",
            f"cpumem {utils.report0('Resources/cpu_mem_gb', psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}",
            f"gpumem {utils.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(device) / 2**30):<6.2f}",
            f"loss_D {lossD_accum:<8.4f}",
            f"loss_G {lossG_accum:<8.4f}",
            f"D_real {d_real_mean_print:<8.4f}",
            f"D_fake {d_fake_mean_print:<8.4f}",
        ]
        print0(" ".join(fields))
        torch.cuda.reset_peak_memory_stats(device)

        # ----------------------------------------------------------- snapshots
        if snapshot_ticks is not None and (done or (cur_tick > 0 and cur_tick % snapshot_ticks == 0)):
            if rank == 0:
                ema_device = next(G_ema.parameters()).device
                with torch.no_grad():
                    G_eval = G_ema.to(device) if ema_on_cpu else G_ema
                    with torch.autocast(device_type=device.type, dtype=amp_torch_dtype, enabled=amp_enabled):
                        fake = None
                        for j, s in enumerate(gen_sigmas):
                            inp = grid_noise if j == 0 else next_input(fake, s)
                            fake = G_eval(inp, grid_prompt, grid_pooled,
                                          sigma=torch.full((grid_noise.shape[0],), s, device=device)).float()
                    images = _decode_chunked(vae, fake.float()).cpu().numpy()
                    if ema_on_cpu:
                        G_ema.to(ema_device)
                save_image_grid(images, os.path.join(run_dir, f"fakes_{cur_nimg // 1000:06d}.png"),
                                drange=[-1, 1], grid_size=grid_size)
                snap_dir = os.path.join(run_dir, f"student-ema-{cur_nimg // 1000:06d}")
                # Save a merged bf16 copy; the fp32 EMA keeps accumulating.
                snap_model = copy.deepcopy(G_ema.transformer).to(device="cpu", dtype=torch.float32)
                if lora_rank:
                    snap_model = snap_model.merge_and_unload()
                snap_model.to(torch.bfloat16).save_pretrained(snap_dir, safe_serialization=True)
                del snap_model
                with open(os.path.join(snap_dir, "musd_config.json"), "wt", encoding="utf-8") as f:
                    json.dump(dict(gen_timesteps=list(gen_timesteps), init_sigma=init_sigma,
                                   kimg=cur_nimg // 1000, resolution=dataset_obj.resolution,
                                   t5_seq_len=dataset_obj.meta.get("t5_seq_len"),
                                   embed_seq_len=dataset_obj.embed_seq_len), f, indent=2)
            if world_size > 1:
                torch.distributed.barrier()

        dump_every = dump_early if (dump_early and cur_tick <= dump_early_until) else state_dump_ticks
        if dump_every is not None and (done or (cur_tick > 0 and cur_tick % dump_every == 0)):
            if rank == 0:
                torch.save(dict(Dh_state=critic.Dh.state_dict(), G_state=g_state(G), G_ema_state=g_state(G_ema),
                                critic_optimizer_state=critic_optimizer.state_dict(),
                                g_optimizer_state=g_optimizer.state_dict()),
                           os.path.join(run_dir, f"training-state-{cur_nimg // 1000:06d}.pt"))
            if world_size > 1:
                torch.distributed.barrier()

        stats = utils.collect(device)
        if rank == 0:
            with open(os.path.join(run_dir, "stats.jsonl"), "at", encoding="utf-8") as f:
                f.write(json.dumps(dict(stats, timestamp=time.time())) + "\n")

        cur_tick += 1
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        if done:
            break

    print0("Exiting...")
