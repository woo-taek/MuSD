# Copyright (c) 2024, Mingyuan Zhou. All rights reserved.
# Modifications copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Build a tiny stand-in SD3 repo and latent/text cache for testing the training loop.

The stand-in has the same module names and tensor contracts as SD3.5 Medium, so the whole
training path (data loading, critic and student steps, EMA, snapshots, resume, DDP) runs in
seconds on any GPU::

    python tests/make_tiny_assets.py --outdir /tmp/musd-tiny
    torchrun --standalone --nproc_per_node 1 train.py --outdir /tmp/musd-tiny/run \
        --cache /tmp/musd-tiny/cache --model /tmp/musd-tiny/model --feature-layers 2,4 \
        --batch 8 --batch-gpu 4 --duration 0.001 --tick 1 --snap 1 --dump 1 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from diffusers import AutoencoderKL, SD3Transformer2DModel


TINY_TRANSFORMER = dict(
    sample_size=16,
    patch_size=2,
    in_channels=4,
    num_layers=6,
    attention_head_dim=16,
    num_attention_heads=4,
    joint_attention_dim=64,
    caption_projection_dim=64,
    pooled_projection_dim=32,
    out_channels=4,
    pos_embed_max_size=32,
)

TINY_VAE = dict(
    in_channels=3,
    out_channels=3,
    down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"),
    up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"),
    block_out_channels=(8, 8, 8),
    layers_per_block=1,
    latent_channels=4,
    norm_num_groups=8,
    sample_size=32,
    scaling_factor=1.5305,
    shift_factor=0.0609,
)


def build_model(outdir: str):
    model_dir = os.path.join(outdir, "model")
    SD3Transformer2DModel(**TINY_TRANSFORMER).save_pretrained(os.path.join(model_dir, "transformer"))
    AutoencoderKL(**TINY_VAE).save_pretrained(os.path.join(model_dir, "vae"))
    print(f"[tiny] wrote tiny SD3 stand-in to {model_dir}")
    return model_dir


def build_cache(outdir: str, num_samples: int, resolution: int, seq_len: int):
    cache_dir = os.path.join(outdir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    latent_channels = TINY_VAE["latent_channels"]
    latent_size = resolution // 2 ** (len(TINY_VAE["block_out_channels"]) - 1)
    embed_dim = TINY_TRANSFORMER["joint_attention_dim"]
    pooled_dim = TINY_TRANSFORMER["pooled_projection_dim"]

    rng = np.random.RandomState(0)

    def write(name, shape):
        arr = np.lib.format.open_memmap(
            os.path.join(cache_dir, name), mode="w+", dtype=np.float16, shape=shape)
        arr[:] = rng.randn(*shape).astype(np.float16)
        arr.flush()
        return arr

    write("latent_mean.npy", (num_samples, latent_channels, latent_size, latent_size))
    std = np.lib.format.open_memmap(
        os.path.join(cache_dir, "latent_std.npy"), mode="w+", dtype=np.float16,
        shape=(num_samples, latent_channels, latent_size, latent_size))
    std[:] = 0.1
    std.flush()
    write("prompt_embeds.npy", (num_samples, seq_len, embed_dim))
    write("pooled_embeds.npy", (num_samples, pooled_dim))

    torch.save(
        dict(prompt_embeds=torch.zeros(1, seq_len, embed_dim, dtype=torch.float16),
             pooled_prompt_embeds=torch.zeros(1, pooled_dim, dtype=torch.float16)),
        os.path.join(cache_dir, "null_embeds.pt"),
    )

    meta = dict(
        num_samples=num_samples,
        resolution=resolution,
        crop="center",
        latent_channels=latent_channels,
        latent_size=latent_size,
        embed_seq_len=seq_len,
        embed_dim=embed_dim,
        pooled_dim=pooled_dim,
        t5_seq_len=max(seq_len - 77, 0),  # the stand-in uses an unrealistically short sequence
        store_latent_std=True,
        dtype="float16",
        model="tiny",
        vae_shift_factor=TINY_VAE["shift_factor"],
        vae_scaling_factor=TINY_VAE["scaling_factor"],
        num_failed_images=0,
        data_root="tiny",
    )
    with open(os.path.join(cache_dir, "meta.json"), "wt") as f:
        json.dump(meta, f, indent=2)
    print(f"[tiny] wrote fake cache ({num_samples} samples) to {cache_dir}")
    return cache_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=12)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    build_model(args.outdir)
    build_cache(args.outdir, args.num_samples, args.resolution, args.seq_len)


if __name__ == "__main__":
    main()
