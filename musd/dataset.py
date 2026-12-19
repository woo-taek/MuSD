# Copyright (c) 2024, Mingyuan Zhou. All rights reserved.
# Modifications copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Memory-mapped cache of SD3 VAE latents and frozen text-encoder embeddings.

Written by ``prepare_cache.py``; training reads only the cache, so the three text encoders and the
VAE never sit on the training GPUs. A cache directory holds::

    meta.json              shapes, dtypes, provenance
    latent_mean.npy        [N, 16, H/8, W/8] fp16, already shift/scale-corrected
    latent_std.npy         [N, 16, H/8, W/8] fp16 (optional; a fresh latent sample per draw)
    prompt_embeds.npy      [N, 77 + t5_seq_len, 4096] fp16
    pooled_embeds.npy      [N, 2048] fp16
    null_embeds.pt         empty-prompt embeddings (caption dropout, teacher CFG direction)
    captions.jsonl         provenance only; not read during training
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import torch


def read_meta(cache_dir: str) -> dict:
    with open(os.path.join(cache_dir, "meta.json"), "rt", encoding="utf-8") as f:
        return json.load(f)


def load_null_embeddings(cache_dir: str, device=None):
    """``(prompt_embeds [1, S, 4096], pooled [1, 2048])`` of the empty prompt, or ``(None, None)``."""

    path = os.path.join(cache_dir, "null_embeds.pt")
    if not os.path.isfile(path):
        return None, None
    payload = torch.load(path, map_location="cpu")
    prompt_embeds = payload["prompt_embeds"].float()
    pooled = payload["pooled_prompt_embeds"].float()
    if device is not None:
        prompt_embeds, pooled = prompt_embeds.to(device), pooled.to(device)
    return prompt_embeds, pooled


class CachedLatentDataset(torch.utils.data.Dataset):
    """``(latent, prompt_embeds, pooled)`` triples from one cache directory."""

    def __init__(self, path: str, max_size: Optional[int] = None, resample_latents: bool = True,
                 caption_dropout: float = 0.0, xflip: bool = False):
        super().__init__()
        self.path = str(path)
        self.meta = read_meta(self.path)
        self.num_samples = int(self.meta["num_samples"])
        if max_size is not None:
            self.num_samples = min(self.num_samples, int(max_size))
        self.resolution = int(self.meta["resolution"])
        self.latent_channels = int(self.meta["latent_channels"])
        self.latent_size = int(self.meta["latent_size"])
        self.embed_seq_len = int(self.meta["embed_seq_len"])
        self.embed_dim = int(self.meta["embed_dim"])
        self.pooled_dim = int(self.meta["pooled_dim"])
        self.has_latent_std = bool(self.meta.get("store_latent_std", False))
        self.resample_latents = bool(resample_latents) and self.has_latent_std
        self.caption_dropout = float(caption_dropout)
        self.xflip = bool(xflip)
        self._latent_mean = self._latent_std = self._prompt_embeds = self._pooled_embeds = None
        self._null_prompt = self._null_pooled = None
        if self.caption_dropout > 0 and load_null_embeddings(self.path)[0] is None:
            raise FileNotFoundError(f"caption_dropout > 0 needs null_embeds.pt in {self.path}.")

    def _ensure_open(self):
        # Opened lazily so that every DataLoader worker gets its own handles.
        if self._latent_mean is not None:
            return
        self._latent_mean = np.load(os.path.join(self.path, "latent_mean.npy"), mmap_mode="r")
        if self.has_latent_std:
            self._latent_std = np.load(os.path.join(self.path, "latent_std.npy"), mmap_mode="r")
        self._prompt_embeds = np.load(os.path.join(self.path, "prompt_embeds.npy"), mmap_mode="r")
        self._pooled_embeds = np.load(os.path.join(self.path, "pooled_embeds.npy"), mmap_mode="r")
        if self.caption_dropout > 0:
            null_prompt, null_pooled = load_null_embeddings(self.path)
            self._null_prompt, self._null_pooled = null_prompt[0], null_pooled[0]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        self._ensure_open()
        idx = int(idx) % self.num_samples
        latent = torch.from_numpy(np.array(self._latent_mean[idx], dtype=np.float32))
        if self.resample_latents:
            std = torch.from_numpy(np.array(self._latent_std[idx], dtype=np.float32))
            latent = latent + std * torch.randn_like(latent)
        if self.xflip and torch.rand(()) < 0.5:
            latent = torch.flip(latent, dims=[-1])
        if self.caption_dropout > 0 and torch.rand(()) < self.caption_dropout:
            prompt_embeds, pooled = self._null_prompt.clone(), self._null_pooled.clone()
        else:
            prompt_embeds = torch.from_numpy(np.array(self._prompt_embeds[idx], dtype=np.float32))
            pooled = torch.from_numpy(np.array(self._pooled_embeds[idx], dtype=np.float32))
        return latent, prompt_embeds, pooled

    def get_batch(self, indices):
        items = [self[i] for i in indices]
        return tuple(torch.stack(t) for t in zip(*items))

    @property
    def latent_shape(self):
        return (self.latent_channels, self.latent_size, self.latent_size)


class MultiSourceDataset(torch.utils.data.Dataset):
    """Several caches with per-source sampling weights (default: proportional to size).

    Virtual index ``i`` maps deterministically to ``(source, local index)`` with a RandomState seeded
    by ``i``, so DataLoader workers and ranks agree.
    """

    def __init__(self, paths, weights=None, **dataset_kwargs):
        super().__init__()
        self.paths = list(paths)
        self.datasets = [CachedLatentDataset(path=p, **dataset_kwargs) for p in self.paths]
        ref = self.datasets[0]
        for path, ds in zip(self.paths[1:], self.datasets[1:]):
            if ds.latent_shape != ref.latent_shape:
                raise ValueError(f"{path}: latent shape {ds.latent_shape} != {ref.latent_shape}")
            if (ds.embed_seq_len, ds.embed_dim, ds.pooled_dim) != (ref.embed_seq_len, ref.embed_dim, ref.pooled_dim):
                raise ValueError(f"{path}: text embeddings differ from {self.paths[0]}; re-cache with the same "
                                 "--t5-seq-len.")
        sizes = np.array([len(d) for d in self.datasets], dtype=np.float64)
        weights = sizes if weights is None else np.asarray(weights, dtype=np.float64)
        if len(weights) != len(self.datasets) or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(f"Invalid source weights {weights} for {len(self.datasets)} caches.")
        self.weights = weights / weights.sum()
        self.sizes = sizes.astype(np.int64)
        self.virtual_size = int(np.ceil((self.sizes / np.maximum(self.weights, 1e-12)).max()))
        self.resolution = ref.resolution
        self.latent_channels = ref.latent_channels
        self.latent_size = ref.latent_size
        self.embed_seq_len = ref.embed_seq_len
        self.embed_dim = ref.embed_dim
        self.pooled_dim = ref.pooled_dim
        self.meta = dict(ref.meta)
        self.meta["sources"] = [dict(path=p, num_samples=int(n), weight=float(w))
                                for p, n, w in zip(self.paths, self.sizes, self.weights)]

    def __len__(self) -> int:
        return self.virtual_size

    def locate(self, idx: int):
        rng = np.random.RandomState(int(idx) % (1 << 31))
        src = int(rng.choice(len(self.datasets), p=self.weights))
        return src, int(rng.randint(self.sizes[src]))

    def __getitem__(self, idx: int):
        src, i = self.locate(idx)
        return self.datasets[src][i]

    def get_batch(self, indices):
        items = [self[i] for i in indices]
        return tuple(torch.stack(t) for t in zip(*items))

    @property
    def latent_shape(self):
        return (self.latent_channels, self.latent_size, self.latent_size)


def build_dataset(paths, weights=None, **dataset_kwargs):
    """One cache -> ``CachedLatentDataset``; several (or explicit weights) -> ``MultiSourceDataset``."""

    if isinstance(paths, str):
        paths = [paths]
    paths = [p for p in paths if p]
    if len(paths) == 1 and not weights:
        return CachedLatentDataset(path=paths[0], **dataset_kwargs)
    return MultiSourceDataset(paths, weights=weights, **dataset_kwargs)


class InfiniteSampler(torch.utils.data.Sampler):
    """Endless shuffled indices; epoch ``e`` uses the permutation seeded by ``seed + e``.

    Rank ``r`` of ``R`` takes every ``R``-th index starting at ``start_idx + r``, so resuming at
    ``start_idx = images seen so far`` continues the same stream.
    """

    def __init__(self, dataset, rank=0, num_replicas=1, shuffle=True, seed=0, start_idx=0):
        super().__init__()
        assert len(dataset) > 0 and num_replicas > 0 and 0 <= rank < num_replicas
        self.dataset_size = len(dataset)
        self.start_idx = int(start_idx) + int(rank)
        self.stride = int(num_replicas)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)

    def __iter__(self):
        idx = self.start_idx
        epoch = None
        order = np.arange(self.dataset_size)
        while True:
            if epoch != idx // self.dataset_size:
                epoch = idx // self.dataset_size
                order = np.arange(self.dataset_size)
                if self.shuffle:
                    np.random.RandomState((self.seed + epoch) % (1 << 31)).shuffle(order)
            yield int(order[idx % self.dataset_size])
            idx += self.stride
