# Copyright (c) 2024, Mingyuan Zhou. All rights reserved.
# Modifications copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Pre-compute SD3 VAE latents and frozen text-encoder embeddings for MuSD training.

SD3.5 Medium conditions on three frozen text encoders (CLIP-L, OpenCLIP-G, T5-XXL), which would
take most of the GPU budget inside the training loop. This script runs them once and stores

    (latent_mean, latent_std, prompt_embeds, pooled_prompt_embeds)

as fp16 memory maps; ``train.py`` reads only these files (layout: ``musd/dataset.py``).

The data root holds the images and a ``metadata.jsonl`` with one ``{"file_name": ..., "text": ...}``
record per image (other key names are detected, or pass ``--file-key`` / ``--caption-key``)::

    python prepare_cache.py --data-root /path/data --outdir /path/cache/part0 \
        --model stabilityai/stable-diffusion-3.5-medium --resolution 1024

Images are resized so the short side is ``--resolution`` and center-cropped (the default): captions
usually describe the whole frame, and a random crop can remove objects they mention. The cache of
the 1024 px model uses ``--t5-seq-len 256`` (prompt embeddings of length 77 + 256 = 333).

The same images at another resolution: the text embeddings do not depend on it, so
``--text-from <existing cache>`` encodes only the latents and symlinks the text files. The existing
cache must hold the same pairs in the same order; its captions.jsonl is checked entry by entry.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import List, Optional

import numpy as np
import torch
import PIL.Image

PIL.Image.MAX_IMAGE_PIXELS = None


CAPTION_KEYS = ("text", "caption", "prompt", "gpt4o_caption", "description", "long_caption")
FILE_KEYS = ("file_name", "image", "path", "file", "image_path", "filename")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


# ----------------------------------------------------------------------------
# metadata


def _pick_key(record: dict, candidates) -> Optional[str]:
    for key in candidates:
        if key in record and isinstance(record[key], str) and record[key]:
            return key
    return None


def load_records(data_root: str, metadata: Optional[str], caption_key: Optional[str], file_key: Optional[str]):
    """Return ``[(abs_image_path, caption), ...]``."""

    meta_path = metadata or os.path.join(data_root, "metadata.jsonl")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(
            f"No metadata.jsonl found at {meta_path}. Pass --metadata explicitly."
        )

    records = []
    with open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"{meta_path} is empty.")

    file_key = file_key or _pick_key(records[0], FILE_KEYS)
    caption_key = caption_key or _pick_key(records[0], CAPTION_KEYS)
    if file_key is None or caption_key is None:
        raise ValueError(
            f"Could not infer keys from {meta_path}. Available keys: {sorted(records[0].keys())}. "
            "Pass --file-key/--caption-key."
        )
    print(f"[cache] metadata keys: file='{file_key}', caption='{caption_key}'")

    base = os.path.dirname(meta_path)
    items = []
    missing = 0
    for record in records:
        rel = record[file_key]
        path = rel if os.path.isabs(rel) else os.path.join(base, rel)
        if not os.path.isfile(path):
            missing += 1
            continue
        items.append((path, str(record[caption_key])))
    if missing:
        print(f"[cache] warning: {missing} entries in metadata point to missing files and were skipped.")
    return items


# ----------------------------------------------------------------------------
# image pipeline


def load_and_crop(path: str, resolution: int, crop: str, rng: np.random.RandomState) -> np.ndarray:
    img = PIL.Image.open(path)
    # JPEG DCT-domain downscale: decoding a 4K frame straight to ~2x target is
    # several times faster than a full decode and visually identical after resize.
    try:
        img.draft("RGB", (resolution * 2, resolution * 2))
    except (AttributeError, ValueError):
        pass
    img = img.convert("RGB")

    w, h = img.size
    scale = resolution / min(w, h)
    new_w, new_h = max(resolution, int(round(w * scale))), max(resolution, int(round(h * scale)))
    img = img.resize((new_w, new_h), PIL.Image.LANCZOS)

    if crop == "center":
        left = (new_w - resolution) // 2
        top = (new_h - resolution) // 2
    elif crop == "random":
        left = int(rng.randint(0, new_w - resolution + 1))
        top = int(rng.randint(0, new_h - resolution + 1))
    else:
        raise ValueError(f"Unknown crop mode '{crop}'.")

    img = img.crop((left, top, left + resolution, top + resolution))
    # np.array (not asarray): PIL buffers are read-only and torch.from_numpy warns.
    return np.array(img, dtype=np.uint8)


class ImageOnlyDataset(torch.utils.data.Dataset):
    def __init__(self, items, resolution: int, crop: str, seed: int = 0):
        self.items = items
        self.resolution = int(resolution)
        self.crop = str(crop)
        self.seed = int(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, _caption = self.items[idx]
        rng = np.random.RandomState((self.seed + idx) % (1 << 31))
        try:
            arr = load_and_crop(path, self.resolution, self.crop, rng)
            ok = True
        except Exception as err:  # pragma: no cover - corrupted source images
            print(f"[cache] failed to read {path}: {err}")
            arr = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
            ok = False
        tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0
        return idx, tensor, ok


# ----------------------------------------------------------------------------
# main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=str, required=True, help="Folder containing metadata.jsonl and images.")
    parser.add_argument("--metadata", type=str, default=None, help="Explicit path to metadata.jsonl.")
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--model", type=str, default="stabilityai/stable-diffusion-3.5-medium")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--crop", type=str, default="center", choices=["center", "random"])
    parser.add_argument("--caption-key", type=str, default=None)
    parser.add_argument("--file-key", type=str, default=None)
    parser.add_argument("--t5-seq-len", type=int, default=256, help="T5 tokens; final seq len is 77 + this.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None, help="Cache only the first N pairs (smoke tests).")
    parser.add_argument("--no-latent-std", action="store_true", help="Store only the posterior mean.")
    parser.add_argument("--vae-dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--text-dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--text-from", type=str, default=None,
                        help="Existing cache of the same pairs (e.g. at another resolution): encode latents only "
                             "and symlink its text embeddings.")
    args = parser.parse_args()

    device = torch.device(args.device)
    vae_dtype = getattr(torch, args.vae_dtype)
    text_dtype = getattr(torch, args.text_dtype)

    items = load_records(args.data_root, args.metadata, args.caption_key, args.file_key)
    if args.limit is not None:
        items = items[: args.limit]
    num_samples = len(items)
    print(f"[cache] {num_samples} image-caption pairs")

    text_meta = None
    if args.text_from is not None:
        src = os.path.abspath(args.text_from)
        if os.path.abspath(args.outdir) == src:
            raise SystemExit("--text-from must be a different cache than --outdir.")
        with open(os.path.join(src, "meta.json"), encoding="utf-8") as f:
            text_meta = json.load(f)
        if int(text_meta["num_samples"]) != num_samples:
            raise SystemExit(f"--text-from has {text_meta['num_samples']} pairs, this data {num_samples}.")
        if int(text_meta["t5_seq_len"]) != args.t5_seq_len:
            raise SystemExit(f"--text-from used t5_seq_len {text_meta['t5_seq_len']}, not {args.t5_seq_len}.")
        n_checked = 0
        with open(os.path.join(src, "captions.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                i = int(r["index"])
                if items[i][0] != r["path"] or items[i][1] != r["caption"]:
                    raise SystemExit(f"--text-from pair {i} differs: {r['path']} vs {items[i][0]}")
                n_checked += 1
        if n_checked != num_samples:
            raise SystemExit(f"--text-from captions.jsonl has {n_checked} entries, expected {num_samples}.")
        print(f"[cache] text embeddings from {src}: all {num_samples} pairs match", flush=True)

    os.makedirs(args.outdir, exist_ok=True)

    from diffusers import AutoencoderKL, StableDiffusion3Pipeline  # pylint: disable=import-outside-toplevel

    print("[cache] loading VAE...")
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", torch_dtype=vae_dtype)
    vae = vae.eval().requires_grad_(False).to(device)
    latent_channels = int(vae.config.latent_channels)
    latent_size = args.resolution // (2 ** (len(vae.config.block_out_channels) - 1))
    shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
    scaling_factor = float(vae.config.scaling_factor)

    if text_meta is None:
        print("[cache] loading text encoders (CLIP-L, OpenCLIP-G, T5-XXL)...")
        pipe = StableDiffusion3Pipeline.from_pretrained(
            args.model,
            transformer=None,
            vae=None,
            torch_dtype=text_dtype,
        )
        pipe.text_encoder.to(device)
        pipe.text_encoder_2.to(device)
        pipe.text_encoder_3.to(device)

        @torch.no_grad()
        def encode_captions(captions: List[str]):
            prompt_embeds, _neg, pooled, _neg_pooled = pipe.encode_prompt(
                prompt=captions,
                prompt_2=captions,
                prompt_3=captions,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
                max_sequence_length=args.t5_seq_len,
            )
            return prompt_embeds.float(), pooled.float()

        probe_prompt, probe_pooled = encode_captions([items[0][1]])
        embed_seq_len = int(probe_prompt.shape[1])
        embed_dim = int(probe_prompt.shape[2])
        pooled_dim = int(probe_pooled.shape[1])
        print(f"[cache] prompt_embeds {tuple(probe_prompt.shape)}, pooled {tuple(probe_pooled.shape)}")

        # Empty prompt: caption dropout and the teacher CFG direction.
        null_prompt, null_pooled = encode_captions([""])
        torch.save(
            dict(prompt_embeds=null_prompt.cpu().half(), pooled_prompt_embeds=null_pooled.cpu().half()),
            os.path.join(args.outdir, "null_embeds.pt"),
        )
    else:
        embed_seq_len, embed_dim, pooled_dim = (int(text_meta[k]) for k in ("embed_seq_len", "embed_dim", "pooled_dim"))
        for name in ("prompt_embeds.npy", "pooled_embeds.npy", "null_embeds.pt"):
            dst = os.path.join(args.outdir, name)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.join(os.path.abspath(args.text_from), name), dst)

    store_std = not args.no_latent_std
    text_elems = 0 if text_meta is not None else embed_seq_len * embed_dim + pooled_dim
    est_gb = num_samples * (text_elems + (2 if store_std else 1) * latent_channels * latent_size ** 2) * 2 / 2 ** 30
    print(f"[cache] allocating ~{est_gb:.1f} GiB of fp16 memmaps in {args.outdir}")

    latent_mean_mm = np.lib.format.open_memmap(
        os.path.join(args.outdir, "latent_mean.npy"), mode="w+", dtype=np.float16,
        shape=(num_samples, latent_channels, latent_size, latent_size),
    )
    latent_std_mm = None
    if store_std:
        latent_std_mm = np.lib.format.open_memmap(
            os.path.join(args.outdir, "latent_std.npy"), mode="w+", dtype=np.float16,
            shape=(num_samples, latent_channels, latent_size, latent_size),
        )
    prompt_mm = pooled_mm = None
    if text_meta is None:
        prompt_mm = np.lib.format.open_memmap(
            os.path.join(args.outdir, "prompt_embeds.npy"), mode="w+", dtype=np.float16,
            shape=(num_samples, embed_seq_len, embed_dim),
        )
        pooled_mm = np.lib.format.open_memmap(
            os.path.join(args.outdir, "pooled_embeds.npy"), mode="w+", dtype=np.float16,
            shape=(num_samples, pooled_dim),
        )

    loader = torch.utils.data.DataLoader(
        ImageOnlyDataset(items, args.resolution, args.crop),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        prefetch_factor=4 if args.workers > 0 else None,
    )

    caption_log = open(os.path.join(args.outdir, "captions.jsonl"), "wt", encoding="utf-8")
    num_failed = 0
    start = time.time()
    with torch.no_grad():
        for batch_idx, (indices, images, ok) in enumerate(loader):
            idx_np = indices.numpy()
            images = images.to(device, non_blocking=True)

            posterior = vae.encode(images.to(vae_dtype)).latent_dist
            mean = (posterior.mean.float() - shift_factor) * scaling_factor
            latent_mean_mm[idx_np] = mean.cpu().numpy().astype(np.float16)
            if store_std:
                std = posterior.std.float() * scaling_factor
                latent_std_mm[idx_np] = std.cpu().numpy().astype(np.float16)

            if text_meta is None:
                captions = [items[i][1] for i in idx_np]
                prompt_embeds, pooled = encode_captions(captions)
                prompt_mm[idx_np] = prompt_embeds.cpu().numpy().astype(np.float16)
                pooled_mm[idx_np] = pooled.cpu().numpy().astype(np.float16)

            for i, good in zip(idx_np, ok.tolist()):
                if not good:
                    num_failed += 1
                caption_log.write(json.dumps(dict(index=int(i), path=items[i][0], caption=items[i][1], ok=bool(good))) + "\n")

            if batch_idx % 20 == 0:
                done = int(idx_np[-1]) + 1
                elapsed = time.time() - start
                rate = done / max(elapsed, 1e-6)
                eta = (num_samples - done) / max(rate, 1e-6)
                print(f"[cache] {done}/{num_samples}  {rate:.1f} img/s  eta {eta/60:.1f} min", flush=True)

    caption_log.close()
    latent_mean_mm.flush()
    if store_std:
        latent_std_mm.flush()
    if text_meta is None:
        prompt_mm.flush()
        pooled_mm.flush()

    meta = dict(
        num_samples=num_samples,
        resolution=args.resolution,
        crop=args.crop,
        latent_channels=latent_channels,
        latent_size=latent_size,
        embed_seq_len=embed_seq_len,
        embed_dim=embed_dim,
        pooled_dim=pooled_dim,
        t5_seq_len=args.t5_seq_len,
        store_latent_std=store_std,
        dtype="float16",
        model=args.model,
        vae_shift_factor=shift_factor,
        vae_scaling_factor=scaling_factor,
        num_failed_images=num_failed,
        data_root=os.path.abspath(args.data_root),
    )
    if text_meta is not None:
        meta["text_from"] = os.path.abspath(args.text_from)
    with open(os.path.join(args.outdir, "meta.json"), "wt") as f:
        json.dump(meta, f, indent=2)

    print(f"[cache] done in {(time.time() - start)/60:.1f} min ({num_failed} unreadable images)")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
