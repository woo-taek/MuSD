# Copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Export a MuSD training state as a merged transformer and a diffusers LoRA adapter.

A LoRA run saves only the adapter tensors in ``training-state-*.pt``. This rebuilds the adapter on
the base SD3.5 Medium transformer, loads the EMA (default) or raw student tensors, and writes::

    <out>/transformer/            merged SD3Transformer2DModel (bf16 safetensors)
    <out>/lora/pytorch_lora_weights.safetensors   fp32 adapter in diffusers format (load_lora_weights)
    <out>/musd_config.json        sampler settings read by generate.py

    python tools/export_weights.py --state runs/musd-1024/training-state-000500.pt --out export/musd-1024
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def adapter_tensors(state: dict) -> dict:
    """``transformer.base_model.model.<module>.lora_X.default.weight`` -> ``<module>.lora_X.weight``."""

    out = {}
    for k, v in state.items():
        if "lora_" not in k:
            continue
        k = k.split("base_model.model.", 1)[1] if "base_model.model." in k else k.split("transformer.", 1)[-1]
        out[k.replace(".default.", ".")] = v.detach().to(torch.float32).contiguous()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True, help="training-state-*.pt of a LoRA run.")
    ap.add_argument("--options", default=None, help="training_options.json (default: next to --state).")
    ap.add_argument("--base", default=None, help="Base SD3.5 Medium repo or folder (default: the run's model_path).")
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", default="G_ema_state", choices=["G_ema_state", "G_state"])
    ap.add_argument("--resolution", type=int, default=None, help="Default: from the run's first cache.")
    ap.add_argument("--t5-seq-len", type=int, default=None, help="Default: from the run's first cache, else 256.")
    args = ap.parse_args()

    from diffusers import SD3Transformer2DModel, StableDiffusion3Pipeline  # pylint: disable=import-outside-toplevel
    from peft import LoraConfig, get_peft_model  # pylint: disable=import-outside-toplevel

    opts_path = args.options or os.path.join(os.path.dirname(os.path.abspath(args.state)), "training_options.json")
    with open(opts_path, encoding="utf-8") as f:
        o = json.load(f)
    if not o.get("lora_rank"):
        raise SystemExit("Not a LoRA run: its training state already holds the full student.")
    base = args.base or o["model_path"]

    meta = {}
    caches = o.get("cache_path") or []
    first = caches[0] if isinstance(caches, list) and caches else caches
    if first and os.path.isfile(os.path.join(first, "meta.json")):
        with open(os.path.join(first, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    resolution = args.resolution or meta.get("resolution")
    if not resolution:
        raise SystemExit("Pass --resolution (the run's cache is not available to read it from).")
    t5_seq_len = args.t5_seq_len or meta.get("t5_seq_len") or 256

    state = torch.load(args.state, map_location="cpu", weights_only=False)[args.which]
    lora = adapter_tensors(state)
    if not lora:
        raise SystemExit(f"No LoRA tensors in {args.which}.")
    targets = [t.strip() for t in o["lora_targets"].split(",") if t.strip()]
    config = LoraConfig(r=int(o["lora_rank"]), lora_alpha=float(o["lora_alpha"]), lora_dropout=0.0,
                        target_modules=targets, init_lora_weights="gaussian")

    print(f"[export] {len(lora)} adapter tensors from {args.which}; base {base}", flush=True)
    transformer = SD3Transformer2DModel.from_pretrained(base, subfolder="transformer", torch_dtype=torch.float32)
    peft_model = get_peft_model(transformer, config)
    wrapped = {}
    for k, v in lora.items():
        m = re.fullmatch(r"(.*)\.(lora_[AB])\.weight", k)
        wrapped[f"base_model.model.{m.group(1)}.{m.group(2)}.default.weight"] = v
    missing, unexpected = peft_model.load_state_dict(wrapped, strict=False)
    if unexpected or any("lora_" in k for k in missing):
        raise SystemExit(f"Adapter does not match the base: unexpected {unexpected[:4]}, "
                         f"missing {[k for k in missing if 'lora_' in k][:4]}")

    os.makedirs(args.out, exist_ok=True)
    merged = peft_model.merge_and_unload().to(torch.bfloat16)
    merged.save_pretrained(os.path.join(args.out, "transformer"), safe_serialization=True)
    del merged, peft_model, transformer
    # diffusers records the local base path in the config; point it at the hub id instead.
    cfg_path = os.path.join(args.out, "transformer", "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        tcfg = json.load(f)
    tcfg["_name_or_path"] = "stabilityai/stable-diffusion-3.5-medium"
    with open(cfg_path, "wt", encoding="utf-8") as f:
        json.dump(tcfg, f, indent=2, sort_keys=True)
        f.write("\n")

    metadata = config.to_dict()
    metadata = {k: (sorted(v) if isinstance(v, set) else v) for k, v in metadata.items()}
    metadata = json.loads(json.dumps(metadata, default=str))
    StableDiffusion3Pipeline.save_lora_weights(
        os.path.join(args.out, "lora"), transformer_lora_layers=lora,  # fp32, as trained
        transformer_lora_adapter_metadata=metadata, safe_serialization=True)

    kimg = int(re.search(r"(\d+)", os.path.basename(args.state)).group(1))
    with open(os.path.join(args.out, "musd_config.json"), "wt", encoding="utf-8") as f:
        json.dump(dict(base_model="stabilityai/stable-diffusion-3.5-medium", gen_timesteps=list(o["gen_timesteps"]),
                       init_sigma=float(o.get("init_sigma", 1.0)), resolution=int(resolution),
                       t5_seq_len=int(t5_seq_len), guidance_scale=1.0, kimg=kimg,
                       lora_rank=int(o["lora_rank"]), lora_alpha=float(o["lora_alpha"]), lora_targets=targets),
                  f, indent=2)
    print(f"[export] -> {args.out}")


if __name__ == "__main__":
    main()
