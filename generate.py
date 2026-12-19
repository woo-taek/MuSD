# Copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Generate images with a MuSD student, using only diffusers.

The student is a drop-in SD3.5 Medium transformer. MuSD's 2-step sampler is the stochastic
flow-matching Euler scheduler with no timestep shift at sigmas [1.0, 0.7], without CFG::

    python generate.py --musd <hub-id-or-folder> --prompt "a corgi wearing a red scarf" --outdir out

``--lora`` loads the LoRA adapter onto the base model instead of the merged transformer
(identical up to bf16 rounding). ``--prompts file.txt`` reads one prompt per line.
"""

import argparse
import json
import os

import torch


def read_musd_config(musd: str) -> dict:
    if os.path.isdir(musd):
        path = os.path.join(musd, "musd_config.json")
    else:
        from huggingface_hub import hf_hub_download  # pylint: disable=import-outside-toplevel

        path = hf_hub_download(musd, "musd_config.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_pipeline(musd: str, base: str, use_lora: bool = False, dtype=torch.bfloat16):
    from diffusers import (FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel,  # pylint: disable=import-outside-toplevel
                           StableDiffusion3Pipeline)

    if use_lora:
        # Fuse in fp32, then cast: this reproduces the merged transformer exactly (fusing in bf16 rounds differently).
        transformer = SD3Transformer2DModel.from_pretrained(base, subfolder="transformer", torch_dtype=torch.float32)
        pipe = StableDiffusion3Pipeline.from_pretrained(base, transformer=transformer, torch_dtype=dtype)
        pipe.load_lora_weights(musd, subfolder="lora", weight_name="pytorch_lora_weights.safetensors")
        pipe.fuse_lora()
        pipe.unload_lora_weights()
        pipe.transformer.to(dtype)
    else:
        transformer = SD3Transformer2DModel.from_pretrained(musd, subfolder="transformer", torch_dtype=dtype)
        pipe = StableDiffusion3Pipeline.from_pretrained(base, transformer=transformer, torch_dtype=dtype)
    # x_{j+1} = (1 - s_{j+1}) x0_hat + s_{j+1} * fresh noise, at the unshifted sigmas the student was trained on.
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, shift=1.0,
                                                                stochastic_sampling=True)
    return pipe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--musd", required=True, help="MuSD model: Hugging Face repo id or local folder.")
    ap.add_argument("--base", default="stabilityai/stable-diffusion-3.5-medium",
                    help="Base pipeline (text encoders, VAE; and the transformer with --lora).")
    ap.add_argument("--prompt", action="append", default=[], help="Prompt (repeatable).")
    ap.add_argument("--prompts", default=None, help="Text file with one prompt per line.")
    ap.add_argument("--outdir", default="samples")
    ap.add_argument("--seed", type=int, default=0, help="Image i uses seed + i.")
    ap.add_argument("--num-per-prompt", type=int, default=1)
    ap.add_argument("--lora", action="store_true", help="Base model + LoRA adapter instead of the merged transformer.")
    ap.add_argument("--cpu-offload", action="store_true", help="Model CPU offload (lower GPU memory).")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    prompts = list(args.prompt)
    if args.prompts:
        with open(args.prompts, encoding="utf-8") as f:
            prompts += [line.strip() for line in f if line.strip()]
    if not prompts:
        ap.error("give --prompt or --prompts")

    cfg = read_musd_config(args.musd)
    sigmas = [t / 1000.0 for t in cfg["gen_timesteps"]]
    pipe = load_pipeline(args.musd, args.base, use_lora=args.lora)
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)

    os.makedirs(args.outdir, exist_ok=True)
    index = 0
    with open(os.path.join(args.outdir, "prompts.jsonl"), "at", encoding="utf-8") as log:
        for prompt in prompts:
            for _ in range(args.num_per_prompt):
                seed = args.seed + index
                torch.manual_seed(seed)  # the scheduler draws its step noise from the global RNG
                image = pipe(prompt=prompt, sigmas=sigmas, guidance_scale=1.0,
                             height=cfg.get("resolution", 1024), width=cfg.get("resolution", 1024),
                             max_sequence_length=cfg.get("t5_seq_len") or 256,
                             generator=torch.Generator("cpu").manual_seed(seed)).images[0]
                image.save(os.path.join(args.outdir, f"{index:06d}.png"))
                log.write(json.dumps(dict(index=index, seed=seed, prompt=prompt)) + "\n")
                index += 1
    print(f"wrote {index} images to {args.outdir}")


if __name__ == "__main__":
    main()
