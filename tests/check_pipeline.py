# Copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Check that the plain diffusers pipeline reproduces MuSD's own 2-step sampler.

Runs the same prompt, initial latent and step noise through (a) ``StableDiffusion3Pipeline`` with
the stochastic flow-matching scheduler (``generate.py``) and (b) the sampler used in training
(``musd.sampling``), and compares the final latents. With ``--lora`` it also loads the base model
plus the LoRA adapter and compares it with the merged transformer::

    python tests/check_pipeline.py --musd <hub-id-or-folder> [--lora]
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generate import load_pipeline, read_musd_config  # noqa: E402
from musd.networks import SD3FewStepGenerator  # noqa: E402
from musd.sampling import next_input  # noqa: E402


@torch.no_grad()
def pipeline_latents(pipe, prompt, cfg, seed):
    res = cfg["resolution"]
    torch.manual_seed(seed)  # the scheduler draws its step noise from the global RNG
    return pipe(prompt=prompt, sigmas=[t / 1000.0 for t in cfg["gen_timesteps"]], guidance_scale=1.0,
                height=res, width=res, max_sequence_length=cfg["t5_seq_len"],
                generator=torch.Generator("cpu").manual_seed(seed), output_type="latent").images


@torch.no_grad()
def musd_latents(pipe, prompt, cfg, seed):
    from diffusers.utils.torch_utils import randn_tensor  # pylint: disable=import-outside-toplevel

    device, dtype = pipe.transformer.device, pipe.transformer.dtype
    pe, _, po, _ = pipe.encode_prompt(prompt=prompt, prompt_2=prompt, prompt_3=prompt, device=device,
                                      do_classifier_free_guidance=False,
                                      max_sequence_length=cfg["t5_seq_len"])
    lat = cfg["resolution"] // pipe.vae_scale_factor
    shape = (1, pipe.transformer.config.in_channels, lat, lat)
    z = randn_tensor(shape, generator=torch.Generator("cpu").manual_seed(seed), device=device, dtype=dtype)
    torch.manual_seed(seed)
    G = SD3FewStepGenerator(pipe.transformer, init_sigma=float(cfg.get("init_sigma", 1.0)))
    sigmas = [t / 1000.0 for t in cfg["gen_timesteps"]]
    x = None
    for j, s in enumerate(sigmas):
        inp = z if j == 0 else next_input(x, s, generator=None)
        x = G(inp, pe, po, sigma=s)
    return x.to(dtype)


def compare(name, a, b, vae=None):
    """Latent difference and, with ``vae``, the PSNR between the decoded 8-bit images."""
    d = (a.float() - b.float()).abs()
    msg = f"{name:42s} max|diff| {d.max().item():.3e}   mean|diff| {d.mean().item():.3e}   identical {torch.equal(a, b)}"
    if vae is not None:
        with torch.no_grad():
            imgs = [((vae.decode(x.to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor).sample
                      .float().clamp(-1, 1) + 1) * 127.5).round() for x in (a, b)]
        mse = (imgs[0] - imgs[1]).pow(2).mean().item()
        msg += "   image PSNR " + ("inf" if mse == 0 else f"{10 * torch.log10(torch.tensor(255.0 ** 2 / mse)).item():.1f} dB")
    print(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--musd", required=True)
    ap.add_argument("--base", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--prompt", default="A red fox sitting in fresh snow at sunrise, photograph")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lora", action="store_true", help="Also check base + LoRA against the merged model.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = read_musd_config(args.musd)
    pipe = load_pipeline(args.musd, args.base).to(args.device)
    pipe.set_progress_bar_config(disable=True)
    ref = pipeline_latents(pipe, args.prompt, cfg, args.seed)
    compare("diffusers pipeline vs MuSD sampler", ref, musd_latents(pipe, args.prompt, cfg, args.seed), pipe.vae)
    compare("diffusers pipeline, run twice", ref, pipeline_latents(pipe, args.prompt, cfg, args.seed))
    merged = {k: v.detach().float().cpu() for k, v in pipe.transformer.state_dict().items()}
    del pipe
    torch.cuda.empty_cache()

    if args.lora:
        pipe = load_pipeline(args.musd, args.base, use_lora=True).to(args.device)
        pipe.set_progress_bar_config(disable=True)
        fused = pipe.transformer.state_dict()
        worst = max((fused[k].float().cpu() - v).abs().max().item() for k, v in merged.items())
        n_same = sum(torch.equal(fused[k].float().cpu(), v) for k, v in merged.items())
        print(f"{'base + LoRA vs merged: weights':42s} max|diff| {worst:.3e}   identical tensors {n_same}/{len(merged)}")
        compare("base + LoRA vs merged: latents", ref, pipeline_latents(pipe, args.prompt, cfg, args.seed), pipe.vae)


if __name__ == "__main__":
    main()
