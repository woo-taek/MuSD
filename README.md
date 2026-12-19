# MuSD: 2-step Stable Diffusion 3.5 Medium

Official code for **Diffusion as a Multi-Scale Discriminator: Rethinking Noise Scales for Diffusion Model Distillation** (ICLR 2027).

Wootaek Jeong, Junghyo Sohn, Sujeong Song, Yeajin Shon, Heung-Il Suk

[[Paper]](https://openreview.net/forum?id=p0JqtZGmch) [[Model]](https://huggingface.co/wtjeong/MuSD) 

MuSD distils Stable Diffusion 3.5 Medium into a **2-step** text-to-image generator at 1024 px, with no
classifier-free guidance at inference. The student is trained by adversarial distribution matching
against a mix of real photographs and curated synthetic images; the critic reads frozen features of
the teacher through multi-resolution heads.

## Quick start (diffusers only)

The released student is a drop-in replacement for the SD3.5 Medium transformer. Its sampler is the
stochastic flow-matching Euler scheduler at sigmas `[1.0, 0.7]` with no timestep shift:

```python
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel, StableDiffusion3Pipeline

transformer = SD3Transformer2DModel.from_pretrained("wtjeong/MuSD", subfolder="transformer", torch_dtype=torch.bfloat16)
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-medium", transformer=transformer, torch_dtype=torch.bfloat16
).to("cuda")
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
    pipe.scheduler.config, shift=1.0, stochastic_sampling=True
)

torch.manual_seed(0)  # the scheduler draws its step noise from the global RNG
image = pipe(
    "A red fox sitting in fresh snow at sunrise, photograph",
    sigmas=[1.0, 0.7], guidance_scale=1.0, height=1024, width=1024,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
image.save("fox.png")
```

Or with the script in this repository:

```bash
pip install -r requirements.txt
python generate.py --musd wtjeong/MuSD --prompt "A red fox sitting in fresh snow at sunrise, photograph" --outdir samples
python generate.py --musd wtjeong/MuSD --prompts prompts.txt --outdir samples   # one prompt per line
```

`--lora` loads the LoRA adapter onto the base model instead of the merged transformer, and
`--cpu-offload` lowers GPU memory. SD3.5 Medium is a gated model: accept its license on Hugging Face
and log in (`hf auth login`) first.

## Method

| | |
|---|---|
| Student | SD3.5 Medium + LoRA (rank 64, alpha 64) on attention and MLP projections, initialised from the teacher |
| Sampling | `x1 = G(z, t=1000)`, `y = 0.3 x1 + 0.7 eps` (fresh noise), `x2 = G(y, t=700)` |
| Critic | frozen teacher (MMDiT blocks 10 and 12) on noised inputs; multi-resolution readout heads (4 scales, blur pyramid, band-pass 0.5) plus a final head on both layers, with a generator-step embedding |
| Critic noise | step-1 outputs at `t in [700, 999]`, step-2 outputs at `t in [10, 999]`; `t ~ Beta(1, 3)` over the range |
| Losses | hinge loss for the critic; `-D` for the student, plus the teacher's CFG direction at `t in [500, 980]`, rescaled per sample to the norm of the adversarial gradient |
| Training | 500k images, batch 256, 500 kimg; Adam(0, 0.99), lr 1e-4 (student) / 4e-5 (critic); EMA half-life 500 kimg; caption dropout 0.1 |

Each micro-batch trains one of the two generator steps, drawn uniformly. Step 1 runs from pure noise;
step 2 starts from the student's own step-1 output re-noised to `t = 700`, so it learns to refine what
step 1 actually produces.

## Training

### 1. Data

A data folder holds the images and a `metadata.jsonl` with one record per image:

```json
{"file_name": "0000/abc.jpg", "text": "A red fox sitting in fresh snow at sunrise."}
```

### 2. Cache latents and text embeddings

Training reads only pre-computed VAE latents and frozen text-encoder embeddings, so the three text
encoders never sit on the training GPUs:

```bash
python prepare_cache.py --data-root /data/part0 --outdir /cache/part0 --resolution 1024 --t5-seq-len 256
```

A 250k-image cache at 1024 px takes about 1.0 TB (fp16; the text embeddings are most of it).
Several caches can be mixed with repeated `--cache` flags (sampled in proportion to their size, or
with `--cache-weights`).

### 3. Train

```bash
bash scripts/train_1024.sh runs/musd-1024 /cache/part0 /cache/part1
```

This is the released recipe. It ran on 2 x NVIDIA B200 (180 GB) for about 27 hours (190 s/kimg,
peak 87-157 GB per GPU at `--batch-gpu 32`). With smaller GPUs set `BATCH_GPU=8` (or lower): the
global batch of 256 is kept by gradient accumulation. `RESUME=runs/musd-1024 bash scripts/train_1024.sh ...`
continues from the newest `training-state-*.pt`.

A run directory collects `log.txt`, `stats.jsonl`, sample grids `fakes_<kimg>.png`, merged EMA
students `student-ema-<kimg>/` (every 2 ticks) and resumable `training-state-<kimg>.pt` files
(LoRA, critic and optimiser state; every 5 ticks). `train.py --help` lists every option.

### 4. Export

```bash
python tools/export_weights.py --state runs/musd-1024/training-state-000500.pt --out export/musd-1024
```

writes the merged transformer, the LoRA adapter in diffusers format and `musd_config.json` (read by
`generate.py`).

## Tests

```bash
# a tiny stand-in SD3 model and cache; trains for 2 kimg in about 2 minutes on one GPU
python tests/make_tiny_assets.py --outdir /tmp/musd-tiny
torchrun --standalone --nproc_per_node 1 train.py --outdir /tmp/musd-tiny/run \
    --cache /tmp/musd-tiny/cache --model /tmp/musd-tiny/model --feature-layers 2,4 \
    --lora-rank 8 --lora-alpha 8 --batch 8 --batch-gpu 4 --duration 0.002 --tick 1 --snap 1 --dump 1 --seed 0

# the diffusers pipeline against the sampler used in training (needs the released model)
python tests/check_pipeline.py --musd wtjeong/MuSD --lora
```

Tested with Python 3.12, PyTorch 2.10, diffusers 0.39, transformers 5.14, peft 0.18.

## License

The code is released under the Apache License 2.0 (see `LICENSE` and `NOTICE`); it is derived from
[SiD](https://github.com/mingyuanzhou/SiD). The MuSD weights are a derivative of Stable Diffusion 3.5
Medium and are released under the
[Stability AI Community License](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/blob/main/LICENSE.md).

## Citation

```bibtex
@inproceedings{jeong2027musd,
  title     = {Diffusion as a Multi-Scale Discriminator: Rethinking Noise Scales for Diffusion Model Distillation},
  author    = {Jeong, Wootaek and Sohn, Junghyo and Song, Sujeong and Shon, Yeajin and Suk, Heung-Il},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

This code builds on [SiD](https://github.com/mingyuanzhou/SiD) and
[diffusers](https://github.com/huggingface/diffusers). The teacher is
[Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) by
Stability AI. Training images come from [Fine-T2I](https://huggingface.co/datasets/ma-xu/fine-t2i) and
[Aesthetic-4K](https://huggingface.co/datasets/zhang0jhon/Aesthetic-4K).
