#!/bin/bash
# Released MuSD 1024 px recipe: SD3.5 Medium -> 2-step student (t = 1000, 700), 500 kimg.
#
# The released model was trained on 2 x 180 GB GPUs (global batch 256, 32 per GPU per round,
# 4 accumulation rounds). With less memory, lower --batch-gpu: the global batch, and hence the
# optimisation, stays the same.
#
#   bash scripts/train_1024.sh <run dir> <cache dir> [<cache dir> ...]
set -euo pipefail
OUT=${1:?run directory}; shift
CACHES=()
for c in "$@"; do CACHES+=(--cache "$c"); done
[ ${#CACHES[@]} -gt 0 ] || { echo "give at least one cache directory (prepare_cache.py)"; exit 1; }
NGPU=${NGPU:-2}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}

cd "$(dirname "$0")/.."
torchrun --standalone --nproc_per_node "$NGPU" train.py \
  --outdir "$OUT" "${CACHES[@]}" --model "$MODEL" \
  --batch 256 --batch-gpu ${BATCH_GPU:-32} --duration 0.5 --seed 0 \
  --lora-rank 64 --lora-alpha 64 --caption-dropout 0.1 \
  --gen-timesteps 1000,700 --gen-cls-weight 1.0 --gen-cls-t-min 500 --gen-cls-t-max 980 \
  --feature-layers 10,12 --critic-scales 4 --critic-stage-stride 2 --critic-final-agg concat \
  --critic-band-pass 0.5 --critic-step-embed 1 \
  --critic-sigma-mode beta --critic-beta-alpha 1.0 --critic-beta-beta 3.0 \
  --critic-t-min 10 --critic-t-max 999 --critic-step-t-min 700,10 --critic-step-t-max 999,999 \
  --glr 1e-4 --lr 4e-5 --ema 0.5 --grad-clip 1.0 --grad-checkpointing 1 \
  --tick 20 --snap 2 --dump 5 --dump-early 2 --dump-early-until 10 \
  ${RESUME:+--resume "$RESUME"}
