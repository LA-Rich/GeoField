#!/bin/sh
# End-to-end 3-Stage MOHAWK/RADLADS Distillation:
#   Qwen/Qwen2.5-0.5B-Instruct (494M, quadratic KV) -> GeoField-H-0.5B (505M, 2.18 MB constant O(1) memory!)
# Tuned for Apple M3 Ultra GPU (~2 hours total, $0 cost).
set -eu
cd "$(dirname "$0")/.."

UV_RUN="uv run --no-project -p 3.12 --with mlx --with datasets --with tokenizers --with huggingface_hub --with safetensors --with numpy==2.2.6 python -B -u"

echo "=== [1/5] Ensuring 25M-token Qwen distillation dataset exists ==="
$UV_RUN -m geofield_distill.data \
  --teacher Qwen/Qwen2.5-0.5B-Instruct \
  --out-dir data/geofield_distill/qwen05b \
  --fineweb-tokens 10000000 --cosmo-tokens 6000000 --chat-mix-tokens 9000000 --sft-seqs 12000

echo "=== [2/5] Stage 1: Parallel Layerwise Attention Alignment (18 GeoField layers, 600 steps) ==="
$UV_RUN -m geofield_distill.distill \
  --stage 1 --teacher Qwen/Qwen2.5-0.5B-Instruct \
  --data-dir data/geofield_distill/qwen05b \
  --out-dir results/geofield_distill/qwen05b_stage1 \
  --swa-every 4 --swa-window 512 --d-key 16 --rot-deadzone 0.05 \
  --steps 600 --batch-size 16 --seq-len 512 --lr 8e-4 \
  --log-every 50 --save-every 200 --seed 42

echo "=== [3/5] Stage 2: End-to-End Hidden + Top-64 Teacher Logit KL + CE (1,200 steps) ==="
$UV_RUN -m geofield_distill.distill \
  --stage 2 --teacher Qwen/Qwen2.5-0.5B-Instruct \
  --data-dir data/geofield_distill/qwen05b \
  --init-from results/geofield_distill/qwen05b_stage1 \
  --out-dir results/geofield_distill/qwen05b_stage2 \
  --steps 1200 --batch-size 8 --grad-acc 1 --seq-len 512 --lr 2e-4 --topk 64 \
  --log-every 50 --save-every 300 --seed 43

echo "=== [4/5] Stage 3: Assistant-Masked Chat & Coding Polish (300 steps) ==="
$UV_RUN -m geofield_distill.distill \
  --stage 3 --teacher Qwen/Qwen2.5-0.5B-Instruct \
  --data-dir data/geofield_distill/qwen05b \
  --init-from results/geofield_distill/qwen05b_stage2 \
  --out-dir results/geofield_distill/qwen05b_geofield_h_chat \
  --steps 300 --batch-size 8 --grad-acc 1 --lr 6e-5 --topk 64 \
  --log-every 50 --save-every 150 --seed 44

echo "=== [5/5] Direct Head-to-Head Benchmark vs Qwen2.5-0.5B-Instruct Teacher ==="
$UV_RUN -m geofield_distill.eval_distill \
  --student results/geofield_distill/qwen05b_geofield_h_chat \
  --data-dir data/geofield_distill/qwen05b \
  --max-items 300

echo "=== DISTILLATION & BENCHMARK COMPLETE! ==="
