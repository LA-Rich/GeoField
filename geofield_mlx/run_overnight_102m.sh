#!/bin/sh
# End-to-end resumable overnight training & evaluation pipeline for GeoField-H-102M v3
# (606M-token SmolLM2 curated pretraining + T=1024 annealing + SmolTalk Chat SFT + Official LLM Eval Harness)
set -eu
cd "$(dirname "$0")/.."

UV_RUN="uv run --no-project -p 3.12 --with mlx --with datasets --with sentencepiece==0.2.1 --with numpy==2.2.6 python -B -u"

echo "=== [1/5] Ensuring 650M-token SmolLM2 corpus + 80K SmolTalk SFT shards exist ==="
$UV_RUN -m geofield_mlx.data_v3 --total-tokens 650000000 --sft-convos 80000

echo "=== [2/5] Stage-1 WSD Pretraining: GeoField-H-102M v3 (606M tokens, resumable!) ==="
$UV_RUN -m geofield_mlx.train_v3 \
  --mode pretrain --name geofield_h_102m --resume \
  --arch geofield --d-model 768 --layers 12 --heads 12 --d-key 8 --d-ff 2048 \
  --swa-every 4 --swa-window 256 --rot-deadzone 0.05 \
  --seq-len 512 --batch-size 32 --grad-acc 2 \
  --steps 18500 --lr 6e-4 --log-every 250 --save-every 750 --seed 42

echo "=== [3/5] Stage-2 Context-Extension Annealing (T=1024, 24.6M tokens) ==="
$UV_RUN -m geofield_mlx.train_v3 \
  --mode pretrain --name geofield_h_102m_ctx1k --init-from geofield_h_102m --resume \
  --seq-len 1024 --batch-size 16 --grad-acc 2 \
  --steps 750 --lr 1.5e-4 --log-every 150 --save-every 250 --seed 43

echo "=== [4/5] Stage-3 Multi-Turn SmolTalk Chat SFT (1,500 steps) ==="
$UV_RUN -m geofield_mlx.train_v3 \
  --mode sft --base-name geofield_h_102m_ctx1k --name geofield_h_102m_chat \
  --seq-len 512 --batch-size 16 --steps 1500 --lr 1.5e-4 --log-every 250 --seed 44

echo "=== [5/5] Official Zero-Shot LLM Eval Harness + GPU Streaming Speed ==="
$UV_RUN -m geofield_mlx.eval_harness --model results/geofield_mlx/geofield_h_102m_ctx1k --max-items 500
$UV_RUN -m geofield_mlx.eval_harness --model results/geofield_mlx/geofield_h_102m_chat --max-items 500
uv run --no-project -p 3.12 --with mlx --with sentencepiece==0.2.1 python -B -m geofield_mlx.chat \
  --model results/geofield_mlx/geofield_h_102m_chat --bench 200

echo "=== ALL STAGES COMPLETE! ==="
