#!/bin/sh
# Resumable Local M3 Ultra GPU Scale-Up Pipeline for GeoField-H-83M v4 ($0!)
# (Looped K=3 [14 eff layers, D=896, d_ff=2560] + MuonAdamW + Surprise-Gated Householder-Delta + MTP-4)
#
# Uses B=8 x grad_acc=4 (~0.75s Metal command buffers) + caffeinate -i + 250-step checkpoints
# + automatic recovery so macOS GPU idle resets never halt the overnight run!
set -eu
cd "$(dirname "$0")/.."

UV_RUN="uv run --no-project -p 3.12 --with mlx --with datasets --with sentencepiece==0.2.1 --with numpy==2.2.6 python -B -u"

run_with_retry() {
  attempt=1
  while [ "$attempt" -le 30 ]; do
    if caffeinate -i "$@"; then
      return 0
    fi
    echo "  [warn] Command exited non-zero (attempt $attempt/30); cooling GPU 10s before auto-resume..."
    sleep 10
    attempt=$((attempt + 1))
  done
  return 1
}

echo "=== [1/4] Stage 1: GeoField-H-83M v4 WSD Pretraining (200M tokens, resumable!) ==="
run_with_retry $UV_RUN -m geofield_mlx.train_v4 \
  --mode pretrain --name geofield_v4_83m --resume \
  --d-model 896 --n-core 4 --loop-k 3 --heads 14 --d-key 8 --d-ff 2560 \
  --swa-every 4 --swa-window 256 --rot-deadzone 0.05 --mtp-k 4 \
  --seq-len 512 --batch-size 8 --grad-acc 4 \
  --steps 12200 --lr 5e-4 --log-every 250 --save-every 250 --seed 42

echo "=== [2/4] Stage 2: Context-Extension Annealing (T=1024, 16.4M tokens) ==="
run_with_retry $UV_RUN -m geofield_mlx.train_v4 \
  --mode pretrain --name geofield_v4_83m_ctx1k --init-from geofield_v4_83m --resume \
  --seq-len 1024 --batch-size 4 --grad-acc 4 \
  --steps 1000 --lr 1.2e-4 --log-every 200 --save-every 250 --seed 43

echo "=== [3/4] Stage 3: SmolTalk Multi-Turn Chat SFT (1,500 steps, 83.4M infer params) ==="
run_with_retry $UV_RUN -m geofield_mlx.train_v4 \
  --mode sft --base-name geofield_v4_83m_ctx1k --name geofield_v4_83m_chat \
  --seq-len 512 --batch-size 8 --steps 1500 --lr 1.5e-4 --log-every 250 --seed 44

echo "=== [4/4] Stage 4: Official Zero-Shot LLM Eval Harness + GPU Streaming Speed ==="
caffeinate -i $UV_RUN -m geofield_mlx.eval_harness --model results/geofield_mlx/geofield_v4_83m_ctx1k --max-items 500
caffeinate -i $UV_RUN -m geofield_mlx.eval_harness --model results/geofield_mlx/geofield_v4_83m_chat --max-items 500
uv run --no-project -p 3.12 --with mlx --with sentencepiece==0.2.1 python -B -m geofield_mlx.chat \
  --model results/geofield_mlx/geofield_v4_83m_chat --bench 200

echo "=== GEOFIELD-H-83M v4 SCALE-UP COMPLETE! ==="
