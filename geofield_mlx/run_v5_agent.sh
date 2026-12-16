#!/bin/sh
# Resumable End-to-End Local M3 Ultra Pipeline ($0) for 100% From-Scratch GeoField v5:
#   Looped K=3 + 12-Expert Sparse GeoField-MoE (top-2 active) + Engram Static Fact Memory
#   + Surprise-Gated Exact-O(d) Householder-Delta + MTP-4 + 3D Batched MuonAdamW
#   + Multi-Field/Code/Tools Curriculum + Live Execution-Verified RLVR Self-Play (GRPO)!
set -eu
cd "$(dirname "$0")/.."

UV_RUN='uv run --no-project -p 3.12 --with mlx --with numpy --with sentencepiece==0.2.1 --with "tokenizers<1.0" --with datasets python -B -u'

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

echo "=== [1/5] Building Multi-Field + Coding + Tool-Use Dataset ==="
eval $UV_RUN -m geofield_mlx.data_v5

echo "=== [2/5] Stage 1: From-Scratch GeoField-v5-120M-MoE Pretraining (resumable!) ==="
run_with_retry uv run --no-project -p 3.12 --with mlx --with numpy --with sentencepiece==0.2.1 --with "tokenizers<1.0" --with datasets python -B -u -m geofield_mlx.train_v5 \
  --mode pretrain --name geofield_v5_120m_moe --resume \
  --d-model 640 --heads 10 --d-key 8 --d-ff 1536 --n-core 4 --loop-k 3 \
  --swa-every 4 --swa-window 256 --mtp-k 4 \
  --n-experts 12 --moe-top-k 2 --d-shared 512 --d-expert 512 \
  --use-engram --engram-buckets 65536 --engram-dim 64 \
  --seq-len 512 --batch-size 8 --grad-acc 4 \
  --steps 2000 --lr 6e-4 --log-every 200 --save-every 250 --seed 42

echo "=== [3/5] Stage 2: Cold-Start Coding & Live Tool-Use SFT (450 steps) ==="
run_with_retry uv run --no-project -p 3.12 --with mlx --with numpy --with sentencepiece==0.2.1 --with "tokenizers<1.0" --with datasets python -B -u -m geofield_mlx.train_v5 \
  --mode sft --base-name geofield_v5_120m_moe --name geofield_v5_120m_sft \
  --seq-len 384 --batch-size 8 --steps 450 --lr 5.5e-5 --log-every 75 --seed 43

echo "=== [4/5] Stage 3: Live Execution-Verified Binary-GRPO RLVR Self-Play ==="
run_with_retry uv run --no-project -p 3.12 --with mlx --with numpy --with sentencepiece==0.2.1 --with "tokenizers<1.0" --with datasets python -B -u -m geofield_mlx.train_v5 \
  --mode rlvr --base-name geofield_v5_120m_sft --name geofield_v5_120m_rlvr \
  --steps 80 --group-size 8 --temp 0.85 --lr 2.0e-5 --log-every 10 --seed 44

echo "=== [5/5] Stage 4: Official Zero-Shot LLM Eval Harness ==="
caffeinate -i uv run --no-project -p 3.12 --with mlx --with numpy --with sentencepiece==0.2.1 --with "tokenizers<1.0" --with datasets python -B -u -m geofield_mlx.eval_harness --model results/geofield_mlx/geofield_v5_120m_rlvr --max-items 500
echo "=== GEOFIELD v5 MULTI-FIELD CODING & TOOL AGENT COMPLETE! ==="
