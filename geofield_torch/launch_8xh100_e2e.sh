#!/bin/sh
# Turnkey 8x H100 End-to-End Pipeline: From-Scratch Pretrain -> Context Anneal -> Reasoning Distill -> Eval
#
# Quickstart on an 8x H100 SXM5 node (RunPod / Lambda / Vast.ai):
#
#   # Option A — 760M (716M params, 15B tokens, ~$90-$110 total, ~4.5 hrs, $0 OpenThoughts+SmolTalk traces):
#   PRESET=760m TOKENS=15000000000 ./geofield_torch/launch_8xh100_e2e.sh
#
#   # Option B — 1.5B (1.46B params, 30B tokens, ~$250-$280 total, ~11.5 hrs, $0 OpenThoughts+SmolTalk traces):
#   PRESET=1.5b TOKENS=30000000000 GRAD_CKPT=1 LR=3e-4 ./geofield_torch/launch_8xh100_e2e.sh
#
#   # Option C — Add Kimi K3.1 Pro (or OpenRouter) reasoning traces on top!
#   export OPENAI_API_KEY="sk-..."
#   TRACE_API_BASE="https://api.moonshot.ai/v1" TRACE_MODEL="kimi-k3.1-pro" TRACE_API_PROMPTS=20000 \
#     PRESET=1.5b TOKENS=30000000000 GRAD_CKPT=1 LR=3e-4 ./geofield_torch/launch_8xh100_e2e.sh
set -eu
cd "$(dirname "$0")/.."

PRESET="${PRESET:-760m}"
GPUS="${GPUS:-8}"
TOKENS="${TOKENS:-15000000000}"
ANNEAL_TOKENS="${ANNEAL_TOKENS:-1000000000}"
MIX="${MIX:-smollm}"
WORKERS="${WORKERS:-16}"
SEQ_LEN="${SEQ_LEN:-2048}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-4}"
LR="${LR:-3.5e-4}"
GRAD_CKPT="${GRAD_CKPT:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-}"

# Trace distillation settings
BOOTSTRAP_REASONING="${BOOTSTRAP_REASONING:-40000}"
BOOTSTRAP_CHAT="${BOOTSTRAP_CHAT:-40000}"
TRACE_API_BASE="${TRACE_API_BASE:-https://api.moonshot.ai/v1}"
TRACE_MODEL="${TRACE_MODEL:-kimi-k3.1-pro}"
TRACE_API_PROMPTS="${TRACE_API_PROMPTS:-0}"

DATA_DIR="data/geofield_torch/${MIX}_${TOKENS}"
BASE_DIR="results/geofield_torch/geofield_${PRESET}_base"
CTX4K_DIR="results/geofield_torch/geofield_${PRESET}_ctx4k"
REASONER_DIR="results/geofield_torch/geofield_${PRESET}_reasoner"
TRACES_HF="data/geofield_torch/traces_open.jsonl"
TRACES_API="data/geofield_torch/traces_api.jsonl"

CKPT_FLAG=""
if [ "$GRAD_CKPT" = "1" ]; then CKPT_FLAG="--grad-checkpoint"; fi
WANDB_FLAG=""
if [ -n "$WANDB_PROJECT" ]; then WANDB_FLAG="--wandb-project $WANDB_PROJECT"; fi

echo "========================================================================"
echo "  GeoField-H ${PRESET} — 8x H100 End-to-End Pretrain -> Reasoning Distill"
echo "========================================================================"

echo "=== [Stage 0/6] Verifying Fused Triton CUDA Kernel & Model Parity ==="
python3 -m unittest -v geofield_torch.test_geofield_torch

echo "=== [Stage 1/6] Building Sharded uint16 Corpus ($TOKENS tokens, mix=$MIX, workers=$WORKERS) ==="
if [ ! -f "$DATA_DIR/meta.json" ]; then
  python3 -m geofield_torch.data \
    --out-dir "$DATA_DIR" --mix "$MIX" \
    --total-tokens "$TOKENS" --shard-tokens 100000000 --workers "$WORKERS"
fi

TOKS_PER_STEP=$((BATCH_SIZE * GRAD_ACC * SEQ_LEN * GPUS))
PRETRAIN_STEPS=$((TOKENS / TOKS_PER_STEP))
echo "=== [Stage 2/6] From-Scratch Pretraining ($PRESET, $PRETRAIN_STEPS steps @ $TOKS_PER_STEP tok/step) ==="
torchrun --standalone --nproc_per_node="$GPUS" -m geofield_torch.train \
  --preset "$PRESET" --arch geofield --resume $CKPT_FLAG $WANDB_FLAG \
  --data-dir "$DATA_DIR" --out-dir "$BASE_DIR" \
  --seq-len "$SEQ_LEN" --batch-size "$BATCH_SIZE" --grad-acc "$GRAD_ACC" \
  --steps "$PRETRAIN_STEPS" --lr "$LR" --log-every 25 --eval-every 500 --save-every 1000

ANNEAL_BS=$((BATCH_SIZE / 2))
if [ "$ANNEAL_BS" -lt 1 ]; then ANNEAL_BS=1; fi
ANNEAL_TPS=$((ANNEAL_BS * GRAD_ACC * 4096 * GPUS))
ANNEAL_STEPS=$((ANNEAL_TOKENS / ANNEAL_TPS))
if [ "$ANNEAL_STEPS" -lt 100 ]; then ANNEAL_STEPS=100; fi
echo "=== [Stage 3/6] Context-Extension Annealing (T=2048 -> 4096, $ANNEAL_STEPS steps) ==="
torchrun --standalone --nproc_per_node="$GPUS" -m geofield_torch.train \
  --preset "$PRESET" --arch geofield --init-from "$BASE_DIR" --resume $CKPT_FLAG $WANDB_FLAG \
  --data-dir "$DATA_DIR" --out-dir "$CTX4K_DIR" \
  --seq-len 4096 --batch-size "$ANNEAL_BS" --grad-acc "$GRAD_ACC" \
  --steps "$ANNEAL_STEPS" --warmup 50 --lr 8e-5 --log-every 25 --eval-every 200 --save-every 500

echo "=== [Stage 4/6] Preparing Verified Reasoning & Coding Traces ==="
TRACE_LIST=""
if [ ! -f "$TRACES_HF" ]; then
  python3 -m geofield_torch.generate_traces \
    --bootstrap-hf --max-reasoning "$BOOTSTRAP_REASONING" --max-chat "$BOOTSTRAP_CHAT" \
    --out "$TRACES_HF"
fi
TRACE_LIST="$TRACES_HF"

if [ "$TRACE_API_PROMPTS" -gt 0 ] && [ -n "${OPENAI_API_KEY:-}" ]; then
  echo "  Collecting $TRACE_API_PROMPTS verified traces from $TRACE_MODEL ($TRACE_API_BASE)..."
  python3 -m geofield_torch.generate_traces \
    --base-url "$TRACE_API_BASE" --model "$TRACE_MODEL" \
    --source gsm8k,mbpp,smoltalk --max-prompts "$TRACE_API_PROMPTS" \
    --concurrency 24 --out "$TRACES_API"
  TRACE_LIST="${TRACE_LIST},${TRACES_API}"
fi

echo "=== [Stage 5/6] Multi-GPU Reasoning-Trace SFT Distillation -> $REASONER_DIR ==="
torchrun --standalone --nproc_per_node="$GPUS" -m geofield_torch.sft_distill \
  --base-ckpt "$CTX4K_DIR" --traces "$TRACE_LIST" --out-dir "$REASONER_DIR" \
  --seq-len 2048 --batch-size 4 --grad-acc 2 --epochs 2.0 --lr 4e-5 \
  --grad-checkpoint --log-every 20 --save-every 250

echo "=== [Stage 6/6] Official Zero-Shot Benchmark (Base vs Reasoner) ==="
python3 -m geofield_torch.eval_torch --model "$CTX4K_DIR" --max-items 500 --lengths 512,1024,2048,4096,8192
python3 -m geofield_torch.eval_torch --model "$REASONER_DIR" --max-items 500 --lengths 512,1024,2048,4096,8192

echo "========================================================================"
echo "  ALL STAGES COMPLETE! Final model: $REASONER_DIR"
echo "  Chat now: python3 -m geofield_torch.chat --model $REASONER_DIR --interactive"
echo "========================================================================"
