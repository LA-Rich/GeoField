#!/bin/sh
# One-command NVIDIA H100 / A100 Cloud Pretraining Launcher for GeoField-H (Track B)
#
# Usage examples on a rented cloud box (RunPod / Lambda / Vast.ai):
#   1) 1x H100 — 350M preset on 7B FineWeb-Edu tokens (~$20, ~7 hours):
#        PRESET=350m TOKENS=7000000000 GPUS=1 ./geofield_torch/launch_h100.sh
#   2) 8x H100 — 760M preset on 15B FineWeb-Edu tokens (~$90, ~4 hours):
#        PRESET=760m TOKENS=15000000000 GPUS=8 ./geofield_torch/launch_h100.sh
#   3) 8x H100 — 1.5B preset on 30B FineWeb-Edu tokens (~$250, ~11 hours):
#        PRESET=1.5b TOKENS=30000000000 GPUS=8 GRAD_CKPT=1 ./geofield_torch/launch_h100.sh
set -eu
cd "$(dirname "$0")/.."

PRESET="${PRESET:-350m}"
ARCH="${ARCH:-geofield}"
TOKENS="${TOKENS:-7000000000}"
GPUS="${GPUS:-1}"
SEQ_LEN="${SEQ_LEN:-2048}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACC="${GRAD_ACC:-4}"
LR="${LR:-4e-4}"
GRAD_CKPT="${GRAD_CKPT:-0}"
DATA_DIR="${DATA_DIR:-data/geofield_torch/fineweb}"
OUT_DIR="${OUT_DIR:-results/geofield_torch/${ARCH}_${PRESET}}"

echo "=== [1/3] Verifying PyTorch + Fused Triton CUDA Kernel Parity ==="
python3 -m unittest -v geofield_torch.test_geofield_torch

echo "=== [2/3] Ensuring FineWeb-Edu uint16 Shards Exist ($TOKENS tokens -> $DATA_DIR) ==="
if [ ! -f "$DATA_DIR/meta.json" ]; then
  python3 -m geofield_torch.data \
    --out-dir "$DATA_DIR" \
    --dataset HuggingFaceFW/fineweb-edu \
    --subset sample-100BT \
    --total-tokens "$TOKENS" \
    --shard-tokens 100000000
fi

# Compute exact step count for target token budget
TOKS_PER_STEP=$((BATCH_SIZE * GRAD_ACC * SEQ_LEN * GPUS))
STEPS=$((TOKENS / TOKS_PER_STEP))
CKPT_FLAG=""
if [ "$GRAD_CKPT" = "1" ]; then
  CKPT_FLAG="--grad-checkpoint"
fi

echo "=== [3/3] Launching From-Scratch Pretraining: $ARCH-$PRESET ($STEPS steps, $TOKS_PER_STEP tok/step, $GPUS GPU(s)) ==="
if [ "$GPUS" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$GPUS" -m geofield_torch.train \
    --preset "$PRESET" --arch "$ARCH" --resume $CKPT_FLAG \
    --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" \
    --seq-len "$SEQ_LEN" --batch-size "$BATCH_SIZE" --grad-acc "$GRAD_ACC" \
    --steps "$STEPS" --lr "$LR" --log-every 25 --eval-every 500 --save-every 1000
else
  python3 -m geofield_torch.train \
    --preset "$PRESET" --arch "$ARCH" --resume $CKPT_FLAG \
    --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" \
    --seq-len "$SEQ_LEN" --batch-size "$BATCH_SIZE" --grad-acc "$GRAD_ACC" \
    --steps "$STEPS" --lr "$LR" --log-every 25 --eval-every 500 --save-every 1000
fi
