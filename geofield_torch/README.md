# GeoField-Torch (Track B): Turnkey 8× H100 Pretrain → Reasoning Distill Stack

Complete PyTorch + **Fused Triton CUDA** package for training **GeoField-H v3** (Exact-$O(d)$ paired Householder-Delta with zero-drift rotation deadzone + 1-in-4 constant-memory Sliding-Window Attention with Q/K RMSNorm) **from scratch** on NVIDIA H100 / B200 / A100 GPUs, followed by **black-box reasoning-trace distillation** (from `Kimi K3.1 Pro`, `Qwen4`, or \$0 open `OpenThoughts` + `SmolTalk` traces) and full standardized evaluation.

---

## Scaling Presets & 8× H100 Cloud Budget Guide

| Preset | Exact Params | Layers × Width | Constant $O(1)$ State (`W=512`) | Recommended Tokens | Hardware | Est. Wall Time | Est. Cloud Cost |
|---|---:|---|---:|---:|---|---:|---:|
| `125m` | 118.61M | `12L × 768` | **5.19 MB** | 2.5B | 1× H100 | ~1.5 hr | ~\$4 |
| `350m` | 342.00M | `24L × 1024` | **13.85 MB** | 7B–15B | 1× H100 | ~7–14 hr | ~\$20–\$40 |
| `760m` | 716.34M | `24L × 1536` | **20.77 MB** | **15B–20B** | **8× H100** | **~4.5–6 hr** | **~\$90–\$130** |
| `1.5b` | 1,457.49M | `28L × 2048` | **32.31 MB** | **30B–50B** | **8× H100** | **~11–18 hr** | **~\$250–\$400** |

*(Constant $O(1)$ state stays fixed even at **1,000,000+ tokens** — vs **~229 GB** KV cache for a dense 1.5B Transformer at 1M context!)*

---

## Step-by-Step 8× H100 Cloud Runbook (RunPod / Lambda / Vast.ai)

### 1. Rent & Setup the Box
- Rent an **8× H100 SXM5 80GB** instance with **≥ 250 GB NVMe disk** (PyTorch 2.4+ CUDA 12 image).
- Clone this repo and install requirements:
  ```bash
  pip install -r geofield_torch/requirements.txt
  ```

### 2. Launch the Complete End-to-End Pipeline (One Command!)
The master script [launch_8xh100_e2e.sh](launch_8xh100_e2e.sh) automatically runs all 6 stages:
1. **Triton CUDA parity check** (verifies fused Triton forward & all 6 backward gradients `< 1e-4` vs float32 reference).
2. **16-core multiprocess dataset sharding** (`75% FineWeb-Edu + 25% Cosmopedia-v2`, ~8 min for 30B tokens!).
3. **8× H100 DDP WSD Pretraining** (`T=2048`, `bf16` AMP, fused `AdamW`, resumable checkpoints).
4. **Context-Extension Annealing** (`T=2048 → 4096` for 1B tokens).
5. **Verified Reasoning-Trace Collection + Multi-GPU Reasoning SFT Distill** (`<think>...</think>` native special tokens inside `vocab=50,304`, assistant-only loss masking).
6. **Full Standardized Benchmark** (WikiText-2 `T=512..8192` 8× extrapolation, `HellaSwag`, `PIQA`, `ARC-Easy`, `ARC-Challenge`, `LAMBADA`, and `O(1)` streaming `tok/s`).

```bash
# Option A: 760M Flagship (~15B tokens, ~$95-$110, ~4.5 hrs, $0 OpenThoughts+SmolTalk traces)
PRESET=760m TOKENS=15000000000 ./geofield_torch/launch_8xh100_e2e.sh

# Option B: 1.5B Flagship (~30B tokens, ~$250-$280, ~11.5 hrs, $0 OpenThoughts+SmolTalk traces)
PRESET=1.5b TOKENS=30000000000 GRAD_CKPT=1 LR=3e-4 ./geofield_torch/launch_8xh100_e2e.sh

# Option C: 1.5B Flagship + Kimi K3.1 Pro (or OpenRouter) verified reasoning traces!
export OPENAI_API_KEY="sk-your-moonshot-or-openrouter-key"
TRACE_API_BASE="https://api.moonshot.ai/v1" \
TRACE_MODEL="kimi-k3.1-pro" \
TRACE_API_PROMPTS=20000 \
PRESET=1.5b TOKENS=30000000000 GRAD_CKPT=1 LR=3e-4 \
  ./geofield_torch/launch_8xh100_e2e.sh
```

*(Tip: Run inside `tmux new -s geofield` so your session survives SSH disconnects, and optionally pass `WANDB_PROJECT=geofield` for live browser loss curves!)*

### 3. Chat With Your Trained Model (on Cloud or Back on Your Mac!)
Download `results/geofield_torch/geofield_1.5b_reasoner/` (`~2.9 GB` in `bf16`) back to your Mac and run:
```bash
python3 -m geofield_torch.chat \
  --model results/geofield_torch/geofield_1.5b_reasoner --interactive
```

---

## Package File Map
- [kernels.py](kernels.py): Fused Triton CUDA forward/backward register kernel (FlashAttention-style `S_hist` recomputation) + exact PyTorch reference.
- [model.py](model.py): `GeoField-H` v3 (`125m`, `350m`, `760m`, `1.5b`) + matched `--arch transformer` RoPE baseline + exact $O(1)$ streaming `step()`.
- [tokenizer.py](tokenizer.py): Unified GPT-2 BPE + native special-token codec (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` in slots `50257..50260`).
- [data.py](data.py): 16-core multiprocess sharded `uint16` corpus builder (`smollm` / `fineweb`) + zero-copy DDP memmap loader.
- [train.py](train.py): Multi-GPU `torchrun` DDP WSD pretrainer with `--init-from` annealing, `--resume`, WikiText-2 eval, and `--wandb-project`.
- [generate_traces.py](generate_traces.py): Async cloud API reasoning-trace distiller (`Kimi K3.1 Pro`, `Qwen4`, OpenRouter) with math & Python AST verification + `$0` `--bootstrap-hf` mode.
- [sft_distill.py](sft_distill.py): Multi-GPU assistant-masked `<think>...</think>` reasoning-trace SFT distiller.
- [eval_torch.py](eval_torch.py): Standardized WikiText-2 (up to `T=8192`), `HellaSwag`, `PIQA`, `ARC-Easy/Challenge`, `LAMBADA`, and $O(1)$ streaming benchmark harness.
- [chat.py](chat.py): Multi-turn $O(1)$-memory streaming chat & reasoning CLI.
- [test_geofield_torch.py](test_geofield_torch.py): Automated test suite (gradcheck, streaming parity, presets, tokenizer/trace packing, checkpoint roundtrip, and automatic Triton CUDA parity).
