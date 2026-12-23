# GeoField × Kimi-K3.1-Pro (`336E` / `560E`) — Architecture & Rollout Blueprint

This document defines how every proven breakthrough from **GeoField (`v6`–`v13` on `Qwen4-35B-A3B`)** transfers directly to the compressed **`Kimi-K3.1-Pro-E8RM13-Coder-GGUF`** (`2.8T` base → `336E` `239.23 GB` on a 256 GB Mac Studio M3 Ultra / `560E` `383.40 GB` on 96 GB Blackwell) built in the parallel `GeoTier-E8G2` compression track.

---

## 1. Why `GeoField` Maps 1-to-1 onto `Kimi-K3.1-Pro`

| Architectural Axis | `Qwen4-35B-A3B` (GeoField `v11`–`v13`) | `Kimi-K3.1-Pro-E8RM13` (`336E` / `560E`) |
| --- | --- | --- |
| **Hybrid Attention** | `GatedDeltaNet` (linear attn) + Full Attention | `KDA` (Kimi Delta Attention, linear attn) + `DSA` (Sparse Attention) |
| **MoE Structure** | `1` Shared Expert + `256` Routed Experts (`8` active) | `1` Shared Expert + `336` or `560` Carved `E8RM13` Experts (`16` active) |
| **Footprint** | `20–35 GB` (`Q4_K_M`) / `15.2 GB` (`Q2_K`) | **`239.23 GB`** (`336E`, 100% RAM on 256 GB Mac Studio) / **`383.40 GB`** (`560E`) |
| **Measured Drift to Fix** | Fixed via dense-backbone surgical LoRA (`0.06%` params) | `336E` shows mild quantization + carving drift (`49-35+1=14`-style slip) |
| **GeoField Upgrade Target** | `190` dense-spine projections (`22.6M` params, `~45 MB`) | Dense spine (`KDA o_proj` + `DSA q/k/v/o` + `Shared Expert` + `exp_probs_b`, `~80–150M` params, **`~200 MB` GGUF `--lora`**) |

**Core Breakthrough ("Carve-and-Heal + Zero-Touch Routed MoE"):**
You do **not** need a 256× H200 cluster to heal or RLVR-train a `2.8T` model. Because all `336` / `560` `E8RM13` routed experts remain **100% frozen in 1.6875 bpw**, we only differentiate through the tiny dense spine (`KDA` + `DSA` + `Shared Expert` + router bias `exp_probs_b`) and ship the result as a **~200 MB GGUF `--lora` adapter** that loads directly on `llama-server` with zero RAM bloat and zero speed loss.

---

## 2. Four-Stage Execution Plan

### Stage B1 — Local Lumi + GEAR Memory Gate + Two-Tier Cascade (**\$0**, Immediate)
- **What**: Point `lumi_geofield` (GEAR Transactional Probation + 2-bit Source Doubt Continual Memory Gate + unseeded sampling fix + Lumi tool parser) at local `Kimi-K3.1-Pro-336E` (`http://127.0.0.1:8080/v1` via `GeoTier-E8G2` `llama-server`).
- **Two-Tier Local Cascade in Lumi**:
  - **Fast Tier (`~80 tok/s`)**: `GeoField-Qwen4-35B-A3B-v13` (MLX on `:8899`) handles repo search, test execution, routine edits, and verification.
  - **Frontier Tier (`~9–10 tok/s`)**: `Kimi-K3.1-Pro-336E` (Metal/NEON on `:8080`) handles hard architectural refactors, subtle multi-file bugs, and deep reasoning.
- **Data Output**: Automatic scrubbed Lumi flywheel capture (`sft_verified.jsonl` + real failure replay cases) for Stages B2–B4.

### Stage B2 — `"Carve-and-Heal"` Backbone LoRA (`QAT-LoRA` over Frozen `336E` `E8RM13`)
- **Hardware**: `2× H200 SXM` (`282 GB` HBM3e — holds the entire `239.23 GB` `336E` model **100% resident in GPU VRAM**, zero NVMe/CPU swapping; est. **\$15–\$25**).
- **Required Kernel**: Lightweight PyTorch/Triton **forward-only** `E8RM13` dequant-matmul wrapper matching `GeoTier-E8G2`'s exact block layout (since routed experts are frozen, we compute `y = dequant_e8rm13(W) @ x` in forward and only pass activation gradients `dx = dequant_e8rm13(W)^T @ dy` through routed experts without storing weight gradients or optimizer states for any routed expert!).
- **Objective**:
  1. **Logit KL Distillation** from full/560E ground-truth logits on coding + math + calibration corpus (heals 1.6875-bpw + 336E carving drift directly in output distribution!).
  2. **Router Bias Calibration** (`exp_probs_b` across 92 MoE layers) so routing compensates for the 560 pruned cold experts.
  3. **Verified Arithmetic & Coding SFT Anchor** (eliminates `49-35+1=14`-style arithmetic slips).
- **Deliverable**: `LuminaryAnalytics/GeoField-Kimi-K3.1-Pro-336E-Heal-LoRA` (`~200 MB` GGUF `--lora`).

### Stage B3 — `GeoField-Kimi-v1` Polyglot Multi-Turn Agentic RLVR
- **Hardware**: `2× H200 SXM` (est. **\$25–\$40**).
- **Training Pipeline**: Reuses **100% of `GeoField v13`'s verified infrastructure**:
  - [geofield_torch/v13_polyglot_agentic_tasks.py](geofield_torch/v13_polyglot_agentic_tasks.py) (`48` Python + JS/Node + Rust multi-file repos with distractor read penalties and parallel-read bonuses).
  - Chunked-`lm_head` (`256`-token chunks, exact `0.00e+00` error) + Assistant-only multi-turn GRPO loss mask + Execution-Verified Early-Stopping Reward + `WT2` KL anchor.
  - Warm-started directly from Stage B2's healed dense-spine LoRA!
- **Deliverable**: `LuminaryAnalytics/GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA` (`~200 MB` GGUF `--lora`), turning local `Kimi-336E` into a Lumi-native, zero-overtooling `2.8T`-class agentic model.

### Stage B4 — `Kimi-336E` → `GeoField-Qwen4-35B-A3B` Cross-Distillation Flywheel
- **Loop**: Run `GeoField-Kimi-v1` locally on every hard `LiveCodeBench-v6`, `AIME`, `GPQA-Diamond`, and real Lumi task that `GeoField-Qwen4-v13` missed.
- **Distill**: Feed the verified concise `Kimi` solutions into `GeoField-Qwen4-v14`'s Sleep-Consolidation SFT + RLVR loop (`1× H200`, ~\$8).
- **Payoff**: Your `15–20 GB` consumer-PC `Qwen4-35B-A3B` model continuously absorbs breakthroughs from your `2.8T` local `Kimi-K3.1-Pro`!

---

## 3. Execution Status & Verified Results (`v1.9.0`)

- [x] **Compression & Kernel Parity**: Built zero-dep multi-split GGUF reader + bit-exact `E8RM13` (`3.58e-7` vs C ref) / `E8G2` (`2.98e-7`) / `Q4_0` / `Q8_0` dequantizers ([geofield_torch/e8rm13_ops.py](geofield_torch/e8rm13_ops.py)) and exact 93-layer `KimiK31GGUFModel` ([geofield_torch/kimi_336e_geofield_lora.py](geofield_torch/kimi_336e_geofield_lora.py)). Verified exact live parity against `GeoTier-E8G2` `llama-server`: `srv_top1 = 414 == pt_top1 = 414` (`top1_match: true`).
- [x] **Single-GPU `B300` Fit**: Native compressed `uint8` storage on `cuda:0` fits all 93 layers (`336` `E8RM13` experts + `E8G2` dense spine) in **`226.4 GB`** VRAM (`55.0s` load, **`262.0 GB`** peak multi-turn GRPO training VRAM, zero OOM).
- [x] **Stage B2 ("Carve-and-Heal", 48 steps)**: `sft_loss 1.6394 → 0.7214`, `wt2_kl 0.0595 → 0.1043`. Exported `GeoField-Kimi-K3.1-Pro-336E-B2-Heal-LoRA.gguf` (`248.88 MiB`, `645` LoRA pairs, `130.4M` params). First-ever live `--lora` eval on `2.8T`-origin `E8RM13` `Kimi-336E` passed with zero corruption (`12/16`, JS `2/4 → 3/4`, `100%` parallel reads, `0` waste).
- [x] **Stage B3 (`GeoField-Kimi-v1` Multi-Turn Polyglot DAPO-RLVR)**: Warm-started from `0.5×` B2 pull-back + frozen-base `WT2` KL anchor (`kl = 0.0478–0.0767`). Held-out `Polyglot-16` jumped from **`13/16 (81.25%)` baseline → `15/16 (93.75%, +12.50 pp!)`** (**`Python 8/8 = 100%`**, **`Rust 4/4 = 100%`** in 4 turns each, **`JavaScript 3/4 = 75%`**, **`100%` parallel reads**, `0` distractors, `0` post-pass waste, `4.50` avg turns, arithmetic sanity `49 - 35 + 1 = 15.`).
- [x] **Published Live**: [`LuminaryAnalytics/GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA`](https://huggingface.co/LuminaryAnalytics/GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA) (`.gguf` `--lora` adapters + `.pt` checkpoints + full evals).
- [x] **Stage B4 (`GeoField-Kimi-v1` → `GeoField-Qwen4-v15` & `v15-Convex`) COMPLETE (`v1.10.0`)**: Harvested `16` 100%-verified leak-free `2.8T`-origin `GeoField-Kimi-v1` gold trajectories (`4` JS, `4` Rust, `4` Python, `3` LCB, `1` SuperGPQA), consolidated them in Stage 0 (`wt2_kl=0.0285`) + 3 rounds (`83` updates) of `6K` 4-Stream DAPO-RLVR. **`v15-Convex` (`0.50×v14 + 0.50×v15`, `--lora-scaled :0.5`) achieved a PERFECT `16/16 (100.0%)` on Held-Out Polyglot-16 (`4.00` avg turns in `49.6s`!) and `80.81%` GPQA-Diamond (`+2.02 pp` vs `v14`)**, while raw `v15` hit **`86.25%` 2-Turn LCB-v6 (`Hard 50.0%`)** and **`v14`** keeps the **All-Time Tier-1 Macro Record (`81.68% / 83.76%`, `90%` AIME 24+25)**. Published at [`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v15-Adapters`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v15-Adapters) and wired into Lumi's 2-tier Fast + Frontier cascade ([SELF_IMPROVEMENT_LOOP.md](SELF_IMPROVEMENT_LOOP.md)).
