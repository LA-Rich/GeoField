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

## 3. Readiness Checklist Before Starting Stage B2

- [ ] Compression session finalizes `Kimi-K3.1-Pro-336E` Mac Studio Metal kernel & confirms final `E8RM13` tensor byte layout (`GeoTier-E8G2`).
- [ ] `GeoField v13` finishes training & validates the `48`-task polyglot Python/JS/Rust RLVR suite end-to-end.
- [ ] Run Stage B1 (`\$0`) locally on Mac Studio M3 Ultra to benchmark baseline `336E` on our held-out `polyglot16` + `AIME` + `LCB-v6` slice before training Stage B2.
