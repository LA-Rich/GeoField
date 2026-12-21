# GeoField Public Evaluation Summary (`v13` Unified Tier-1 + Polyglot Agentic Flagship)

**Date:** December 21, 2026  
**Latest Release:** `GeoField v13` (`v1.7.0` — Flagship Unified Tier-1) + `GeoField v12` (`v1.6.0` — Peak GPQA) + `GeoField v11` (`v1.5.0` — Peak Single-Shot LCB-v6) + `GeoField v7` Native `llama.cpp` 1M-Context & Continual Memory (`v1.2.0`)  
**Published Repositories:**
- **v13 GGUF Models (`80.87%` All-Time Tier-1 Macro Record, `83.33%` AIME 24+25 & 2025 Record, `215.4 tok/s`, Vision + MTP):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v13-GGUF
- **v13 LoRA Adapters (`190` targets incl. `30` GatedDeltaNet `ssm_out`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v13-Adapters
- **v12 GGUF Models (`81.31%` Peak GPQA-Diamond):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v12-GGUF
- **v11 GGUF Models (`81.25%` Peak Single-Shot LiveCodeBench-v6 / `Hard 50.0%`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF
- **GitHub Source, `llama.cpp` Patch, Benchmarks & `GeoField × Kimi` Roadmap (`v1.7.0`):** https://github.com/LA-Rich/GeoField

---

## Executive Positioning

**GeoField v13** is the first **single 24 GB consumer-GPU model (`Q4_K_M`, `3B` active parameters/token, zero harness on Pass@1)** in the GeoField line to break **`80.87%` macro average across all three Tier-1 reasoning & coding pillars simultaneously**, setting all-time records on **AIME 2025 (`83.33%`)**, **AIME 24+25 Combined (`83.33%`)**, **Non-Thinking LiveCodeBench-v6 (`63.75%`)**, and **`Q4_K_M` decode speed (`215.4 tok/s`)** while achieving **100% clean stopping (`0` post-pass tool calls, `0` distractor reads, `81.2%` parallel reads)** on passing polyglot Python/JS/Rust multi-file repos:

| Official Tier-1 Benchmark (`16K` Thinking, `temp=0.0`) | **`GeoField-v13 Q4_K_M`** *(Flagship, 3B Active)* | `GeoField-v12 Q4_K_M` | `GeoField-v11 Q4_K_M` | DeepSeek-R1 `671B` *(Cluster)* | `o3-mini (high)` / `o1` *(Cloud API)* |
|---|---:|---:|---:|---:|---:|
| **AIME 2025 (30)** | **`25/30 (83.33%)`** *(**ALL-TIME RECORD!**)* | `22/30 (73.33%)` | `21/30 (70.00%)` | `70.0%` | — |
| **AIME 2024 (30)** | **`25/30 (83.33%)`** | `27/30 (90.00%)` | `27/30 (90.00%)` | `79.8%` | `87.3%` (`o3-mini`) / `83.3%` (`o1`) |
| **AIME 24+25 Combined (60)** | **`50/60 (83.33%)`** *(**ALL-TIME RECORD!**)* | `49/60 (81.67%)` | `48/60 (80.00%)` | `~74.9%` | — |
| **LiveCodeBench-v6 (80) Pass@1 / 2-Turn** | **`80.00% / 85.00%`** *(Med `80% / 88%` record!)* | `73.75% / 82.50%` | **`81.25% / 87.50%`** | `~65.9%` | `~74%` (`o3-mini high`) |
| **GPQA-Diamond (198 PhD Science)** | **`157/198 (79.29%)`** | **`161/198 (81.31%)`** | `154/198 (77.78%)` | `71.5%` | `79.7%` (`o3-mini`) / `75.7%` (`o1`) |
| **Tier-1 Macro Avg (`AIME-60` + `GPQA` + `LCB-P1`)** | **`80.87%`** *(**ALL-TIME OVERALL RECORD!**)* | `78.91%` | `79.68%` | `~70.8%` | — |
| **Held-Out Polyglot-16 (Python + JS + Rust)** | **`11/16` pass & clean-stop (`81.2%` par reads, `0` waste)** | — | — | — | — |

---

## Consumer Hardware Speed, Multimodal, 1M-Context & GEAR Continual Memory Stack

| Capability | Verified Result | Hardware Requirement |
|---|---|---|
| **Fast Non-Thinking `v13 Q4_K_M` + Vision + MTP (`32.5 GiB`)** | **`215.4 tok/s`** (`221.3` peak) · **`3/3 (100%)` Vision @ `259–267 tok/s`** · **`GSM8K 96.0%`** · **`HumanEval 93.90%`** · **`Non-Think LCB-v6 63.75%` record!** | Single **24 GB GPU** (RTX 4090 / 5090) |
| **16 GB GPU `v13 Q2_K` (`Dense-Backbone Q8_0` + MTP, `25.2 GiB`)** | **`187.0 tok/s` peak** · **`GSM8K 98.0%`** *(ties all-time record!)* · **`LCB-v6 57.50%`** (`Easy 90.7%`) | Single **16 GB GPU** (RTX 4060 Ti / 4080 / 5080) |
| **1M-Token Context (`GeoField v7` `llama.cpp` patch)** | **`1,048,576`-token context** in **`21.76 GB` flat VRAM** (`92.5%` RULER-MK16 across 16K–256K; Stock OOMs at 128K+) | Single **24 GB GPU** |
| **GEAR-Hardened Continual Memory (`--geofield-memory`)** | **`32/32 (100.0%)`** adversarial retention under stale/opposing source attacks (`25% → 100%` via 2-bit doubt veto + probation) · `0` false triggers | Included (`40 KB` JSON) |
