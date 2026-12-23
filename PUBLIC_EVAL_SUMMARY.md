# GeoField Public Evaluation Summary (`v14` 90% AIME + `GeoField × Kimi-336E v1` 93.75% Polyglot Flagship)

**Date:** December 22, 2026  
**Latest Releases:** `GeoField × Kimi-K3.1-Pro-336E v1` (`v1.9.0` — First Single-GPU Frozen-`E8RM13` RLVR LoRA for `2.8T`-Origin `Kimi-336E`, `93.75%` Polyglot-16) + `GeoField v14` (`v1.8.0` — Flagship 3B-Active Unified Tier-1 & Polyglot Agentic) + `GeoField v13` (`v1.7.0`) + `GeoField v12` (`v1.6.0` — Peak GPQA) + `GeoField v11` (`v1.5.0` — Peak Single-Shot LCB-v6)  
**Published Repositories:**
- **NEW (`v1.10.0`) `GeoField-v15` & `v15-Convex` Adapters (`16/16 = 100.0%` PERFECT Polyglot-16 in `4.00` avg turns, `80.81%` GPQA-Diamond, `86.25%` 2-Turn LCB-v6 / `Hard 50%`, `90.5 MB` `--lora-scaled` GGUF over `v14`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v15-Adapters
- **NEW (`v1.9.0`) `GeoField-Kimi-v1` `249 MiB` `llama-server --lora` GGUF (`15/16 = 93.75%` Polyglot-16, `+12.50 pp` vs `2.8T`-Origin Baseline, `8/8` Python, `4/4` Rust, `3/4` JS):** https://huggingface.co/LuminaryAnalytics/GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA
- **v14 GGUF Models (`81.68%` All-Time Tier-1 Macro Record, `90.00%` AIME 24 & 25 Record, `93.75%` Polyglot-16, `243.1 tok/s`, Vision + MTP):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v14-GGUF
- **v14 LoRA Adapters (`190` targets incl. `30` GatedDeltaNet `ssm_out`, `22.6M` params):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v14-Adapters
- **v13 GGUF Models (`80.87%` Tier-1 Macro, `80.00% / 85.00%` LCB-v6):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v13-GGUF
- **v12 GGUF Models (`81.31%` Peak GPQA-Diamond):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v12-GGUF
- **v11 GGUF Models (`81.25%` Peak Single-Shot LiveCodeBench-v6 / `Hard 50.0%`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF
- **GitHub Source, Self-Improvement Flywheel, `llama.cpp` Patch, Frozen-`E8RM13` Engine & Benchmarks (`v1.10.0`):** https://github.com/LA-Rich/GeoField

---

## Executive Positioning

**GeoField v14** is the first **single 24 GB consumer-GPU model (`Q4_K_M`, `3B` active parameters/token, zero harness on Pass@1)** in the GeoField line to hit **`90.00%` on BOTH AIME 2024 and AIME 2025 (`54/60`)**, **`81.68%` Tier-1 Macro Avg (`83.76%` with 2-Turn LCB)**, and **`93.75% (15/16)` on Held-Out Polyglot-16** (Python `7/8`, JS/Node `4/4`, Rust `4/4`, `0` distractors, `87.5%` parallel reads) — while delivering **`243.1 tok/s` (`253.5` peak)** and **`99.0%` GSM8K** across both `Q4_K_M` and `Q2_K`:

| Official Tier-1 Benchmark (`16K` Thinking, `temp=0.0`) | **`GeoField-v14 Q4_K_M`** *(Flagship, 3B Active)* | `GeoField-v13 Q4_K_M` | `GeoField-v12 Q4_K_M` | `GeoField-v11 Q4_K_M` | DeepSeek-R1 `671B` *(Cluster)* | `o3-mini (high)` / `o1` *(Cloud API)* |
|---|---:|---:|---:|---:|---:|---:|
| **AIME 2024 (30)** | **`27/30 (90.00%)`** *(trunc `2`, **RECORD**)* | `25/30 (83.33%)` | `27/30 (90.00%)` | `27/30 (90.00%)` | `79.8%` | `87.3%` (`o3-mini`) / `83.3%` (`o1`) |
| **AIME 2025 (30)** | **`27/30 (90.00%)`** *(trunc `2`, **RECORD!**)* | `25/30 (83.33%)` | `22/30 (73.33%)` | `21/30 (70.00%)` | `70.0%` | — |
| **AIME 24+25 Combined (60)** | **`54/60 (90.00%)`** *(**ALL-TIME RECORD!**)* | `50/60 (83.33%)` | `49/60 (81.67%)` | `48/60 (80.00%)` | `~74.9%` | — |
| **GPQA-Diamond (198 PhD Science)** | **`156/198 (78.79%)`** *(trunc `29`)* | `157/198 (79.29%)` | **`161/198 (81.31%)`** | `154/198 (77.78%)` | `71.5%` | `79.7%` (`o3-mini`) / `75.7%` (`o1`) |
| **LiveCodeBench-v6 (80) Pass@1 / 2-Turn** | **`76.25% / 82.50%`** *(Easy `100%`, **Hard `41.7%` 2T**)* | `80.00% / 85.00%` | `73.75% / 82.50%` | **`81.25% / 87.50%`** | `~65.9%` | `~74%` (`o3-mini high`) |
| **Tier-1 Macro Avg (`AIME-60` + `GPQA` + `LCB-P1`)** | **`81.68%`** *(**ALL-TIME RECORD!**)* | `80.87%` | `78.91%` | `79.68%` | `~70.8%` | — |
| **Tier-1 Macro Avg (with 2-Turn LCB)** | **`83.76%`** *(**ALL-TIME RECORD!**)* | `82.54%` | `81.83%` | `81.76%` | — | — |
| **Held-Out Polyglot-16 (Python + JS + Rust)** | **`15/16 (93.75%)`** *(**JS 4/4, RS 4/4, Py 7/8, `0` waste!**)* | `11/16 (68.75%)` | — | — | — | — |

---

## Consumer Hardware Speed, Multimodal, 1M-Context & GEAR Continual Memory Stack

| Capability | Verified Result | Hardware Requirement |
|---|---|---|
| **Fast Non-Thinking `v14 Q4_K_M` + Vision + MTP (`32.5 GiB`)** | **`243.1 tok/s`** (`253.5` peak!) · **`3/3 (100%)` Vision @ `226–271 tok/s`** · **`GSM8K 99.0%` RECORD!** · **`HumanEval 93.29%`** · **`HardAlgo 62.50%`** | Single **24 GB GPU** (RTX 4090 / 5090) |
| **16 GB GPU `v14 Q2_K` (`Dense-Backbone Q8_0` + MTP, `24.6 GiB`)** | **`184.9 tok/s`** (`186.2` peak) · **`3/3 (100%)` Vision @ `166–266 tok/s`** · **`GSM8K 99.0%` RECORD!** · **`HumanEval 88.41%`** · **`LCB-v6 56.25%`** | Single **16 GB GPU** (RTX 4060 Ti / 4080 / 5080) |
| **1M-Token Context (`GeoField v7` `llama.cpp` patch)** | **`1,048,576`-token context** in **`21.76 GB` flat VRAM** (`92.5%` RULER-MK16 across 16K–256K; Stock OOMs at 128K+) | Single **24 GB GPU** |
| **GEAR-Hardened Continual Memory (`--geofield-memory`)** | **`32/32 (100.0%)`** adversarial retention under stale/opposing source attacks (`25% → 100%` via 2-bit doubt veto + probation) · `0` false triggers | Included (`40 KB` JSON) |
