# GeoField Public Evaluation Summary (`v12` Tier-1 Reasoning + Agentic Stopping)

**Date:** December 21, 2026  
**Latest Release:** `GeoField v12` (`v1.6.0`) + `GeoField v11` (`v1.5.0`) + `GeoField v7` Native `llama.cpp` 1M-Context & Continual Memory (`v1.2.0`)  
**Published Repositories:**
- **v12 GGUF Models (`81.31%` GPQA-Diamond Record + Agentic Stopping + Vision + MTP):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v12-GGUF
- **v12 LoRA Adapters (`190` targets incl. `30` GatedDeltaNet `ssm_out`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v12-Adapters
- **v11 GGUF Models (`81.25%` Raw Pass@1 LiveCodeBench-v6 / `Hard 50.0%`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF
- **GitHub Source, `llama.cpp` Patch & Benchmarks (`v1.6.0`):** https://github.com/LA-Rich/GeoField

---

## Executive Positioning

**GeoField v12** pushes a **single 24 GB consumer-GPU model (`Q4_K_M`, `3B` active parameters/token, zero harness on Pass@1)** past **`81%` on GPQA-Diamond PhD Science** while holding **`90.00%` on AIME 2024** and halving redundant post-pass agentic tool calls (`-50%`) inside the **Lumi (`resonant-client`)** coding harness:

| Official Tier-1 Benchmark (`16K` Thinking, `temp=0.0`) | **`GeoField-v12 Q4_K_M`** *(Single 24 GB GPU, 3B Active)* | `GeoField-v11 Q4_K_M` | DeepSeek-R1 `671B` *(Cluster)* | `o3-mini (high)` / `o1` *(Cloud API)* |
|---|---:|---:|---:|---:|
| **GPQA-Diamond (198 PhD Science)** | **`161/198 (81.31%)`** *(trunc `28→25`)* | `154/198 (77.78%)` | `71.5%` | `79.7%` (`o3-mini`) / `75.7%` (`o1`) |
| **AIME 2024 (30)** | **`27/30 (90.00%)`** *(trunc `4→3`)* | `27/30 (90.00%)` | `79.8%` | `87.3%` (`o3-mini`) / `83.3%` (`o1`) |
| **AIME 2025 (30)** | **`22/30 (73.33%)`** *(trunc `7→5`, `27%` faster)* | `21/30 (70.00%)` | `70.0%` | — |
| **AIME 24+25 Combined (60)** | **`49/60 (81.67%)`** | `48/60 (80.00%)` | `~74.9%` | — |
| **LiveCodeBench-v6 (80) Pass@1 / 2-Turn** | **`73.75% / 82.50%`** *(Hard `25.0% / 41.7%`)* | **`81.25% / 87.50%`** *(Hard `50.0%`)* | `~65.9%` | `~74%` (`o3-mini high`) |
| **Held-Out 16-Task Multi-File Agentic Suite (`Lumi`)** | **`81.25%` pass · `31.25%` clean stop (`-50%` waste)** | `81.25%` pass · `25.0%` clean stop | — | — |

---

## Consumer Hardware Speed, Multimodal, 1M-Context & GEAR Continual Memory Stack

| Capability | Verified Result | Hardware Requirement |
|---|---|---|
| **Fast Non-Thinking `v12 Q4_K_M` + Vision + MTP** | **`200.6 tok/s`** · **`3/3 (100%)` Vision @ `233–255 tok/s`** · **`HardAlgo 66.67%`** (`+12.5 pp` vs `v11`) · `GSM8K 93.0%` · `HumanEval 92.68%` | Single **24 GB GPU** (RTX 4090 / 5090) |
| **16 GB GPU `v12 Q2_K` (`Dense-Backbone Q8_0` + MTP)** | **`15.2 GiB` VRAM w/ MTP** · **`174.5 tok/s`** · **`GSM8K 96.0%`** · **`HardAlgo 45.83%`** · `LCB-v6 57.50%` | Single **16 GB GPU** (RTX 4060 Ti / 4080 / 5080) |
| **1M-Token Context (`GeoField v7` `llama.cpp` patch)** | **`1,048,576`-token context** in **`21.76 GB` flat VRAM** (`92.5%` RULER-MK16 across 16K–256K; Stock OOMs at 128K+) | Single **24 GB GPU** |
| **GEAR-Hardened Continual Memory (`--geofield-memory`)** | **`32/32 (100.0%)`** adversarial retention under stale/opposing source attacks (`25% → 100%` via 2-bit doubt veto + probation) · `0` false triggers | Included (`40 KB` JSON) |
