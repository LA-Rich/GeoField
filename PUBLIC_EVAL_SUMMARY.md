# GeoField Public Evaluation Summary (`v11` Tier-1 Raw Push)

**Date:** December 20, 2026  
**Latest Release:** `GeoField v11` (`v1.5.0`) + `GeoField v7` Native `llama.cpp` 1M-Context & Continual Memory (`v1.2.0`)  
**Published Repositories:**
- **v11 GGUF Models (`Q4_K_M` 24 GB + `Q2_K` 16 GB + Vision + MTP):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF
- **v11 LoRA Adapters (`190` targets incl. `30` GatedDeltaNet `ssm_out`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-Adapters
- **v10 GGUF Models (`AIME 24+25 83.33%` / `GPQA 78.79%`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v10-GGUF
- **GitHub Source, `llama.cpp` Patch & Benchmarks (`v1.5.0`):** https://github.com/LA-Rich/GeoField

---

## Executive Positioning

**GeoField v11** pushes a **single 24 GB consumer-GPU model (`Q4_K_M`, 3B active parameters/token, zero harness on Pass@1)** deep into **Tier-1 Competitive Coding & Olympiad Reasoning** via Chunked `lm_head` `4.6K` unclipped `<think>` DAPO, `30` newly unlocked GatedDeltaNet `linear_attn.out_proj` layers, and internalized 2-Turn-to-1-Turn dry-run distillation:

| Official Tier-1 Benchmark (`16K` Thinking, `temp=0.0`) | **`GeoField-v11 Q4_K_M`** *(Single 24 GB GPU, 3B Active)* | `GeoField-v10 Q4_K_M` | DeepSeek-R1 `671B` *(Cluster)* | `o3-mini (high)` / `o1` *(Cloud API)* |
|---|---:|---:|---:|---:|
| **LiveCodeBench-v6 (80) Pass@1** *(raw, zero harness)* | **`65/80 (81.25%)`** *(**Hard `6/12 = 50.0%`**, Med `76%`, Easy `93%`)* | `57/80 (71.25%)` *(Hard `8.3%`)* | `~65.9%` | `~74%` (`o3-mini high`) |
| **LiveCodeBench-v6 (80) 2-Turn Self-Debug** | **`70/80 (87.50%)`** *(**Hard `7/12 = 58.3%`**, Med `84%`, Easy `97.7%`)* | `67/80 (83.75%)` *(Hard `33.3%`)* | — | — |
| **AIME 2024 (30)** | **`27/30 (90.00%)`** | `25/30 (83.33%)` | `79.8%` | `87.3%` (`o3-mini`) / `83.3%` (`o1`) |
| **GPQA-Diamond (198 PhD Science)** | **`154/198 (77.78%)`** *(trunc `33 → 28`)* | `156/198 (78.79%)` | `71.5%` | `75.7%` (`o1`) |
| **AIME 2025 (30)** | **`21/30 (70.00%)`** | `25/30 (83.33%)` | `70.0%` | — |

---

## Consumer Hardware Speed, Multimodal & 1M-Context Stack

| Capability | Verified Result | Hardware Requirement |
|---|---|---|
| **Fast Non-Thinking `v11 Q4_K_M` + Vision + MTP** | **`200.2 tok/s`** (`205.5` peak) · **`3/3 (100%)` Vision @ `245–266 tok/s`** · `HumanEval 93.29%` · `GSM8K 93.0%` · Non-Think `LCB-v6 62.50%` | Single **24 GB GPU** (RTX 4090 / 5090) |
| **16 GB GPU `v11 Q2_K` (`Dense-Backbone Q8_0` + MTP)** | **`15.2 GiB` VRAM w/ MTP** · **`197.4 tok/s`** (`201.4` peak) · **`GSM8K 98.0%`** (`+8 pp` vs Stock Q4!) · **`HumanEval 93.90%`** | Single **16 GB GPU** (RTX 4060 Ti / 4080 / 5080) |
| **1M-Token Context (`GeoField v7` `llama.cpp` patch)** | **`1,048,576`-token context** in **`21.76 GB` flat VRAM** (`92.5%` RULER-MK16 across 16K–256K; Stock OOMs at 128K+) | Single **24 GB GPU** |
| **Live Continual Memory (`--geofield-memory`)** | **`64/64 (100.0%)`** across 128 live facts + 16 atomic reversals in **`10.44 KB`** (`0` false triggers) | Included (`40 KB` JSON) |

---

## Next Frontier (`GeoField v12` — Agentic Coding with Lumi / `resonant-client`)
1. **Real Agentic Harness & Multi-File Coding RLVR (`Lumi` / `resonant-client` + `SWE-bench Verified`)**: Pair `v11`'s `81.25%` raw Pass@1 / `87.50%` 2-Turn coding core and `GeoField v7` 1M-token repo context with real multi-turn tool-use, edit, and test-verification trajectories from Lumi dogfooding.
2. **Scale Stack to a 100B+ Frontier Open MoE (`E8G2` / Dense-Q8 2-Bit)**: Apply the exact `v7` 1M-context + `v11` Chunked-`lm_head` `4.6K` DAPO + GatedDeltaNet `ssm_out` + Dense-Q8/E8G2 compression pipeline to a 100B+ MoE base.
