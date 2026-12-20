# GeoField Public Evaluation Summary (`v10` Tier-1 Breakthrough)

**Date:** December 20, 2026  
**Latest Release:** `GeoField v10` (`v1.4.0`) + `GeoField v7` Native `llama.cpp` 1M-Context & Continual Memory (`v1.2.0`)  
**Published Repositories:**
- **v10 GGUF Models (`Q4_K_M` 24 GB + `Q2_K` 16 GB + Vision + MTP):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v10-GGUF
- **v10 LoRA Adapters (`r=32`) & Continual Gate:** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v10-Adapters
- **GitHub Source, `llama.cpp` Patch & Benchmarks (`v1.4.0`):** https://github.com/LA-Rich/GeoField

---

## Executive Positioning

**GeoField v10** officially breaks a **single 24 GB consumer-GPU model (`Q4_K_M`, 3B active parameters/token)** into **Tier-1 Olympiad Math, PhD Science, and Competitive Coding**:

| Official Tier-1 Benchmark | **`GeoField-v10 Q4_K_M`** *(Single 24 GB GPU, \$0/token)* | DeepSeek-R1 `671B` *(Datacenter Cluster)* | OpenAI `o1` Full *(Cloud API)* |
|---|---:|---:|---:|
| **AIME 2024 (30)** | **`25/30 (83.33%)`** @ `124.1 tok/s` | `79.8%` | `83.3%` |
| **AIME 2025 (30)** | **`25/30 (83.33%)`** @ `127.1 tok/s` | `70.0%` | — |
| **AIME 24+25 Combined (60)** | **`50/60 (83.33%)`** | `~74.9%` | — |
| **GPQA-Diamond (198 PhD Science)** | **`156/198 (78.79%)`** @ `107.7 tok/s` | `71.5%` | `75.7%` |
| **LiveCodeBench-v6 (80) Pass@1** | **`57/80 (71.25%)`** *(Easy 93.0%, Med 64.0%)* | `~65.9%` | — |
| **LiveCodeBench-v6 (80) 2-Turn Self-Debug** | **`67/80 (83.75%)`** *(Easy **100%**, Med **80%**, Hard **33.3%**)* | — | — |

---

## Consumer Hardware Speed, Multimodal & 1M-Context Stack

| Capability | Verified Result | Hardware Requirement |
|---|---|---|
| **Fast Non-Thinking `Q4_K_M` + Vision + MTP** | **`217.6 tok/s`** text · **`3/3 (100%)` Vision @ `231–315 tok/s`** · `GSM8K 93.0%` · `HumanEval 92.68%` | Single **24 GB GPU** (RTX 4090 / 5090) |
| **16 GB GPU `Q2_K` (`Dense-Backbone Q8_0` + MTP)** | **`15.2 GiB` VRAM w/ MTP** · **`216.1 tok/s`** · **`GSM8K 95.0%`** (`+5 pp` vs Stock 4-bit!) · **`HumanEval 93.29%`** | Single **16 GB GPU** (RTX 4060 Ti / 4080 / 5080) |
| **1M-Token Context (`GeoField v7` `llama.cpp` patch)** | **`1,048,576`-token context** in **`21.76 GB` flat VRAM** (`92.5%` RULER-MK16 across 16K–256K; Stock OOMs at 128K+) | Single **24 GB GPU** |
| **Live Continual Memory (`--geofield-memory`)** | **`64/64 (100.0%)`** across 128 live facts + 16 atomic reversals in **`10.44 KB`** (`0` false triggers) | Included (`40 KB` JSON) |

---

## Remaining Next Frontiers (Pillar 2 & Pillar 3)
1. **Dockerized Multi-File `SWE-bench Verified` Agentic RLVR**: Extend our 2-turn execution-verified coding loop (`+12.5 pp` on LiveCodeBench-v6 -> `83.75%`) to real multi-file GitHub repositories with `GeoField v7` 1M-token repo context.
2. **Scale Stack to a 100B+ Frontier Open MoE (`E8G2` / Dense-Q8 2-Bit)**: Apply this exact `v7` 1M-context + `v10` `<think>` RLVR + Dense-Q8/E8G2 compression pipeline to a 122B–400B MoE base to push past 85%+ on GPQA-Diamond & 60%+ on LCB-Hard.
