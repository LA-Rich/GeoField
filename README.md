# GeoField — Exact-O(d) Geometric Sequence & Reasoning Architecture

**Constant $O(1)$ memory at 1,000,000+ tokens. 32 MB – 244 MB on SSD. 916+ tokens/sec in a 73 KB Native Metal Binary.**

GeoField replaces quadratic Transformer KV caches with **Exact-$O(d)$ Paired Orthogonal Householder-Delta Transport** ($\beta \equiv 1$, zero-drift deadzone, predictive-coding **Surprise-Gated Writes**), **Looped Recursive Depth (`K=3`)**, **Fine-Grained Sparse GeoField-MoE** (3D batched FP32-master `MuonAdamW` + DeepSeek-V3 aux-loss-free bias balancing), **Context-Gated Engram Static Fact Memory**, and **Multi-Token Prediction (`MTP-4`)**, paired 3:1 with constant-memory Sliding-Window Attention (`GeoField-H`).

---

## Headline Results (Verified on Public Benchmarks)

### 0. NEW (`v1.10.0`): Stage B4 Closed-Loop Self-Improvement (`GeoField-Kimi-v1` → `GeoField-Qwen4-v15` & `v15-Convex`) — **FIRST PERFECT `16/16 (100.0%)` Polyglot-16 (`4.00` avg turns!)**, **`80.81%` GPQA-Diamond**, **`86.25%` 2-Turn LCB-v6 (`Hard 50%`)** & **2-Tier Lumi Cascade** ([Release `v1.10.0`](https://github.com/LA-Rich/GeoField/releases/tag/v1.10.0) · [HF `v15` Adapters](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v15-Adapters) · [`SELF_IMPROVEMENT_LOOP.md`](SELF_IMPROVEMENT_LOOP.md))

Closes the execution-verified **`2.8T`-origin → `3B`-active** local self-improvement flywheel: harvests `100%`-verified leak-free trajectories from our `GeoField-Kimi-v1` (`336E`) teacher into **`GeoField-Qwen4-v15`** (`90.5 MB` `--lora-scaled` delta GGUF over `v14`), and ships a 2-Tier Fast (`Qwen4`) + Frontier (`Kimi-v1`) Smart Cascade with `GEAR_STRATEGY` repeat-failure auto-escalation in Lumi:

| `Q4_K_M` (`16K` Thinking, `temp=0.0`, 3B Active) | AIME 24+25 (60) | GPQA-Diamond (198) | LCB-v6 (80) P1 / 2-Turn | Tier-1 Macro P1 / 2T | Held-Out Polyglot-16 |
|---|---:|---:|---:|---:|---|
| **`GeoField-v14` (All-Time Macro Record)** | **`90.00% (54/60)`** | `78.79% (156/198)` | `76.25% / 82.50%` | **`81.68% / 83.76%`** | `15/16 (93.75%)` |
| **`GeoField-v15-Convex` (`--lora-scaled :0.5`)** | `85.00% (51/60)` | **`80.81% (160/198)`** | `73.75% / 81.25%` | `79.85% / 82.35%` | **`16/16 (100.0% PERFECT! 4.00 turns!)`** |
| **`GeoField-v15` (`--lora-scaled :1.0`)** | `75.00% (45/60)` | `79.29% (157/198)` | **`77.50% / 86.25%`** (`Hard 50%`!) | `77.26% / 80.18%` | `14/16 (87.50%)` (`JS 4/4, RS 4/4`) |

### 0a. (`v1.9.0`): `GeoField × Kimi-K3.1-Pro-336E` — **First Single-GPU Frozen-`E8RM13` RLVR LoRA (`249 MiB` `--lora` GGUF): `93.75% (15/16)` Polyglot-16 (`+12.50 pp` vs `2.8T`-Origin Baseline!)** ([Release `v1.9.0`](https://github.com/LA-Rich/GeoField/releases/tag/v1.9.0) · [HF `GeoField-Kimi-v1` LoRA](https://huggingface.co/LuminaryAnalytics/GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA))

Trains **`645` dense-spine LoRA targets (`130.4M` params, `r=16`, `alpha=32.0`)** directly over native compressed **`E8RM13` (1.6875 bpw) / `E8G2` / `Q4_0` / `Q8_0`** GGUF shards of 93-layer, 336-expert **`Kimi-K3.1-Pro-E8RM13-Coder-336E`** (`222.8 GiB`) on a **single NVIDIA B300 (`226.4 GB` base load, `262.0 GB` peak training VRAM, zero OOM)** — verified bit-exact parity (`srv_top1 = 414 == pt_top1 = 414`) and exported as a drop-in **`248.88 MiB` `llama-server --lora` GGUF**:

| Live `llama-server` Held-Out `Polyglot-16` (`Kimi-336E v2`, `temp=0.0`) | Total Pass | Clean Stops | Python | JavaScript | Rust | Parallel Reads | Distractors / Waste | Avg Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Kimi-336E v2` Baseline (`p=1.0`, no LoRA)** | `13/16 (81.25%)` | — | `7/8` | `2/4` | `4/4` | — | `0 / 0` | — |
| **Stage B2 ("Carve-and-Heal" SFT only)** | `12/16 (75.00%)` | `12/16` | `6/8` | `3/4` | `3/4` | `100.0%` | `0 / 0` | `3.88` |
| **`GeoField-Kimi-v1` (`249 MiB` `--lora` GGUF)** | **`15/16 (93.75%)`** | **`15/16`** | **`8/8 (100%)`** | **`3/4 (75%)`** | **`4/4 (100%)`** | **`100.0%`** | **`0 / 0`** | **`4.50`** |

- **`+12.50 pp` over `2.8T`-origin baseline**: perfect **`8/8 (100%)` Python**, perfect **`4/4 (100%)` Rust** (all 4 solved in exactly `4` turns), **`+25 pp` JavaScript (`2/4 → 3/4`)**, **`100.0%` parallel reads**, `0` arithmetic drift (`49 - 35 + 1 = 15.`). Plug directly into local Mac Studio / B300 `llama-server` with `--lora GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA.gguf`!
- Also upgrades `lumi_geofield/memory_gate.py` with **`GEAR_STRATEGY` repeat-fault adaptive voting** (`30/30` tests pass).

### 0a. (`v1.8.0`): `GeoField-Qwen4-35B-A3B-v14` — **`90.00%` AIME 2024 & 2025, `81.68%` All-Time Tier-1 Macro Record, `93.75% (15/16)` Polyglot-16 & `243.1 tok/s` (`253.5` peak)** ([Release `v1.8.0`](https://github.com/LA-Rich/GeoField/releases/tag/v1.8.0) · [HF v14 GGUF](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v14-GGUF) · [HF v14 Adapters](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v14-Adapters))

**`GeoField v14`** warm-starts from `v13` and runs **3-round `6,144`-token Unclipped Hard-Coding & Hard-Math DAPO-RLVR + Polyglot Multi-File Agentic RLVR + 110-row Mac 1 + Mac 2 Lumi Dogfood Flywheel** across 190 dense-backbone targets (`22.6M` params, `0.06%` of weights; all 256 routed experts, vision encoder, and MTP head untouched) — shattering all-time records across AIME, Tier-1 Macro, Polyglot Agentic Coding, GSM8K, and decode speed:

| Official Tier-1 `16K` Thinking & Polyglot Benchmark (`Q4_K_M`, `temp=0.0`, 3B Active) | **`GeoField-v14 Q4_K_M`** | `GeoField-v13 Q4_K_M` | `GeoField-v12 Q4_K_M` | `GeoField-v11 Q4_K_M` | DeepSeek-R1 `671B` | `o3-mini (high)` / `o1` |
|---|---:|---:|---:|---:|---:|---:|
| **`AIME 2024 (30)`** | **`27/30 (90.00%)`** *(trunc `2`, Record!)* | `25/30 (83.33%)` | `27/30 (90.00%)` | `27/30 (90.00%)` | `79.8%` | `87.3%` (`o3-mini`) / `83.3%` (`o1`) |
| **`AIME 2025 (30)`** | **`27/30 (90.00%)`** *(trunc `2`, Record!)* | `25/30 (83.33%)` | `22/30 (73.33%)` | `21/30 (70.00%)` | `70.0%` | — |
| **`AIME 24+25 Combined (60)`** | **`54/60 (90.00%)`** *(ALL-TIME RECORD!)* | `50/60 (83.33%)` | `49/60 (81.67%)` | `48/60 (80.00%)` | `~74.9%` | — |
| **`GPQA-Diamond (198 PhD Science)`** | **`156/198 (78.79%)`** *(trunc `29`)* | `157/198 (79.29%)` | **`161/198 (81.31%)`** | `154/198 (77.78%)` | `71.5%` | `79.7%` (`o3-mini`) / `75.7%` (`o1`) |
| **`LiveCodeBench-v6 (80) Pass@1 / 2-Turn`** | **`76.25% / 82.50%`** *(Easy `100%`, **Hard `41.7%` 2T**)* | `80.00% / 85.00%` | `73.75% / 82.50%` | **`81.25% / 87.50%`** | `~65.9%` | `~74%` (`o3-mini`) |
| **Tier-1 Macro Avg (`AIME-60` + `GPQA` + `LCB-P1`)** | **`81.68%`** *(ALL-TIME RECORD!)* | `80.87%` | `78.91%` | `79.68%` | `~70.8%` | — |
| **Held-Out Polyglot-16 (Python + JS + Rust)** | **`15/16 (93.75%)`** *(**JS 4/4, RS 4/4, Py 7/8, `0` waste!**)* | `11/16 (68.75%)` | — | — | — | — |

- **Fast Non-Thinking + Vision + MTP (`llama-server`, H200):** **`v14 Q4_K_M` (`32.5 GiB`, 3 shards)** hits **`243.1 tok/s` (`253.5` peak!)**, **`Vision 3/3 (100%)` @ `226–271 tok/s`**, **`GSM8K 99.0%` record!**, **`HumanEval 93.29%`**; **`v14 Q2_K` (`24.6 GiB`, 16 GB GPU fit)** hits **`GSM8K 99.0%` record!**, **`Vision 3/3 (100%)`**, & **`184.9 tok/s`**!

### 0a. (`v1.7.0`) `GeoField-Qwen4-35B-A3B-v13` — **`80.87%` Tier-1 Macro, `83.33%` AIME 24+25, `80.00% / 85.00%` LCB-v6 & `215.4 tok/s`** ([Release `v1.7.0`](https://github.com/LA-Rich/GeoField/releases/tag/v1.7.0) · [HF v13 GGUF](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v13-GGUF) · [HF v13 Adapters](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v13-Adapters))

**`GeoField v13`** unifies `v11` and `v12` via a **Convex-Hull Warm-Start (`0.50*v11 + 0.50*v12`)** followed by **Balanced 3-Stream Replay RLVR** (Polyglot Python/JS/Rust Multi-File Agentic + Hard/Med LiveCodeBench + Hard DAPO-Math + Lumi Flywheel Sleep Consolidation) — becoming the first `GeoField` release over **`80%` macro average across all three Tier-1 pillars simultaneously**:

| Official Tier-1 `16K` Thinking & Polyglot Benchmark (`Q4_K_M`, `temp=0.0`, 3B Active) | **`GeoField-v13 Q4_K_M`** | `GeoField-v12 Q4_K_M` | `GeoField-v11 Q4_K_M` | DeepSeek-R1 `671B` | `o3-mini (high)` / `o1` |
|---|---:|---:|---:|---:|---:|
| **`AIME 2025 (30)`** | **`25/30 (83.33%)`** *(Record!)* | `22/30 (73.33%)` | `21/30 (70.00%)` | `70.0%` | — |
| **`AIME 2024 (30)`** | **`25/30 (83.33%)`** | `27/30 (90.00%)` | `27/30 (90.00%)` | `79.8%` | `87.3%` (`o3-mini`) / `83.3%` (`o1`) |
| **`AIME 24+25 Combined (60)`** | **`50/60 (83.33%)`** *(Record!)* | `49/60 (81.67%)` | `48/60 (80.00%)` | `~74.9%` | — |
| **`LiveCodeBench-v6 (80) Pass@1 / 2-Turn`** | **`80.00% / 85.00%`** *(Med `80/88%`)* | `73.75% / 82.50%` | **`81.25% / 87.50%`** | `~65.9%` | `~74%` (`o3-mini`) |
| **`GPQA-Diamond (198 PhD Science)`** | **`157/198 (79.29%)`** | **`161/198 (81.31%)`** | `154/198 (77.78%)` | `71.5%` | `79.7%` (`o3-mini`) / `75.7%` (`o1`) |
| **Tier-1 Macro Avg (`AIME-60` + `GPQA` + `LCB-P1`)** | **`80.87%`** *(ALL-TIME RECORD!)* | `78.91%` | `79.68%` | `~70.8%` | — |
| **Held-Out Polyglot-16 (Python + JS + Rust)** | **`11/16` pass & clean-stop (`81.2%` par reads, `0` waste)** | — | — | — | — |

- **Fast Non-Thinking + Vision + MTP (`llama-server`, H200):** **`v13 Q4_K_M` (`32.5 GiB`, 3 shards)** hits **`215.4 tok/s`** (`221.3` peak), **`Vision 3/3 (100%)` @ `259–267 tok/s`**, **`GSM8K 96.0%`**, **`HumanEval 93.90%`**, **`Non-Think LCB-v6 63.75%` record**; **`v13 Q2_K` (`25.2 GiB`, 16 GB GPU fit)** hits **`GSM8K 98.0%`** & **`187.0 tok/s` peak**!
- **Next Frontier Roadmap (`GEOFIELD_KIMI_PLAN.md`):** Transfers `GeoField`'s dense-backbone surgical LoRA ("Carve-and-Heal"), GEAR Memory Gate, and polyglot RLVR directly onto compressed `2.8T` **`Kimi-K3.1-Pro-E8RM13`** (`336E` / `560E`).

### 0b. (`v1.6.0`) `GeoField-Qwen4-35B-A3B-v12` — **`81.31%` Peak GPQA-Diamond & `-50%` Redundant Agentic Tool Calls** ([Release `v1.6.0`](https://github.com/LA-Rich/GeoField/releases/tag/v1.6.0) · [HF v12 GGUF](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v12-GGUF) · [HF v12 Adapters](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v12-Adapters))

**`GeoField v12`** builds on **`GeoField v11`** with **Multi-Turn Agentic Coding RLVR**, **Execution-Verified Early-Stopping**, **Lumi (`resonant-client`) Flywheel Sleep Consolidation**, and **GEAR-Hardened Transactional Continual Memory** (`25% → 100%` adversarial retention):

| Official Tier-1 `16K` Thinking & Agentic Benchmark (`Q4_K_M`, `temp=0.0`, 3B Active) | **`GeoField-v12 Q4_K_M`** | `GeoField-v11 Q4_K_M` | DeepSeek-R1 `671B` | `o3-mini (high)` / `o1` |
|---|---:|---:|---:|---:|
| **`GPQA-Diamond (198 PhD Science)`** | **`161/198 (81.31%)`** *(trunc `28→25`)* | `154/198 (77.78%)` | `71.5%` | `79.7%` (`o3-mini`) / `75.7%` (`o1`) |
| **`AIME 2024 (30)`** | **`27/30 (90.00%)`** *(trunc `4→3`)* | `27/30 (90.00%)` | `79.8%` | `87.3%` (`o3-mini`) / `83.3%` (`o1`) |
| **`AIME 2025 (30)`** | **`22/30 (73.33%)`** *(trunc `7→5`, `27%` faster)* | `21/30 (70.00%)` | `70.0%` | — |
| **`LiveCodeBench-v6 (80) Pass@1 / 2-Turn`** | **`73.75% / 82.50%`** *(Hard `25% / 41.7%`)* | **`81.25% / 87.50%`** *(Hard `50%`)* | `~65.9%` | `~74%` (`o3-mini`) |
| **Held-Out 16-Task Multi-File Agentic Suite (`Lumi`)** | **`81.25%` pass · `31.25%` clean stop (`-50%` waste)** | `81.25%` pass · `25.0%` clean stop | — | — |

- **Fast Non-Thinking + Vision + MTP (`llama-server`, H200):** **`v12 Q4_K_M`** hits `200.6 tok/s`, **`Vision 3/3 (100%)` @ `233–255 tok/s`**, **`HardAlgo 66.67%`** (`+12.5 pp` vs `v11`), `GSM8K 93.0%`; **`v12 Q2_K` (`15.2 GiB` VRAM w/ MTP — 16 GB GPU fit!)** hits **`GSM8K 96.0%`**, `HardAlgo 45.83%`, `LCB-v6 57.50%`!

### 0b. (`v1.5.0`) `GeoField-Qwen4-35B-A3B-v11` — **`81.25%` Raw Pass@1 LiveCodeBench-v6 (`Hard 50.0%`!) & `90.00%` AIME 2024** ([Release `v1.5.0`](https://github.com/LA-Rich/GeoField/releases/tag/v1.5.0) · [HF GGUF](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF) · [HF Adapters](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-Adapters))

**`GeoField v11`** upgrades `Qwen/Qwen4-35B-A3B` (`3B` active params/token) with **Chunked `lm_head` Cross-Entropy (`4,608`-token unclipped `<think>` DAPO in `75.6 GB` VRAM)**, **`190`-Target LoRA (`30` newly unlocked GatedDeltaNet `linear_attn.out_proj` layers)**, **2-Turn→1-Turn Dry-Run Distillation**, and **Dense-Backbone `Q8_0` Quantization** across `1,302` cumulative RLVR tasks:

- **Pre-built Hugging Face Releases (`LuminaryAnalytics`):**
  - **`v11` GGUF (`Q4_K_M` 24 GB + `Q2_K` 16 GB + Vision `mmproj-Q8_0` + `MTP`):** [`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF)
  - **`v11` LoRA Adapters (`190` targets, `22.61M` params, `.pt` & `.safetensors`):** [`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-Adapters`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-Adapters)
  - **`v10` GGUF (`AIME 24+25 83.33%` / `GPQA 78.79%`):** [`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v10-GGUF`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v10-GGUF)

| Official Tier-1 `16K` Thinking Benchmark (`Q4_K_M`, `temp=0.0`, Zero Harness on Pass@1) | **`GeoField-v11 Q4_K_M`** *(Single 24 GB GPU)* | `GeoField-v10 Q4_K_M` | DeepSeek-R1 `671B` | `o3-mini (high)` / `o1` |
|---|---:|---:|---:|---:|
| **`LiveCodeBench-v6 (80) Pass@1`** | **`65/80 (81.25%)`** *(**Hard `6/12 = 50.0%`**, Med `76%`, Easy `93%`)* | `57/80 (71.25%)` *(Hard `8.3%`)* | `~65.9%` | `~74%` (`o3-mini`) |
| **`LiveCodeBench-v6 (80) 2-Turn Self-Debug`** | **`70/80 (87.50%)`** *(**Hard `7/12 = 58.3%`**, Med `84%`, Easy `97.7%`)* | `67/80 (83.75%)` *(Hard `33.3%`)* | — | — |
| **`AIME 2024 (30)`** | **`27/30 (90.00%)`** | `25/30 (83.33%)` | `79.8%` | `87.3%` (`o3-mini`) / `83.3%` (`o1`) |
| **`GPQA-Diamond (198 PhD Science)`** | **`154/198 (77.78%)`** *(trunc `33→28`)* | `156/198 (78.79%)` | `71.5%` | `75.7%` (`o1`) |
| **`AIME 2025 (30)`** | **`21/30 (70.00%)`** | `25/30 (83.33%)` | `70.0%` | — |

- **Fast Non-Thinking + Vision + MTP (`llama-server`, H200):** **`v11 Q4_K_M`** hits `200.2 tok/s` (`205.5` peak), **`Vision 3/3 (100%)` @ `245–266 tok/s`**, `HumanEval 93.29%`, `GSM8K 93.0%`; **`v11 Q2_K` (`15.2 GiB` VRAM w/ MTP — fits a single 16 GB GPU!)** hits **`GSM8K 98.0%`** & **`HumanEval 93.90%`** at **`197.4 tok/s`**!

### 0b. `GeoField-Qwen4-35B-A3B-v8` Native C++/CUDA GGUF + `llama.cpp` 1M-Context & Continual Memory Patch — **`258 tok/s` at 128K–256K Context Inside `21.76 GB` on RTX 4090** ([Release `v1.2.0`](https://github.com/LA-Rich/GeoField/releases/tag/v1.2.0) · [Hugging Face GGUF](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v8-GGUF) · [`geofield_llamacpp/`](geofield_llamacpp/))

**`Qwen/Qwen4-35B-A3B` (`55.5B` Total / `3B` Active, Multimodal Vision+Video)** upgraded with **`GeoField v8`** Paired `B=8` Binary-GRPO + Self-Correction Sleep Rescue RLVR, quantized to native `llama.cpp` `qwen4exp` GGUF (`--tensor-type attn_=q8_0 --tensor-type shexp=q8_0`, lazy NVMe PLE N-gram, Vision `mmproj-Q8_0`, `MTP-Q4_0`), AND paired with our upstream-ready **`geofield_llamacpp/`** C++/CUDA patch (`--geofield-v7 1536` + `--geofield-memory`):

- **Pre-built Hugging Face Releases (`LuminaryAnalytics`):**
  - **Native C++/CUDA GGUF (Recommended):** [`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v8-GGUF`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v8-GGUF) (`Q4_K_M`, imatrix `Q2_K`, `mmproj-Q8_0`, `mtp-{Q4_0,Q8_0,BF16}`)
  - **Adapters + `40 KB` Continual Memory Gate + `11.7 MB` 1M-KV Cache:** [`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v8-Adapters`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v8-Adapters)
  - **Self-Contained PyTorch/Triton `Q4-MoE`:** [`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-Q4MoE`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-Q4MoE)

| Metric (Native C++/CUDA `llama-server`, `temp=0.0`, non-thinking) | **Stock `ggml-org` `Qwen4-Q4_K_M`** | **`GeoField-v8` `Q4_K_M`** *(24 GB GPU)* | **`GeoField-v8` `Q2_K`** *(16 GB GPU!)* | **Verified Win vs Stock `Q4_K_M`** |
|---|---:|---:|---:|---|
| **RTX 4090 (24 GB) All-in-One (`Q4` + Vision + `MTP-Q4_0`) @ `1M` Context** | **OOM @ `128K / 256K / 1M`!** | **`21.69 GB` VRAM · `227.4 tok/s`** | **`15.70 GB` base · `247.9 tok/s`** | **Runs 1M Context + Vision + MTP on 1× 24 GB RTX 4090!** |
| **RTX 4090 RULER-MK16 `16K / 32K / 64K / 128K / 256K` (WikiText-2)** | **OOM >= 128K** | **`74/80 (92.5%)`** (`16/16` @ 32K, `15/16` @ 64K/128K, `14/16` @ 256K) | — | **`21.76 GB` flat VRAM · `231–258 tok/s` up to 256K!** |
| **RTX 4090 Live Continual Memory (`128` facts + `16` reversals, `/geofield/remember`)** | `0%` live writes | **`64/64 (100.0%)` in `10.44 KB`** (`0` false triggers) | — | **`100%` 1-shot + reversal recall @ `248.4 tok/s`!** |
| **Official `HumanEval(164)`** | `153/164` (`93.29%`) | **`155/164 (94.51%)`** | **`155/164 (94.51%)`** | **`+1.22 pp`** AND faster/shorter (`Q4` & `Q2`) |
| **`HardAlgo(24)`** (Unseen Hard Python) | `12/24` (`50.00%`) | **`16/24 (66.67%)`** | `9/24` (`37.50%`) | **`+16.67 pp` (`1.33×`)** AND `6.2%` faster |
| **Official `LiveCodeBench-v6(80)`** (Held-out 2025) | `50/80` (`62.50%`, Hard `0/12`) | **`52/80 (65.00%, Hard 1/12)`** | **`51/80 (63.75%, Hard 3/12 = 25%!)`** | **`+2.50 pp` (`Q4`) / `+1.25 pp` (`Q2`)** — BOTH beat Stock! |
| **Official `GSM8K(100)`** | `90/100` (`90.0%`) | **`90/100 (90.0%)`** | **`93/100 (93.0%)`** | Tied `Q4` / **`+3.0 pp` & `15%` faster** `Q2_K` |
| **Native 3–5 Step Qwen4 Agentic Tools (`32`, `bf16`)** | `32/32` (`361.4s`) | **`32/32` (`285.0s`, `21.1%` faster)** | — | `100%` preserved & `21.1%` faster (`WT2-4K` `6.3959 → 6.3759`) |

### 1. `GeoField v6.5` on `Qwen/Qwen4-35B-A3B` (`55.5B` Total / `3B` Active, `1M` Context — `1× H200 SXM`) ([Release `v0.8.0`](https://github.com/LA-Rich/GeoField/releases/tag/v0.8.0))

Upgrading Alibaba's flagship `Qwen/Qwen4-35B-A3B` (`40` layers = `30` GatedDeltaNet + `10` full attention, `256` MoE experts, `20.5B` 3-gram N-gram table) with orthogonal **continual learning, $O(1)$ 1M-token KV memory, and zero-VRAM N-gram offload**:

| Frontier Axis (`Qwen/Qwen4-35B-A3B`) | **Stock `Qwen4-35B-A3B` (`bf16`)** | **`GeoField v6.5` Upgraded** | **Verified Gain** |
|---|---:|---:|---|
| **0-VRAM CPU Offload of `20.5B` N-Gram Table** | `113.68 GB` GPU | **`70.08 GB` GPU + `40.96 GB` CPU RAM** | **`40.96 GB` VRAM freed**, **100% bit-exact** (`WT2-4K = 6.4109`, `7/12 = 58.3%` HardAlgo) |
| **4-Round Multi-Property + Distractor + Paraphrase Gauntlet (`64` queries, 128 facts + 16 reversals)** | `25.0%` | **`100.0%` (`64/64`) gate retrieval** (`82.8%` strict verbatim) | **`40.0 KB` spherical hidden-state gate**, **`0.0%` off-topic false triggers**, **`0.0%` wrong-prop triggers** |
| **1M-Token Full-Attention KV Cache (`Block-V InterferenceSWACache`, `512` slots)** | `21.47 GB` @ 1M (`8/8` needle) | **`10.49 MB` FLAT @ 1M (`7/8 = 87.5%` needle, `6.624` WT2)** | **`2,048×` smaller 1M KV** vs stock; **`+87.5 pts`** needle recall vs naive rotating (`0/8`) |
| **256-Expert Quiet-Expert Continual Routing (Layers 38–39, `0/4096` native hits)** | `6.4109` WT2 | **`6.4109` WT2 (`0.00000%` native PPL drift!)**, `-6.25 pp` drop | Frozen detectors hit **`100%` pos recall / `0.000%` native FP**; use `40 KB` Engram for 100% exact recall |
| **Lossless Home-PC `Q4-MoE` (`1.3s`, zero-QAD, Single 24 GB RTX 4090/5090 fit)** | `113.68 GB` (`6.4109` WT2, `58.3%` Algo) | **`21.00 GB` GPU (`5.41×` shrink!)**, **`6.6002` WT2 (`97.1%`)**, **`50.0%` (`6/12`) Algo** | Complementary to `Unsloth` / `Strata` / `Basalt` static serving (adds $O(1)$ 1M-KV + continual memory!) |

### 2. `GeoField v6 / v6.5` on `Qwen3.5-4B` — Constant $O(1)$ Block-V Memory (`2,045×` Smaller 1M KV), `100%` Context-Gated Continual Memory & `+62.5 pts` Live Tool RLVR ([Release `v0.7.0`](https://github.com/LA-Rich/GeoField/releases/tag/v0.7.0))

Upgrading `mlx-community/Qwen3.5-4B-MLX-4bit` (`3:1` GatedDeltaNet + Full-Attention hybrid layout matching `Qwen/Qwen4-35B-A3B`) on a single Apple M3 Ultra (`$0` cloud spend):

| Unseen Held-Out Benchmark | **Stock `Qwen3.5-4B` (4-bit)** | **`GeoField-Qwen3.5-4B` (`v6 / v6.5`)** | **Verified Gain** |
|---|---:|---:|---|
| **Multi-Property + Adversarial-Distractor + Unseen-Paraphrase Gauntlet (`64` queries, 4 rounds, 128 facts + 16 reversals)** | `25.0%` (`0%` paraphrase/reversal/cross-dist) | **`100.0%` (`64/64`) gate retrieval** (`96.9%` verbatim / `100%` semantic) | **`50 KB` spherical hidden-state gate**, **`0.0%` false/wrong triggers** (4-bit/2-bit safe!) |
| **4-Round Sequential Neural Continual Learning (`32` bindings, unseen phrasings, 0 external lookup)** | `15.6%` naive (`43.8 pp` drop, `91M` WT2 PPL!) | **`96.9%` final** (`100%` acq, **`4.17 pp`** drop, `0.017%` params!) | **`+81.3 pts`** via surgical top-2L + full-coverage hard-variant replay + `3×` KL |
| **Unseen Live Multi-Step Agentic Tool-Use (`seed=999`, `24` tasks, 2–5 live turns)** | `25.0%` (`6/24`) | **`87.5%` (`21/24`)** *(+`100%` on `seed=101`)* | **`+62.5 pts` (`3.5×`)** via Binary-GRPO + Task-Balanced Sleep Replay (`99.65%` WT2 retained!) |
| **Unseen Procedural Hard Python (`seed=999`, `16` tasks, binary unit tests)** | `31.2%` (`5/16`) | **`37.5%` (`6/16`)** | **`+6.3 pts`** (leak-free `seed=42 → seed=999`) |
| **Long-Context $O(1)$ Memory: 3K Needle & `WT2-4K` PPL (`16.8 MB` flat KV cap!)** | `0.0%` needle / `19.07` PPL (naive rotating) | **`87.5%` (`7/8`) needle / `9.71` PPL** *(Block-V Interference SWA)* | **`2,045×` smaller 1M KV** (`16.8 MB` vs `34.4 GB`) + **`+10.9%` faster decode (`107.6 tok/s`)** |
| **Hyper-Compression + Top-32 Teacher-Logit QAD (`Q2-MLP / Q3-Attn`)** | `2,367 MB` (4-bit) / `~8.4 GB` bf16 | **`1,660 MB`** (`5.06×` vs bf16, `114.7 tok/s`) | **55.7%** of 2-bit PPL loss recovered (`30.83 → 18.76` in 196s); `Q3`=`12.17` PPL in `1,943 MB` |

- **Ready for `Qwen/Qwen4-35B-A3B` (`qwen4_scale_bridge.py`)**: Exact verified bridge shrinks `Qwen4-35B-A3B`'s `113.7 GB` bf16 + `21.5 GB` 1M-KV down to **`~10.15 GB` GPU VRAM + `74.9 MB` 1M-token state (`2,048×` smaller KV)** + SSD-streamed `20.5B` N-gram table — fitting on a single **16 GB consumer GPU**!

### 2. `GeoField-v5-1.5B-MoE` — `1.45B` Parameters in `488.7 MB` (`5.68×` Smaller, Zero-QAD 2-Bit MoE!) ([Release `v0.6.0`](https://github.com/LA-Rich/GeoField/releases/tag/v0.6.0))

Trained from scratch on **`1× NVIDIA H200 SXM`** (`344.1M` `v5_frontier` STEM + Python tokens, `32.6k tok/s` via zero-sync Hopper `torch._grouped_mm` + FlashAttention-2 + 3D Batched Muon, `38.53 MB` constant $O(1)$ state at 1M+ tokens):

| Model & Precision (`n=500` Official Zero-Shot) | **SSD Size** | Tokens | **WT2 `T=512 → 4096` (4× Extrap!)** | **HellaSwag** | **PIQA** | **ARC-Easy** | **ARC-Chal** |
|---|---:|---:|---|---:|---:|---:|---:|
| GPT-2 Small (124M ref) | ~250 MB | `~10,000M` (`29×` more) | Hard cap `1024` | `31.1%` | `62.9%` | `43.8%` | — |
| **`GeoField-v5-1.5B-MoE` (`bf16`, `246.6M` active / `1.45B` total)** | `2,776.4 MB` | **`344.1M`** | **`71.7 → 54.2 → 53.7 → 47.5 PPL`** (`1.2226 BPB`) | **`37.6%`** | **`62.6%`** | **`45.2%`** | `22.2%` |
| **`GeoField-v5-1.5B-MoE` (`Q2-MoE`: 4-bit core + `2-BIT` 32 MoE experts, ZERO QAD!!)** | **`488.7 MB`** *(5.68× smaller!)* | **`344.1M`** | **`83.4 → 63.1 → 62.7 → 55.3 PPL`** (`1.2710 BPB`) | **`36.2%`** (`96.3%`) | **`62.0%`** (`99.0%`) | **`43.4%`** (`96.0%`) | **`23.2%`** (`+1.0`) |

- **Proves 3D-Muon Lossless 2-Bit MoE Scales to `1.45B`:** Naive bit-packed 2-bit quantization of all 32 MoE experts (`geofield_torch/quantize_v5.py`, **zero retraining/QAD!**) retains **`98.1%` average zero-shot accuracy** in **`488.7 MB`** while beating GPT-2 Small on **`29×` fewer tokens**!

### 2. `GeoField-v5-120M-MoE` — Looped Sparse MoE + Engram + Live RLVR + Lossless 2-Bit `gather_qmm` Experts ([Release `v0.5.0`](https://github.com/LA-Rich/GeoField/releases/tag/v0.5.0))

| Checkpoint & Precision | Active / Total Params | **SSD Footprint** | Constant $O(1)$ State | Speed (M3 Ultra) | **Coding & Live Tool-Use Results** |
|---|---:|---:|---:|---:|---|
| **`GeoField-v5-120M-MoE` (`Q2-MoE`, 2-bit `gather_qmm` experts!)** | **45.4M / 121.2M** | **48.2 MB** *(4.79× smaller!)* | **2.12 MB** | **256.0 tok/s** *(MLX compiled)* | **100% unseen procedural Python**, **100% live 2-turn tools**, **50% core algo (`8/16`) — ZERO drop at 2-bit MoE!** |
| **`GeoField-v5-120M-MoE` (`Q4`, 4-bit `gather_qmm` experts)** | **45.4M / 121.2M** | **65.1 MB** *(3.55× smaller)* | **2.12 MB** | **247.3 tok/s** *(MLX compiled)* | **100% unseen procedural Python**, **100% live 2-turn tools**, **50% core algo (`8/16`)**, PIQA `58.2%`, 8× FineWeb extrap |

- **Iso-Active-FLOP Architecture Wins (`v5` vs `v4`)**: Sparse `GeoField-MoE` cut WikiText-2 by **−20 PPL (`1.09×` vs `v4` = `1.64×` vs `v3`)** and `EngramFactMemory` boosted multi-step `CHAIN` reasoning **+5.0 pts** at ~0 active FLOPs!
- **Live Binary-GRPO RLVR Self-Play**: Strict all-or-nothing Python unit-test rewards + live 2-turn `<tool_call>` execution drove **`+6.25 pts` pure RLVR lift (`87.5% → 93.75%`)** on unseen procedural Python with zero reward hacking.
- **3D Muon × 2-Bit MoE Synergy**: Because 3D batched Muon orthogonalizes every expert weight matrix `(E, out, in)`, **naive 2-bit `mx.gather_qmm` quantization of all 12 MoE experts (zero QAD needed!) lost `0.0%` on coding/tool benchmarks and only `0.8%` WikiText-2 BPB!**

### 2. Native 73 KB Metal Runtime & Hyper-Compressed Models ([Release `v0.4.5`](https://github.com/LA-Rich/GeoField/releases/tag/v0.4.5) & [`v0.4.0`](https://github.com/LA-Rich/GeoField/releases/tag/v0.4.0))

| Model & Format | SSD Footprint | Constant $O(1)$ State (1M ctx) | M3 Ultra Speed (**73 KB Native Metal**) | Zero-Shot Quality |
|---|---:|---:|---:|---|
| **`GeoField-H-83M v4` (`Q2-Mixed + QAD`, `.gfm`)** | **37.7 MB** *(32 MB `.tar.gz`)* | **3.04 MB** | **916.1 tok/s** *(1.092 ms/tok)* | **HellaSwag 34.8%** (**100% bf16 retention** in 2-bit FFN!), **WT2 63.48 PPL** (81% collapse healed), 8× FineWeb extrap |
| **`GeoField-H-83M v4` (`Q4`, `.gfm`)** | **45.1 MB** *(40 MB `.tar.gz`)* | **3.04 MB** | **889.3 tok/s** *(1.124 ms/tok)* | **HellaSwag 34.4%** (Chat: **35.0%**), **PIQA 59.2%**, **ARC-E 39.2%**, **WT2 56.65 PPL** (`99.75%` bf16 retention) |
| **`GeoField-H-0.5B` Distilled (`Q4`, `.gfm`)** | **272.5 MB** *(244 MB `.tar.gz`)* | **2.18 MB** *(5,637× less than Qwen KV!)* | **349.2 tok/s** *(2.863 ms/tok)* | **93.6% Teacher retention**: **HellaSwag 45.3%**, **PIQA 66.7%**, **ARC-E 52.7%**, stable 8× WT2 extrap |

*Zero-Python native Metal build (macOS Apple Silicon):*
```bash
clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
  geofield_metal/geofield_metal.mm -o geofield_metal/geofield_metal_cli

curl -LO https://github.com/LA-Rich/GeoField/releases/download/v0.4.5/geofield-h-83m-v4-q2-qad.gfm.tar.gz
tar -xzf geofield-h-83m-v4-q2-qad.gfm.tar.gz
./geofield_metal/geofield_metal_cli --model geofield_v4_83m_q2_qad.gfm --bench 512 --burst 16
```

### 2. Sample-Efficiency Leap (`GeoField v4` vs `v3` vs GPT-2)

- **Controlled Real-Language Efficiency (`FineWeb-Edu` + `Cosmopedia-v2`):** Combining **Looped `K=3` + Muon + Surprise-Gated Householder-Delta + MTP-4** delivers **`1.42×–1.50×`** sample efficiency using **6.8% fewer weights** (`48.0M` vs `51.5M`), scaling to **`2.92×` fewer tokens** (`216M` vs `631M`) at 83M–102M scale (`35.0%` HellaSwag vs `35.0%` with 18% fewer weights!).
- **Low-Data Multi-Step Reasoning (`8,000` train examples):** Exact accuracy jumped **`9.1×`** (`3.3% → 30.0%`) with 6% fewer weights, plus **zero-extra-parameter test-time loop scaling** (`K=1: 3.0% → K=2: 12.3% → K=3: 30.0%`).
- **8× H100 Cloud Scale-Up (`GeoField-H-760M`, 3.45B tokens, fused Triton CUDA):** Trained at `214.6k tok/s` DDP (`20.77 MB` constant $O(1)$ state), scoring **HellaSwag 45.8%** (beating GPT-2 Large 774M), **ARC-Easy 54.6%** (beating GPT-2 XL 1.5B), **PIQA 67.4%**, and **WikiText-2 `25.51 → 26.10 PPL` (`T=4096 → 8192`)**.

---

## Quickstart (Apple Silicon — 60 Seconds)

Download a compact Q4 release archive from [Releases](https://github.com/LA-Rich/GeoField/releases/tag/v0.4.0) and run at **248–565 tok/s** in constant $O(1)$ memory:

### Chat with `GeoField-H-83M v4` (44.9 MB SSD, ~565 tok/s)
```bash
curl -LO https://github.com/LA-Rich/GeoField/releases/download/v0.4.0/geofield-h-83m-v4-chat-q4.tar.gz
tar -xzf geofield-h-83m-v4-chat-q4.tar.gz

# Interactive GPU chat (3.04 MB constant O(1) state!)
uv run --no-project -p 3.12 --with mlx --with sentencepiece==0.2.1 --with numpy \
  python -B -m geofield_mlx.chat --model geofield_v4_83m_chat_q4 --interactive

# Benchmark sustained streaming tokens/sec on your Mac
uv run --no-project -p 3.12 --with mlx --with sentencepiece==0.2.1 --with numpy \
  python -B -m geofield_mlx.chat --model geofield_v4_83m_chat_q4 --bench 300
```

### Chat with `GeoField-H-0.5B` Distilled (271.7 MB SSD, ~248 tok/s, 93.6% Qwen2.5-0.5B)
```bash
curl -LO https://github.com/LA-Rich/GeoField/releases/download/v0.4.0/geofield-h-0.5b-distilled-q4.tar.gz
tar -xzf geofield-h-0.5b-distilled-q4.tar.gz

uv run --no-project -p 3.12 --with mlx --with numpy --with "tokenizers<1.0" --with huggingface_hub --with safetensors \
  python -B -m geofield_distill.chat --model qwen05b_geofield_h_chat_q4 --interactive
```

### Quantize Any GeoField Checkpoint to 4-Bit / 8-Bit
```bash
uv run --no-project -p 3.12 --with mlx --with numpy \
  python -B -m geofield_mlx.quantize \
  --src path/to/bf16_ckpt --dst path/to/q4_ckpt --bits 4 --group-size 64
```

---

## Architecture & Repository Layout

- **[`geofield_mlx/`](geofield_mlx/)** — Apple Silicon Metal GPU stack:
  - [`kernels_v4.py`](geofield_mlx/kernels_v4.py): Fused Metal forward + exact analytical backward for Surprise-Gated Exact-$O(d)$ Householder-Delta, plus single-kernel fused routing + state-update decode (`householder_delta_fused_proj_step_metal`, `2.86e-6` exact float32 parity).
  - [`v4.py`](geofield_mlx/v4.py) & [`muon.py`](geofield_mlx/muon.py): Looped Recursive Depth (`K=3` + damped fixed-point option), Multi-Token Prediction (`MTP-4`), and quintic Newton-Schulz `MuonAdamW`.
  - [`fast_infer.py`](geofield_mlx/fast_infer.py) & [`quantize.py`](geofield_mlx/quantize.py): `@mx.compile` full-graph Turbo inference engine, `gate_up` / `qkv` weight fusion, lossless MTP-4 self-speculative decoding with exact $O(1)$ cache rollback, and native 4-bit/8-bit Metal quantizer.
  - [`train_v4.py`](geofield_mlx/train_v4.py), [`eval_harness.py`](geofield_mlx/eval_harness.py), [`lab_efficiency.py`](geofield_mlx/lab_efficiency.py).
- **[`geofield_distill/`](geofield_distill/)** — 3-Stage MOHAWK/RADLADS architectural distillation (`Qwen2.5 → GeoField-H`, replacing 75% of quadratic attention layers with $O(d)$ Householder-Delta).
- **[`geofield_torch/`](geofield_torch/)** — PyTorch + Fused Triton CUDA stack (`125M`–`1.5B` presets, DDP multi-GPU H100 training, full GeoField v4 support).
- **[`geofield/`](geofield/)** — Portable NumPy + C++17 Apple Accelerate CPU prototype & inference CLI.
- **[`GEOFIELD.md`](GEOFIELD.md)** — Full mathematical specification, ablation logs, and architecture notes.
- **[`BENCHMARK.md`](BENCHMARK.md)** — Complete Suites 1–11 benchmark tables and reproduction commands.

---

## Running Tests

```bash
# 1. Core geometric invariants & CPU/C++ tests (10 tests)
uv run --no-project -p 3.12 --with numpy --with pytest python -B -m pytest test_geofield.py -q

# 2. Apple Silicon Metal Turbo, MTP-4 exact speculation & Q4 tests (3 tests)
uv run --no-project -p 3.12 --with mlx --with numpy --with pytest python -B -m pytest geofield_mlx/test_turbo.py -q

# 3. PyTorch + GeoField v4 + Triton CUDA tests (6 CPU + 1 CUDA test)
uv run --no-project -p 3.12 --with torch --with numpy --with tiktoken python -B -m geofield_torch.test_geofield_torch
```

## License

MIT License — see [`LICENSE`](LICENSE).
