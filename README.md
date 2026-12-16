# GeoField — Exact-O(d) Geometric Sequence & Reasoning Architecture

**Constant $O(1)$ memory at 1,000,000+ tokens. 40 MB – 245 MB on SSD. 564+ tokens/sec on Apple Silicon.**

GeoField replaces quadratic Transformer KV caches with **Exact-$O(d)$ Paired Orthogonal Householder-Delta Transport** ($\beta \equiv 1$, zero-drift deadzone, predictive-coding **Surprise-Gated Writes**), **Looped Recursive Depth (`K=3`)**, **Muon (`MuonAdamW`)**, and **Multi-Token Prediction (`MTP-4`)**, paired 3:1 with constant-memory Sliding-Window Attention (`GeoField-H`).

---

## Headline Results (Verified on Public Benchmarks)

### 1. Ultra-Compact 4-Bit Apple Silicon Models (Included in [Release `v0.4.0`](https://github.com/LA-Rich/GeoField/releases/tag/v0.4.0))

| Model | SSD Footprint (Q4) | Constant $O(1)$ State (1M ctx) | M3 Ultra Speed (Turbo Metal) | Zero-Shot Quality |
|---|---:|---:|---:|---|
| **`GeoField-H-83M v4` Chat** *(from scratch, 216M tok)* | **44.9 MB** *(40 MB `.tar.gz`)* | **3.04 MB** | **500–565 tok/s** *(1.77 ms/tok)* | **HellaSwag 35.0%** (+3.9 pts over GPT-2 Small on 46× less data), **PIQA 59.2%**, **ARC-E 38.8%**, **WT2 56.8 PPL** |
| **`GeoField-H-83M v4` Base** *(from scratch, 216M tok)* | **44.9 MB** *(40 MB `.tar.gz`)* | **3.04 MB** | **564.5 tok/s** *(1.77 ms/tok)* | **HellaSwag 34.4%**, **PIQA 59.2%**, **ARC-E 39.2%**, **WT2 56.65 PPL** (`99.75%` bf16 retention), 8× FineWeb extrap |
| **`GeoField-H-0.5B`** *(distilled from `Qwen2.5-0.5B-Instruct`)* | **271.7 MB** *(245 MB `.tar.gz`)* | **2.18 MB** *(5,637× less than Qwen KV!)* | **248.2 tok/s** *(4.03 ms/tok)* | **93.6% Teacher retention**: **HellaSwag 45.3%**, **PIQA 66.7%**, **ARC-E 52.7%**, stable 8× WT2 extrap |

*All three quantized models combined take **< 365 MB** on SSD!*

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
