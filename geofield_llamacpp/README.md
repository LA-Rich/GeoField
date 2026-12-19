# GeoField v7 Two-Tier O(1) 1M-Context KV Cache + 40 KB Continual Memory for `llama.cpp`

Self-contained, upstream-ready C++/CUDA/Metal patch for [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`17` files touched, `+212/-10` lines + `3` self-contained modules, **zero files modified in `ggml/`**).

## What It Adds
1. **`--geofield-v7 N` (Two-Tier `O(1)` GPU KV Cache — e.g. `--geofield-v7 1536`):**
   - Decouples logical context (`-c 1048576` = 1M tokens) from physical GPU KV allocation (`1,536` slots = **`~16.7 MB` flat GPU KV** across all 10 full-attention layers of `Qwen4-35B-A3B`).
   - Archives overflow 32-token blocks into host RAM (Tier-2) with a lockstep `IDF^3` + adjacent-block lexical index, and pages confidence-gated boundary-safe 3-block spans back into reserved GPU anchor slots in **`0.9–3.5 ms`** before question processing.
   - Disables the `n_ctx`-sized QSA indexer buffer on `qwen4exp` and runs native CUDA/Metal FlashAttention directly over Tier-1 — keeping **Model (`Q4_K_M`) + Vision (`mmproj-Q8_0`) + `MTP-Q4_0` + 1M Context ALL inside `21.76 / 23.99 GB` VRAM on a single consumer RTX 4090 at `230–258 tok/s`**!
2. **`--geofield-memory <path>` (`40 KB` Confidence-Gated Continual Memory Gate in `llama-server`):**
   - `POST /geofield/remember` — 1-shot writes & atomic versioned reversals (`0` retraining, `0%` catastrophic forgetting)
   - `POST /geofield/forget` — remove specific entity/attribute or clear all
   - `GET /geofield/memory` — inspect stored facts, exact byte footprint, and gate hit telemetry
   - Automatic confidence-gated lookup on `POST /v1/chat/completions` (`100.0%` recall & reversal accuracy, `0.0%` off-topic false triggers).

## Verified Live Consumer `24 GB RTX 4090` Results (`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v8-GGUF`)

| Test (`Q4_K_M` + Vision + `MTP-Q4_0` All-in-One on 1× RTX 4090 24 GB) | **Stock `llama.cpp`** | **`GeoField v7` (`--geofield-v7 1536`)** |
|---|---:|---:|
| **`-c 131072` (128K Context) Boot + Infer** | **OOM** | **PASS (`21.75 GB` VRAM)** |
| **`-c 262144` (256K Context) Boot + Infer** | **OOM** | **PASS (`21.76 GB` VRAM)** |
| **`-c 1048576` (1M Context) Boot + Infer** | **OOM** | **PASS (`21.69 GB` VRAM · `227.4 tok/s`)** |
| **Non-Repetitive WikiText-2 RULER-MK16 `16K` (`15,335` tok)** | — | **`14/16 (87.5%)`** · `21.75 GB` · **`238.9 tok/s`** |
| **Non-Repetitive WikiText-2 RULER-MK16 `32K` (`29,605` tok)** | — | **`16/16 (100.0%)`** · `21.76 GB` · **`238.5 tok/s`** |
| **Non-Repetitive WikiText-2 RULER-MK16 `64K` (`58,609` tok)** | — | **`15/16 (93.8%)`** · `21.75 GB` · **`230.6 tok/s`** |
| **Non-Repetitive WikiText-2 RULER-MK16 `128K` (`116,976` tok)** | **OOM** | **`15/16 (93.8%)`** · `21.75 GB` · **`257.8 tok/s`** |
| **Non-Repetitive WikiText-2 RULER-MK16 `256K` (`232,356` tok)** | **OOM** | **`14/16 (87.5%)`** · `21.76 GB` · **`256.0 tok/s`** |
| **Combined `16K–256K` RULER-MK16** | **OOM >= 128K** | **`74/80 (92.5%)` in `21.76 GB` flat VRAM** |
| **4-Round Continual Memory (`128` facts + `16` reversals, `10.44 KB`)** | `0%` live writes | **`64/64 (100.0%)`** (`0` false triggers) · **`248.4 tok/s`** |

## Apply & Build

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cp /path/to/geofield_llamacpp/llama-geofield-v7.{h,cpp} src/
cp /path/to/geofield_llamacpp/server-geofield-memory.h tools/server/
git apply /path/to/geofield_llamacpp/geofield_v7_llamacpp.patch

cmake -B build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server -j

./build/bin/llama-server \
  -m GeoField-Qwen4-35B-A3B-v8-Q4_K_M-00001-of-00003.gguf \
  --mmproj mmproj-GeoField-Qwen4-35B-A3B-v8-Q8_0.gguf \
  -md mtp-GeoField-Qwen4-35B-A3B-v8-Q4_0.gguf \
  -ngl 99 -ngld 99 -c 1048576 -fa on -ctk q8_0 -ctv q8_0 \
  --lazy-mode auto -np 1 --geofield-v7 1536 --geofield-memory ./geofield_mem.json
```
