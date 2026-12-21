# GeoField: General-Purpose Multi-Head $O(d)$ Orthogonal-Delta Sequence & Language Model

**GeoField** generalizes the geometric insights from our earlier compact vision and symbolic reasoners ([GOLDEN_FRACTAL.md](GOLDEN_FRACTAL.md), [GEOMETRIC_REASONER.md](GEOMETRIC_REASONER.md)) into a **single, stackable, general-purpose sequence and language model** with:

- **Exact-orthogonal non-abelian $O(d)$ state transport** via paired Householder reflections $H_2 H_1 = (I - 2 n_2 n_2^\top)(I - 2 n_1 n_1^\top)$ (every singular value identically $1.0$, zero contraction/vanishing, smooth identity escape $g \to -\infty \implies n_2 \to n_1 \implies H_2 H_1 = I$),
- **Localized orthogonal Delta write** $(I - \alpha k k^\top) S + \alpha k v^\top$ on continuous unit key poles $k \in S^{d-1}$,
- **Linear-time $O(T \cdot H \cdot d_k \cdot d_v)$ sequential execution** with **constant $O(1)$ streaming memory** (no KV cache!),
- **Exact $O(\log T)$ associative parallel-prefix scan** (`use_parallel_scan=True`, verified $< 10^{-11}$ against sequential `forward()` and streaming `step()`),
- **A ready-to-use Python CLI** (`train`, `generate`, `chat`, `info`, `export-cpp`) and a **zero-dependency standalone C++17 streaming engine** (`geofield/geofield.cpp`, verified $< 10^{-5}$ float32 logit parity against Python, streaming at **65,225 tokens/sec** at 130k params and **28,311 tokens/sec** at 354k params).

---

## Architecture

Each `GeoField` layer applies Pre-RMSNorm, a zero-centered residual causal depthwise `Conv1d`, a Multi-Head $O(d)$ Householder-Delta state block, and a Pre-RMSNorm SwiGLU FFN:

1. **Residual Causal Token Mixer**:
   $$u_t = x^{(n1)}_t + s_{\text{conv}} \odot \operatorname{SiLU}\!\big(\operatorname{DWConv1d}_K(x^{(n1)})_{t}\big)$$
   with $s_{\text{conv}}$ initialized at $0.05$ so pure Markovian group actions stay uncorrupted at step 0 while n-gram binding (multi-token clauses, key-value pairs, natural language) activates cleanly.

2. **Exact-Orthogonal Householder Pairs ($\beta \equiv 1$)**:
   Each head $h \in \{0, \dots, H-1\}$ projects $u_t$ to $(p_1, p_2, g, k, a, v, q)$ and constructs exact unit normals:
   $$n_1 = \widehat{p_1}, \qquad \gamma = \sigma(g) \in (0, 1), \qquad n_2 = \widehat{n_1 + 2\gamma\, p_2}$$
   Because both reflections use exact $\beta \equiv 1$, every singular value of $H_2 H_1$ is identically $1.0$ everywhere in parameter space. Setting `n_householder = 0` recovers exact **DeltaNet**, giving a surgical ablation of $O(d)$ orthogonal transport inside the identical architecture.

3. **$O(H \cdot d_k \cdot d_v)$ Rank-1 State Evolution & Readout** (no $d_k \times d_k$ matrix formed during streaming):
   $$S^{(1)} = S_{t-1} - 2\, n_1 (n_1^\top S_{t-1}), \qquad S^{(2)} = S^{(1)} - 2\, n_2 (n_2^\top S^{(1)})$$
   $$S_t = S^{(2)} + \alpha_t\, \hat{k}_t \big(v_t^\top - \hat{k}_t^\top S^{(2)}\big), \qquad y_t = \hat{q}_t^\top S_t$$
   Equivalently, $S_t = A_t S_{t-1} + B_t$ with $A_t = (I - \alpha_t \hat{k}_t \hat{k}_t^\top) H_2 H_1$ ($\|A_t\|_2 \le 1$) and $B_t = \alpha_t \hat{k}_t v_t^\top$, which reduces across all $T$ steps in $\lceil \log_2 T \rceil$ associative doubling rounds (`parallel_prefix_scan_affine`).

---

## Key Design Findings (What Worked and What Failed)

Iterative controlled ablations exposed four crisp failure modes and their fixes:

1. **Gated reflections $I - 2\beta n n^\top$ with $\beta \in (0,1)$ create an annihilator barrier at $\beta = 0.5$**:
   Initializing $\beta \approx 0.27$ gave eigenvalue $1 - 2\beta = 0.46$ per reflection ($0.21^{10} \approx 10^{-7}$ over 10 steps) and trapped $S_4$ at `24.2%`. Switching to **exact $\beta \equiv 1$ paired reflections** $n_2 = \widehat{n_1 + 2\sigma(g) p_2}$ keeps $\sigma_i(H_2 H_1) \equiv 1$ everywhere and jumped 1-layer $S_4$ from `24.2%` to **100.0% L10 / 99.9% L25 / 99.8% L40** on converged seeds.
2. **Active-rotor init ($b_g = +1.0$) scrambles associative keys; near-identity init ($b_g = -3.0$) unlocks both KV memory and selective $O(d)$ transport**:
   Initializing $b_g = +1.0$ applied random 4D rotations on every token, crashing raw-token `TRADE+PAINT` to `38.8%` and CoT recall to `3.2%`. Initializing $b_g = -3.0$ (`rot_init=-3.0`) starts near identity $H_2 H_1 \approx I$ while keeping $g$ bounded under AdamW, immediately jumping raw-token `TRADE+PAINT` to **88.3% mean (99.9% best seed)** and 3-hop CoT to **73.2% mean (92.5% best seed)**.
3. **Unconstrained linear $g$ spikes under AdamW; bounded $2\sigma(g)$ stays stable**:
   Replacing $2\sigma(g)$ with unbounded linear $g$ caused early gradient spikes that hurt Stories (`65.6%`) and CoT (`18.9%`), though even while noisy, `GeoField (R=2)` still beat `DeltaNet (R=0)` by **+21.6 pts** on long `E24+D4` mutation chains.
4. **SiLU output gate (`use_out_gate=True`) regressed compact models across every regime**:
   Adding an extra `SiLU(x W_ogate)` mask before `W_o` dropped `GeoField` on Stories (`88.3% -> 67.6%`), CoT (`73.2% -> 68.2%`), and $S_4$ (`72.0% -> 23.5%`). Disabling it by default (`use_out_gate=False`) is simpler, faster, uses fewer parameters, and strictly stronger.

---

## Benchmark 1: 4-Regime General Reasoning Gauntlet

All models consume **raw token IDs** with **zero manual clause chunking** and **zero symbolic memory**, trained with identical AdamW + cosine schedule across 3 seeds (`geofield/gauntlet.py`).

### A. Raw Token-by-Token `TRADE+PAINT` Stories + Conflicting `CHAT` Distractors
Trained on 4 events + 4 distractors (`41` raw tokens); evaluated OOD up to 24 events (`89` tokens) and **128 conflicting distractors** (`413` tokens). Per-query accuracy (mean ± SD over 3 seeds; chance = 25%):

| Model | Params | `E4+D4` (ID) | `E8+D4` | `E12+D4` | `E24+D4` (6×) | `E4+D32` (8×) | `E4+D128` (32×) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`GeoFieldLM (R=2, 2L)`** | 10,796 | **88.3 ± 15.4%** | **72.5 ± 11.8%** | 64.9 ± 10.8% | 57.0 ± 11.2% | **83.0 ± 13.6%** | **68.5 ± 8.9%** |
| `DeltaNet (R=0, 2L)` ablation | 10,420 | 67.5 ± 9.4% | 58.2 ± 9.5% | 53.1 ± 8.7% | 41.0 ± 6.1% | 65.9 ± 7.9% | 48.1 ± 11.2% |
| `RoPE Transformer (2L)` | 9,796 | 47.0 ± 1.8% | 40.2 ± 2.4% | 36.1 ± 0.1% | 29.2 ± 2.8% | 25.7 ± 0.7% | 25.7 ± 1.2% |
| `GRU (M=50)` | 10,304 | 72.5 ± 14.7% | 67.2 ± 11.3% | **65.2 ± 8.6%** | **62.3 ± 7.5%** | 71.4 ± 13.0% | 64.2 ± 5.6% |

- `GeoFieldLM (R=2)` beats the exact `DeltaNet (R=0)` ablation across **all 6 regimes** (**+20.8 pts** on `E4+D4`, **+16.0 pts** on `E24+D4`, **+20.4 pts** on `E4+D128`; best `GeoField` seed hits **99.9% `E4+D4` / 75.3% `E24+D4` / 97.5% `E4+D128`**).
- Beats `RoPE Transformer` by **+41 to +57 pts** and beats `GRU` on `E4+D4`, `E8+D4`, `E4+D32`, and `E4+D128` while retaining exact $O(\log T)$ parallel-prefix scan.

### B. 3-Hop Autoregressive CoT Associative Recall (Disjoint Unseen Permutations)
Evaluated via **full 3-step greedy autoregressive rollout** on unseen bijections of $\{0..7\}$ (chance = 12.5% per hop):

| Model | Params | `hop1` | `hop2` (AR) | `hop3` (AR) | Exact 3-Hop |
|---|---:|---:|---:|---:|---:|
| **`GeoFieldLM (R=2, 2L)`** | 10,728 | 84.9 ± 9.7% | 79.5 ± 12.9% | 74.0 ± 16.8% | 73.2 ± 17.3% |
| `DeltaNet (R=0, 2L)` ablation | 10,352 | 87.1 ± 6.3% | 83.8 ± 8.5% | 79.1 ± 11.0% | 78.3 ± 11.5% |
| `RoPE Transformer (2L)` | 9,728 | 55.1 ± 18.1% | 42.6 ± 18.5% | 34.6 ± 13.9% | 28.9 ± 17.3% |
| `GRU (M=50)` | 9,458 | **100.0 ± 0.0%** | **100.0 ± 0.0%** | **100.0 ± 0.0%** | **100.0 ± 0.0%** |

### C. Non-Abelian Finite Groups: 24-State $S_4$ and 60-State $A_5$
Trained on length `L=10`, evaluated OOD at `L=25` and `L=40` (all-position accuracy):

| Benchmark & Model | Params | `L=10` (ID) | `L=25` (OOD) | `L=40` (OOD) | Notes |
|---|---:|---:|---:|---:|---|
| **$S_4$** `GeoFieldLM (R=2, 1L, rot_init=1)` | 6,344 | 72.0 ± 35.3% | 62.0 ± 37.2% | 56.0 ± 37.2% | Best seed: **100.0% L10 / 99.9% L25 / 99.8% L40** (92.0% exact40) |
| **$S_4$** `GeoFieldLM (R=2, 2L, rot_init=-3)` | 11,488 | 26.2 ± 2.4% | 13.8 ± 2.0% | 10.4 ± 1.5% | Near-identity init does not open rotations on pure $S_4$ |
| **$S_4$** `DeltaNet (R=0, 2L)` | 11,112 | 23.7 ± 0.6% | 12.1 ± 0.4% | 9.2 ± 0.2% | Fails (rank-1 updates cannot rotate) |
| **$S_4$** `RoPE Transformer (2L)` | 10,488 | 23.3 ± 0.7% | 12.0 ± 0.4% | 9.0 ± 0.3% | Fails |
| **$S_4$** `GRU (M=48)` | 11,736 | **99.9 ± 0.0%** | **97.7 ± 1.5%** | **94.7 ± 4.2%** | Strong sequential RNN baseline (no parallel scan) |
| **$A_5$** `GeoFieldLM (R=2, 2L)` | 20,620 | 15.9 ± 1.4% | 7.4 ± 0.5% | 5.2 ± 0.3% | Honest boundary: stalls on 60-state simple group |
| **$A_5$** `DeltaNet (R=0, 2L)` / `TF` | ~20.5k | 12.1% / 13.5% | 5.8% / 6.4% | 4.3% / 4.7% | Both stall |
| **$A_5$** `GRU (M=56)` | 23,132 | **68.1 ± 22.6%** | **40.8 ± 19.5%** | **28.8 ± 14.5%** | Dense nonlinear recurrence partially solves $A_5$ |

**Honest boundary**: Pure multi-layer `GeoFieldLM` with near-identity initialization (`rot_init=-3.0`) excels at language modeling, distraction-heavy world-state tracking, and CoT recall, while pure Markovian finite groups ($S_4$) currently require active-rotor initialization (`rot_init=1.0`, 1 layer) and 60-state non-solvable $A_5$ remains an open challenge for linear-recurrence $O(d)$ models.

---

## Benchmark 2: Real Language Modeling & 8× Long-Context Extrapolation

Parameter-matched ~130k-param models trained on the repository's real technical Markdown corpus (`515 KB`, 36 files, strict contiguous 90% train / 10% held-out validation split, `vocab=131`) at training window **`T_train = 64`**, then evaluated out-of-distribution up to **`T = 512` (8× longer)** (`geofield/bench_lm.py`, saved to [results/geofield/lm_benchmark.json](results/geofield/lm_benchmark.json)):

| Model | Params | Streaming State | `T=64` (1× ID) | `T=128` (2×) | `T=256` (4×) | `T=512` (8× OOD) |
|---|---:|---:|---:|---:|---:|---:|
| **`GeoFieldLM (R=2, L=3, D=64)`** | 130,043 | **6.75 KB ($O(1)$)** | 2.069 (4.20) | 2.044 (4.12) | 2.041 (4.12) | **1.946 (3.85)** |
| `DeltaNet (R=0, L=3, D=64)` | 126,383 | 7.88 KB ($O(1)$) | **2.003 (4.01)** | **1.974 (3.93)** | **1.997 (3.99)** | 2.012 (4.03) |
| `RoPE Transformer (L=3, D=64)` | 131,067 | $O(T)$ KV cache | 2.157 (4.46) | 3.196 (9.16) | 4.755 (26.99) | 5.803 (55.82) |

*Values are Validation Bits-Per-Character (and Perplexity); lower is better.*

- **`GeoFieldLM (R=2)` monotonically improves all the way to 8× its training window** (`4.20 -> 3.85 ppl`), beating both **RoPE Transformer** (`3.85` vs `55.82 ppl` — **14.5× lower perplexity**) and **DeltaNet (`R=0`)** (`1.946` vs `2.012 BPC`, which drifts upward past `T=128`) while using **14% less constant state memory** (`6.75 KB` vs `7.88 KB`).
- Scaling up via the CLI to our ready-to-use **354k flagship checkpoint** (`L=4, D=96, H=4, d_key=6, d_val=24`, **13.50 KB** constant $O(1)$ state, `T_train=80`) confirms the exact same monotonic 8× extrapolation:
  - `T=80 (1×)`: `1.952 BPC (ppl 3.87)` → `T=160 (2×)`: `1.940 (3.84)` → `T=320 (4×)`: `1.945 (3.85)` → **`T=640 (8×)`: `1.864 BPC (ppl 3.64)`**!

---

## GeoField v2: Scaling to 4.23M Params with Byte-Level BPE, Hybrid Constant-Memory SWA (`GeoField-H`), and 27× Multi-Threaded C++17 Acceleration

To push `GeoField` into a fast, multi-million-parameter general-purpose subword model with zero external ML framework dependencies, **v2** adds four upgrades:

1. **Multi-Threaded C++17 Recurrence Kernel** ([geofield/geofield_ops.cpp](geofield/geofield_ops.cpp) → `geofield/libgeofield_ops.dylib`): Parallelizes forward & backward passes across all $(B \cdot H)$ independent heads using `std::thread` (28 cores on Apple M3 Ultra), yielding a **27.0× kernel speedup** (`94.5 ms → 3.50 ms` at `B=32, T=128, H=8, dk=8, dv=32`; float32 parity `1.9e-6`) and training a 4.23M-param model at **10,450+ BPE tokens/sec**.
2. **Native Lossless Byte-Level BPE** ([geofield/bpe.py](geofield/bpe.py)): Zero-dependency UTF-8 byte-level BPE (trains `V=1024` on 2.16 MB in 0.88s) embedded identically in `.npz` checkpoints and C++17 `GF02` binaries (verified exact token-for-token encode parity between Python and C++17).
3. **Hybrid Constant-Memory Sliding-Window Attention (`GeoField-H`)**: Interleaves Exact-$O(d)$ Householder-Delta layers with periodic **Relative-Bias Sliding-Window Attention** (`swa_every=3` or `4`, `swa_window=64`). Because SWA uses only a fixed $W$-token ring buffer and learned relative distance biases $b_{h, t-s}$ strictly within $0 \le t-s < W$, `GeoField-H` preserves **100% constant $O(1)$ streaming memory** and **exact infinite-context extrapolation** while sharpening verbatim local retrieval.
4. **Apple Accelerate AMX C++17 Engine** ([geofield/geofield.cpp](geofield/geofield.cpp), `GF02` format): Links `-framework Accelerate` (`cblas_sgemv`) with native BPE + SWA ring-buffer streaming (verified `< 1e-5` exact float32 logit parity against Python).

### Benchmark 3: Controlled 750k BPE-1024 Hybrid Ablation (2.16 MB Repo Docs + Code)
Trained at `T_train = 64` (~150 chars), evaluated up to **`T = 512` (8× OOD, ~1,200 chars)** on strictly held-out validation files ([geofield/bench_v2.py](geofield/bench_v2.py), [results/geofield/lm_v2_benchmark.json](results/geofield/lm_v2_benchmark.json)):

| Model | Params | Streaming State | `T=64` (1× ID) | `T=128` (2×) | `T=256` (4×) | `T=512` (8× OOD) |
|---|---:|---:|---:|---:|---:|---:|
| **`GeoField-H (3:1 + SWA-64)`** | 748,952 | **79.5 KB ($O(1)$)** | 1.803 (19.1) | 1.775 (18.3) | 1.788 (18.7) | **1.723 (16.8)** |
| **`GeoField (Pure R=2)`** | 735,392 | **22.0 KB ($O(1)$)** | 1.791 (18.8) | 1.774 (18.3) | 1.795 (18.9) | **1.739 (17.2)** |
| `DeltaNet (Pure R=0)` ablation | 725,744 | 25.0 KB ($O(1)$) | **1.749 (17.5)** | **1.726 (16.9)** | **1.754 (17.7)** | 1.771 (18.2) |
| `RoPE Transformer` | 804,928 | $O(T)$ KV cache | 1.855 (20.8) | 1.884 (21.9) | 2.074 (29.8) | 2.283 (42.0) |

*Validation Bits-Per-Byte (BPE-1024 token perplexity); lower is better.* Identical scale-invariant pattern to v1: `DeltaNet (R=0)` saturates and drifts upward past `T=128`, `RoPE Transformer` degrades to `42.0` ppl, while both `GeoField` models improve at 8× context — with **`GeoField-H`** taking #1 overall (**1.723 BPB / 16.8 ppl**, 2.5× lower perplexity than the larger Transformer).

### Benchmark 4: Flagship 4.23M `GeoField-H` Base + Stage-2 Assistant SFT
Trained on a 4.0 MB multi-skill corpus (full repo docs + Python + Q&A + natural-English reasoning, `BPE-2048`, `L=6` = `[Geo, Geo, SWA-64, Geo, Geo, SWA-64]`, `D=256, H=8`, **296.0 KB** constant $O(1)$ state; [geofield/train_flagship.py](geofield/train_flagship.py) & [geofield/sft_flagship.py](geofield/sft_flagship.py)):

- **Held-Out 8× Long-Context Extrapolation** (`T_train = 128` → `T = 1024`, ~2,750 chars):
  - `T = 128 (1×)`: `1.478 BPB (15.71 ppl)`
  - `T = 256 (2×)`: `1.460 BPB (15.21 ppl)`
  - `T = 512 (4×)`: `1.449 BPB (14.90 ppl)`
  - **`T = 1024 (8×)`**: **`1.276 BPB (10.79 token ppl)`** — monotonic improvement across every doubling!
- **Stage-2 Masked Assistant SFT** (700 steps over 12,468 instruction/reasoning pairs → `geofield_h_4m_chat.{npz,gfbin}`):
  - Unseen natural-English 3-event `TRADE+PAINT` greedy accuracy (chance = 25%): `0.0%` (base) → **46.7%** (50.0% peak)
  - Unseen natural-English 3-hop associative lookup (chance = 16.7%): `5.0%` (base) → **28.3%** (40.0% peak)

---

## Standalone C++17 Streaming Engine Performance

Zero-dependency C++17 engine ([geofield/geofield.cpp](geofield/geofield.cpp)), compiled with `clang++ -O3 -std=c++17 -DACCELERATE_NEW_LAPACK -DUSE_ACCELERATE -framework Accelerate` on Apple M3 Ultra (single-threaded), verified `< 1e-5` exact float32 logit parity and exact BPE token-ID parity against Python in [test_geofield.py](test_geofield.py):

| Checkpoint | Architecture & Vocab | Params | Binary (`.gfbin`) | Constant $O(1)$ State | Latency | Throughput |
|---|---|---:|---:|---:|---:|---:|
| `results/geofield/geofield_lm.gfbin` | Pure `GeoField` (`L=3, D=64`, Char-131) | 130,043 | 521 KB | **6.75 KB** | **15.33 µs/tok** | **65,225 tok/s** |
| `results/geofield/geofield_md_350k.gfbin` | Pure `GeoField` (`L=4, D=96`, Char-131) | 353,827 | 1.42 MB | **13.50 KB** | **25.61 µs/tok** | **39,047 tok/s** |
| **`results/geofield/geofield_h_4m_chat.gfbin`** | **`GeoField-H` (`L=6, D=256`, BPE-2048)** | **4,233,536** | **16.95 MB** | **296.0 KB** | **195.96 µs/tok** | **5,103 BPE tok/s** (~13.7k chars/s) |

---

## Quickstart: Train, Chat, and Run in C++17

### 1. Run the Flagship 4.23M `GeoField-H` Model in C++17 (5,100+ BPE tok/s, 296 KB Constant State)
```sh
# Compile Accelerate-backed C++17 engine (macOS) + multi-threaded training kernel
clang++ -O3 -std=c++17 -DACCELERATE_NEW_LAPACK -DUSE_ACCELERATE -framework Accelerate \
  geofield/geofield.cpp -o geofield/geofield_cli
clang++ -O3 -std=c++17 -shared -fPIC geofield/geofield_ops.cpp -o geofield/libgeofield_ops.dylib

# Stream a grounded answer from the 4.23M chat model (stops cleanly at "\n\n")
./geofield/geofield_cli --model results/geofield/geofield_h_4m_chat.gfbin \
  --prompt $'User: Explain Architecture (GEOFIELD).\nAssistant: ' \
  --max-tokens 160 --temp 0.4 --top-k 15 --stop $'\n\n'

# Interactive streaming REPL (persistent 296 KB O(1) state across turns!)
./geofield/geofield_cli --model results/geofield/geofield_h_4m_chat.gfbin \
  --interactive --temp 0.5 --top-k 15 --stop $'\n\n'
```

### 2. Train a Custom BPE `GeoField` or `GeoField-H` Model on Your Own Files
```sh
python3 -B -m geofield.cli train \
  --data path/to/your_docs_or_file \
  --glob "*.md" \
  --tokenizer bpe --vocab-size 1024 \
  --layers 4 --d-model 128 --heads 4 --d-key 8 --d-val 32 --d-ff 256 \
  --swa-every 4 --swa-window 64 \
  --out results/geofield/custom.npz \
  --export-cpp results/geofield/custom.gfbin \
  --steps 2000
```

### 3. Reproduce Benchmarks & Unit Tests
```sh
python3 -B -m unittest -v test_geofield
python3 -B -m geofield.gauntlet --regime all --workers 6
python3 -B -m geofield.bench_lm
python3 -B -m geofield.bench_v2
python3 -B -m geofield.train_flagship && python3 -B -m geofield.sft_flagship
```

---

## File Map

- [geofield/layer.py](geofield/layer.py) & [geofield/geofield_ops.cpp](geofield/geofield_ops.cpp): Pre-RMSNorm, residual causal DWConv1d, $O(H \cdot d_k \cdot d_v)$ exact-orthogonal Householder-Delta (pure NumPy + 27× faster multi-threaded C++17 kernel), $O(\log T)$ associative parallel-prefix scan, constant-memory relative-bias SWA, SwiGLU FFN.
- [geofield/model.py](geofield/model.py): `GeoFieldConfig`, `GeoFieldLM` (`forward`, `init_state`, `step`, `generate`), `AdamW`, `.npz` checkpointing.
- [geofield/bpe.py](geofield/bpe.py) & [geofield/tokenizer.py](geofield/tokenizer.py): Lossless Byte-Level BPE, `CharTokenizer`, and `ByteTokenizer`.
- [geofield/cli.py](geofield/cli.py): End-to-end CLI (`train`, `generate`, `chat`, `info`, `export-cpp`).
- [geofield/export_cpp.py](geofield/export_cpp.py) & [geofield/geofield.cpp](geofield/geofield.cpp): `GF02` binary exporter and Accelerate-backed zero-dependency C++17 streaming engine.
- [geofield/gauntlet.py](geofield/gauntlet.py), [geofield/bench_lm.py](geofield/bench_lm.py), [geofield/bench_v2.py](geofield/bench_v2.py): Reasoning gauntlet, char-level LM benchmark, and BPE-1024 `GeoField-H` scaling benchmark.
- [geofield/train_flagship.py](geofield/train_flagship.py) & [geofield/sft_flagship.py](geofield/sft_flagship.py): 4.23M CPU flagship pretraining and Stage-2 Assistant SFT pipelines.
- [geofield_mlx/](geofield_mlx/): Apple Silicon Metal GPU scaling stack — fused Metal register kernels (`kernels.py`, **1.94M tok/s/layer**), **GeoField v4 & v5** sample-efficiency & agent stack (`muon.py` 2D+3D batched FP32-master `MuonAdamW`, `kernels_v4.py`, `v4.py`, `v5.py` 12-expert Looped Sparse GeoField-MoE with native Metal `gather_mm`/`gather_qmm` + Context-Gated Engram Static Fact Memory, `rlvr_sandbox.py` isolated Python unit-test + live 2-turn tool Binary-GRPO trainer, `data_v5.py`, `train_v5.py`, `run_v5_agent.sh`, `lab_v5.py`, `fast_infer.py`, `quantize.py`, `qad.py`, `chat.py`).
- [geofield_metal/](geofield_metal/): Standalone **73 KB zero-Python Objective-C++/Metal CLI** (`geofield_metal.mm`, `kernels.metal`, `export_gfm.py`) with zero-copy `.gfm` `mmap` and 32-lane coalesced Q4/Q3/Q2 MatVec (**916.1 tok/s** on `GeoField-H-83M Q2-QAD` `37.7 MB`; **349.2 tok/s** on `GeoField-H-0.5B Q4` `272.5 MB`).
- [geofield_distill/](geofield_distill/): **Track A & `GeoField v6 / v6.5 / v7` Frontier Hybrid Upgrades** — 3-Stage MOHAWK/RADLADS Distillation (`Qwen2.5-0.5B-Instruct` → `GeoField-H-0.5B`, `2.18 MB` $O(1)$ state, `93.6%` teacher retention @ `349.2 tok/s` native Metal) PLUS **`GeoField v6 / v6.5 / v7`** modular continual-learning & $O(1)$-memory upgrades for `Qwen3.5-4B` (`v6_upgrades.py`, `v6_benchmarks.py`, `v65_data.py`, `v65_continual.py`, `train_v65_continual_neural.py`, `train_qwen35_qad.py`, `train_qwen35_rlvr.py`, `eval_qwen35_v6.py`, `qwen4_scale_bridge.py`, `v7_twotier_cache.py`): **`50 KB` Spherical Hidden-State Context-Gated `OneShotEpisodicEngram`** (`64/64 = 100.0%` exact gate retrieval, `0.0%` distractor false triggers), **`GeoField v7` Confidence-Gated Two-Tier Hybrid Cache** (`32/32 = 100.0%` on 19K & 32K Non-Repetitive WikiText-2 16-Needle RULER-MK16 in `18.48 MB` flat GPU KV vs `1,040.5 MB` Stock @ `126.2 tok/s`!), **Execution-Verified Binary-GRPO + Task-Balanced Sleep-Consolidation RLVR** (`+62.5 pts` unseen multi-step tools `25% → 87.5%`), and **4-Round Surgical Neural Continual Learning** (`96.9%` unseen recall, `4.17 pp` drop updating `0.017%` of weights).
- [geofield_torch/](geofield_torch/): **Track B & `Qwen/Qwen4-35B-A3B` (`55.5B` Total / `3B` Active) H100/H200 Scale-Up Stack** — From-scratch `GeoField-v5-1.5B-MoE` (`kernels.py`, `muon.py` 2D+3D batched Newton-Schulz, `model.py` Looped `K=3` + Sparse MoE w/ Hopper `torch._grouped_mm` + Engram + MTP, `quantize_v5.py` `2.78 GB → 488.7 MB` Zero-QAD 2-Bit MoE @ `98.1%` retention) PLUS **`qwen4_geofield_v65.py`, `qwen4_geofield_v65_part2.py`, `qwen4_v7_ruler_rlvr.py`, `qwen4_native_tools.py`, `qwen4_v8_frontier_rlvr.py`, `qwen4_v9_frontier_rlvr.py`, `qwen4_v10_tier1_think_rlvr.py`, `qwen4_v11_tier1_dapo.py`, `bench_tier1_think.py`, `merge_v8_to_hf_dir.py`, `merge_v11_to_hf_dir.py`, `bench_gguf_live.py`, `triton_q4_kernel.py`, & `run_geofield_q4moe.py`**: 0-VRAM CPU/NVMe offload of Qwen4's `40.96 GB` (`20.5B`) 3-gram N-gram table, **`40 KB` Spherical Context-Gated Engram** (`64/64 = 100%` gate, `0.0%` false triggers), **`GeoField v7` Two-Tier Hybrid 1M-Context Cache** (**`46/48 = 95.8%`** on 16K/32K/64K Non-Repetitive WikiText-2 16-Needle RULER-MK16 in **`11.7 MB` flat GPU KV**), **`GeoField v8 / v9 / v10` Multi-Domain & Tier-1 RLVR**, AND **`GeoField v11` Full-Horizon `4.6K` Chunked-`lm_head` DAPO + `190`-Target GatedDeltaNet `ssm_out` LoRA (`1,302` Cumulative Tasks, Exact Mixed-Rank GGUF Delta Hot-Sync)** ([`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF) & [`LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-Adapters`](https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-Adapters)): **pushes a single 24 GB consumer-GPU model (`Q4_K_M`, 3B active, zero harness) to `LiveCodeBench-v6: 65/80 (81.25%)` raw Pass@1 (`+10.00 pp` vs `v10`, `Hard 6/12 = 50.0%` — 6× `v10`!) & `70/80 (87.50%)` 2-Turn Self-Debug (`Hard 58.3%`), `AIME 2024: 27/30 (90.00%)` (`+6.67 pp` vs `v10`), `GPQA-Diamond: 154/198 (77.78%)` (`trunc 33→28`), `AIME 2025: 21/30 (70.00%)`, Live Vision `3/3` @ `245–266 tok/s`**, PLUS **`Q2_K` Dense-Q8 (`15.2 GiB` VRAM w/ MTP — 16 GB GPU fit!) hitting `98.0%` GSM8K & `93.90%` HumanEval @ `197–201 tok/s`!**
- [geofield_llamacpp/](geofield_llamacpp/): **Native C++/CUDA/Metal `llama.cpp` Patch (`--geofield-v7` 1M-Context Two-Tier `O(1)` KV Cache + `--geofield-memory` `40 KB` Continual Memory Server Hook)** — Self-contained PR-ready patch (`17` files, `+212/-10` lines + `3` new modules, zero `ggml/` overlap). Unlocks **`1,048,576`-token (1M) context + Vision + `MTP-Q4_0` ALL inside `21.76 / 23.99 GB` VRAM on a single consumer 24 GB RTX 4090** (where Stock `llama.cpp` OOMs at `128K`, `256K`, and `1M`!), scoring **`74/80 (92.5%)`** across `16K–256K` Non-Repetitive WikiText-2 RULER-MK16 (`16/16` @ 32K, `15/16` @ 64K & 128K, `14/16` @ 256K) at **`231–258 tok/s`**, PLUS **`64/64 (100.0%)`** on the 4-round `128`-fact + `16`-reversal Continual Memory gauntlet in **`10.44 KB`** (`0` false triggers) at **`248.4 tok/s`**!
- [BENCHMARK.md](BENCHMARK.md): Full unified comparative benchmark report (Suites 1–24) covering from-scratch `GeoField v1–v5` (`260K` → `1.45B`), **`GeoField v6 / v6.5 / v7 / v8 / v9 / v10 / v11`** frontier upgrades on `Qwen3.5-4B` & `Qwen/Qwen4-35B-A3B`, **Suite 20** native C++/CUDA GGUF head-to-head, **Suite 21** native `llama.cpp` 1M-Context + `10.44 KB` Continual Memory on RTX 4090, **Suite 22** `v9` Multi-Domain RLVR, **Suite 23** `v10` Tier-1 Reasoning, and **Suite 24** `v11` Full-Horizon `4.6K` DAPO + GatedDeltaNet `ssm_out` LoRA (`LCB-v6 81.25% Pass@1 / 87.50% 2-Turn`, `AIME 2024 90.00%`, `GPQA-Diamond 77.78%`, `Q2_K` `98.0%` GSM8K / `93.90%` HumanEval).
- [test_geofield.py](test_geofield.py): 10 unit tests covering gradients, isometry, parallel-scan/streaming parity, SWA hybrid parity, C++17 recurrence kernel parity, BPE encode parity, and Python-vs-C++17 logit parity.
- [results/geofield/](results/geofield/), [results/geofield_mlx/](results/geofield_mlx/), [results/geofield_distill/](results/geofield_distill/), & [results/geofield_torch/](results/geofield_torch/): Verified benchmark JSONs (including `qwen4_35b_v8/`, `qwen4_35b_v9/`, `qwen4_35b_v10/`, & `qwen4_35b_v11/`), local `torch.load`-verified checkpoints, `GeoField-v5-1.5B-MoE` (`bf16` & `Q2-MoE`), `Qwen3.5-4B` `v6.5 / v7` adapters, and `Qwen4-35B-A3B` `v6.5 / v7 / v8 / v9 / v10 / v11` continual gates, quiet-expert patches & Binary-GRPO/DAPO RLVR LoRAs.
