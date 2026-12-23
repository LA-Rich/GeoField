# GeoField × Lumi — Execution-Verified Self-Improvement Flywheel

This document describes the closed-loop, execution-verified self-improvement architecture connecting **Lumi (`resonant-client`)**, the **GEAR Continual Memory Gate (`lumi_geofield`)**, **`GeoField-Qwen4-35B-A3B`** (Fast Home-PC Flagship, `3B` active), and **`GeoField-Kimi-K3.1-Pro-336E v1`** (Workstation Frontier Flagship, `2.8T`-origin carved `E8RM13` + `249 MiB` RLVR LoRA).

---

## 1. The Closed Loop (How Both Models Compound Over Time)

```text
  Real Engineering Work in Lumi (Fast GeoField-Qwen4 + Frontier GeoField-Kimi-v1)
        │
        ▼
  Objective External Verifiers Grade Every Attempt
  (pytest / cargo test / node / compiler / LCB unit tests / GEAR user corrections)
        │
        ├──▶ Fast tier fails 2× consecutively ──▶ Auto-escalates to GeoField-Kimi-v1
        │                                          (or 2-Turn traceback self-repair)
        ▼
  Lumi Flywheel (`lumi_geofield.flywheel`)
  • Automatically scrubs API keys, tokens, and PII
  • Deduplicates and keeps ONLY execution-verified ("gold") passing traces
        │
        ▼
  Single-GPU Overnight "Sleep Cycle" (~$15–$30 per cycle)
  1. Teacher -> Student Cross-Distillation (Stage B4):
     GeoField-Kimi-v1 (2.8T-origin) solves hard multi-file / STEM / coding tasks
     -> verified gold traces consolidate into GeoField-Qwen4 (`3B` active)
  2. Self-Improving RLVR (DAPO + 2-Turn -> 1-Turn Rescue):
     • GeoField-Qwen4 reinforces itself across 6K-unclipped Coding, Science, Math & Polyglot
     • GeoField-Kimi-v1 reinforces itself directly over frozen E8RM13 bytes on 1 GPU!
  3. Frozen-Base WikiText-2 KL Anchor:
     Prevents catastrophic forgetting and locks in general reasoning & language quality
        │
        ▼
  Updated Weights Plug Directly Back Into Lumi (`--lora` 249 MiB or MLX/GGUF)
```

---

## 2. Why This Loop Compounds Without "Model Collapse"

Naive "AI trains on its own text" loops collapse because errors compound across generations. GeoField avoids collapse through **four hard engineering invariants**:

1. **External Reality Is the Only Judge:** Every trajectory entering SFT or RLVR must pass a deterministic verifier — real unit tests (`pytest`, `node`, `cargo test`, isolated LiveCodeBench subprocesses), exact math/science graders, or explicit user confirmation in Lumi. Unverified outputs are discarded.
2. **Frozen-Base KL Anchoring (`WikiText-2`):** Every training round anchors token log-probabilities against the frozen base model (`kl ~ 0.02–0.07`), ensuring general language, vision (`3/3`), and arithmetic (`49 - 35 + 1 = 15`) stay intact.
3. **2-Turn → 1-Turn Self-Debug Internalization:** Whenever a model fails Turn 1 on a hard problem, reads the real error traceback, and passes Turn 2, the verified Turn-2 solution is distilled as a clean 1-turn instinct — converting multi-step debugging into zero-shot intuition.
4. **Teacher Upgradeability (`Single-GPU Frozen-E8RM13 RLVR`):** Because our `kimi_336e_geofield_lora.py` engine trains `645` dense-spine LoRA pairs (`130.4M` params, `249 MiB` `--lora` GGUF) directly over native `1.6875`-bpw `E8RM13` bytes on a single GPU (`226.4 GB` base load, `262.0 GB` peak VRAM), **the `2.8T`-origin teacher itself improves alongside the `3B`-active home-PC student** (`13/16 → 15/16 = 93.75%` Polyglot-16, `+12.50 pp`).

---

## 3. Two-Tier Lumi Harness Amplification

Inside Lumi (`resonant-client` + `lumi_geofield`):
- **Default Fast Tier (`GeoField-Qwen4`, `16–24 GB` GPU / `32 GB` Mac):** Handles ~85–90% of turns at `80–243 tok/s` with 1M context, Vision, MTP, and `40 KB` `GEAR` continual memory.
- **Frontier Tier (`GeoField-Kimi-v1-336E`, `quality_rank=100` in Lumi GeoTier catalog):** Handles explicit Frontier/Plan/Review turns AND **automatic `GEAR_STRATEGY` repeat-failure escalation** when the Fast tier hits `2+` consecutive failing test/compiler turns (with graceful fallback if Frontier is offline).
- **Repeat-Fault Adaptive Voting (`POST /geofield/vote`):** Uses `GEAR_STRATEGY` source doubt statistics (`-18.47%` verified error reduction under persistent faulty sources) to weight conflicting signals cleanly.

---

## 4. Honest Scientific Boundaries

To be 100% transparent about what this system is — and is not:
- **Strongest in verifiable domains:** Software engineering, debugging, compilers, test suites, math, SQL, DevOps, and structured tool use have objective pass/fail verifiers where the loop compounds reliably. Subjective taste (creative writing, design judgment) still requires human feedback.
- **Curriculum saturation is real:** Once a model reaches `93–95%+` on a fixed benchmark, RLVR contrast dries up (`[1, 1, 1, 1]`). Continued compounding depends on fresh, harder real-world tasks — which everyday Lumi engineering sessions naturally provide.
- **Zero benchmark leakage:** All training splits (`LiveCodeBench v1–v5`, `SuperGPQA Science` deduped against GPQA-Diamond, `DAPO-Math-17k` deduped against AIME 24/25, and `Polyglot-32` train split) are strictly disjoint from held-out evaluation suites (`AIME 24/25`, `GPQA-Diamond 198`, `LCB-v6 80`, `Polyglot-16`).
