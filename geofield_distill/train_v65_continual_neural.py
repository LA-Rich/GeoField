"""
GeoField v6.5 Upgrade B: 4-Round Sequential Neural Continual Learning Controlled Ablation
on Qwen3.5-4B (synthesizing GEAR_CONTINUAL.md Studies 1 & 2 into GeoField v6).

Compares 3 controlled arms across 4 sequential rounds (8 new bindings/round = 32 total,
6 training phrasings + 2 held-out unseen phrasings per binding, ZERO external Engram lookup
— pure neural weight continual learning inside top-8-layer FP32-master LoRA sleeping adapters):

  Arm 1 — `no_replay_naive`:
      Sequential fine-tuning with no prior replay and no native KL anchor.
  Arm 2 — `narrow_top25_replay`:
      Rehearses only the hardest 25% of prior bindings (leaves 75% unprotected) + light 0.1x KL.
  Arm 3 — `geofield_v65_full_hard_3xKL`:
      Combines BOTH GEAR_CONTINUAL.md breakthroughs into GeoField v6:
        (1) 100% Full-Coverage rehearsal across ALL previously learned bindings,
        (2) Dynamic per-binding Highest-Loss Variant Selection (re-scores phrasing variants
            of every earlier binding every `rescore_every` steps and practices the hardest variant),
        (3) 3.0x Top-32 Native-Distribution Teacher-Logit KL Anchor on WikiText-2 TRAIN tokens
            to lock held-out WikiText-2 TEST perplexity drift near 0.00%!

Metrics reported per round & overall (matching GEAR_CONTINUAL.md's exact rigor):
  - Immediate Acquisition Accuracy (held-out unseen phrasings, evaluated right after each round)
  - Final Accuracy after Round 4 (held-out unseen phrasings across all 32 bindings)
  - Earlier Groups' Forgetting Drop (pp drop from acquisition to Round 4 on Rounds 1-3)
  - Individual Previously Correct Answers Lost vs Recovered
  - Held-Out WikiText-2 4K Native Perplexity % Change vs Untouched Stock Qwen3.5-4B
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from geofield_distill.v6_upgrades import (
    QuantizedLoRALinear,
    attach_lora_adapters,
    build_chat_prompt,
    generate_text,
    set_lora_enabled,
)


# =============================================================================
# 1. 4-ROUND INTERFERENCE-HEAVY NEURAL CONTINUAL TASK (32 BINDINGS, 8/ROUND)
# =============================================================================

SECRET_CODES = ["EMERALD", "COBALT", "CRIMSON", "AMBER", "SILVER", "VIOLET", "OBSIDIAN", "IVORY"]

ROUND_MODULES = [
    ["nexus_auth", "pulse_sync", "drift_gate", "flux_ring", "vault_idx", "prism_log", "spark_bus", "orbit_mux"],
    ["quill_map", "ridge_key", "shore_net", "torch_vec", "umbra_tag", "verge_pod", "wisp_hub", "zephyr_io"],
    ["anvil_rpc", "brine_ctl", "crest_mem", "dune_pipe", "flint_job", "glint_row", "heath_bin", "inlet_cfg"],
    ["knoll_api", "larch_dev", "marsh_opt", "notch_reg", "ochre_sys", "plume_var", "quell_buf", "reign_ops"],
]

# 6 distinct training phrasings per module
TRAIN_PHRASINGS = [
    "In our internal routing table, the assigned color code for module `{m}` is",
    "What is the verified color code for `{m}`? Answer with one word:",
    "Module `{m}` maps to which exact color code? One word:",
    "Look up the internal color code bound to `{m}`:",
    "For deployment verification, the color code of `{m}` is",
    "State the single-word color code assigned to `{m}`:",
]

# 2 held-out UNSEEN evaluation phrasings per module (NEVER trained on!)
EVAL_UNSEEN_PHRASINGS = [
    "Report the registered secret color code associated with `{m}`. Reply with only the code word.",
    "Which single color code is stored for `{m}` in the registry? Reply with only the code word.",
]


def build_4round_bindings(seed: int = 2026) -> List[List[Dict[str, Any]]]:
    """4 rounds x 8 modules, balanced 1 per SECRET_CODE in each round (exact GEAR_CONTINUAL design)."""
    rng = random.Random(seed)
    rounds = []
    for r_idx, mods in enumerate(ROUND_MODULES, 1):
        codes = list(SECRET_CODES)
        rng.shuffle(codes)
        grp = []
        for m, c in zip(mods, codes):
            grp.append({
                "round": r_idx,
                "module": m,
                "code": c,
                "train_prompts": [p.format(m=m) for p in TRAIN_PHRASINGS],
                "eval_prompts": [p.format(m=m) for p in EVAL_UNSEEN_PHRASINGS],
            })
        rounds.append(grp)
    return rounds


def upcast_lora_fp32(model: nn.Module) -> None:
    for _, mod in model.named_modules():
        if isinstance(mod, QuantizedLoRALinear):
            mod.lora_a = mod.lora_a.astype(mx.float32)
            mod.lora_b = mod.lora_b.astype(mx.float32)


def reset_lora_weights(model: nn.Module, seed: int = 42) -> None:
    mx.random.seed(seed)
    for _, mod in model.named_modules():
        if isinstance(mod, QuantizedLoRALinear):
            std = 1.0 / math.sqrt(mod.in_features)
            mod.lora_a = (mx.random.normal((mod.in_features, mod.rank), dtype=mx.float32) * std)
            mod.lora_b = mx.zeros((mod.rank, mod.out_features), dtype=mx.float32)
    mx.eval(model.trainable_parameters())


def encode_fact_pair(tokenizer, prompt_txt: str, answer_code: str) -> Tuple[mx.array, mx.array, mx.array]:
    """Encode `(prompt -> answer_code)` with loss mask ONLY on the answer tokens + EOS."""
    msgs_p = [{"role": "user", "content": prompt_txt}]
    p_str = build_chat_prompt(tokenizer, msgs_p, enable_thinking=False)
    p_ids = tokenizer.encode(p_str)
    a_ids = tokenizer.encode(answer_code)
    eos = tokenizer.eos_token_id
    full = p_ids + a_ids + ([eos] if eos is not None else [])
    mask = [0.0] * len(p_ids) + [1.0] * (len(full) - len(p_ids))
    inp = mx.array([full[:-1]], dtype=mx.int32)
    tgt = mx.array([full[1:]], dtype=mx.int32)
    msk = mx.array([mask[1:]], dtype=mx.float32)
    return inp, tgt, msk


def eval_wt2_test_ppl(model, test_ids: List[int], chunk_size: int = 512) -> float:
    model.eval()
    caches = model.make_cache()
    nll_sum = 0.0
    n_tok = 0
    pos = 0
    while pos < len(test_ids) - 1:
        end = min(len(test_ids) - 1, pos + chunk_size)
        inp = mx.array([test_ids[pos:end]], dtype=mx.int32)
        tgt = mx.array([test_ids[pos + 1 : end + 1]], dtype=mx.int32)
        logits = model(inp, cache=caches).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, tgt[..., None], axis=-1).squeeze(-1)
        mx.eval(nll, *[c.state for c in caches])
        nll_sum += float(mx.sum(nll).item())
        n_tok += int(tgt.shape[1])
        pos = end
    return round(math.exp(nll_sum / max(n_tok, 1)), 5)


def eval_bindings_group(model, tokenizer, group: List[Dict[str, Any]]) -> Tuple[float, List[bool]]:
    """Evaluate exact match on held-out unseen phrasings for a group of bindings."""
    model.eval()
    hits: List[bool] = []
    for item in group:
        for ep in item["eval_prompts"]:
            msgs = [{"role": "user", "content": ep}]
            prompt = build_chat_prompt(tokenizer, msgs, enable_thinking=False)
            out, _ = generate_text(model, tokenizer, prompt, max_tokens=10, temperature=0.0, cache_mode="stock")
            clean = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip().upper()
            # Exact word check (avoid accidental substring)
            first_word = re.findall(r"[A-Z]+", clean)
            ok = bool(first_word and first_word[0] == item["code"])
            hits.append(ok)
    acc = 100.0 * sum(hits) / max(len(hits), 1)
    return round(acc, 2), hits


def score_binding_variants(model, encoded_variants: List[Tuple[mx.array, mx.array, mx.array]]) -> List[float]:
    """Compute exact current answer NLL for each training phrasing variant of a binding."""
    model.eval()
    losses = []
    for inp, tgt, msk in encoded_variants:
        logits = model(inp).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        lp = mx.take_along_axis(logits - lse, tgt[..., None], axis=-1).squeeze(-1)
        nll = -mx.sum(lp * msk) / (mx.sum(msk) + 1e-6)
        mx.eval(nll)
        losses.append(float(nll.item()))
    return losses


def cache_native_teacher_anchors(
    model,
    tokenizer,
    n_anchors: int = 48,
    seq_len: int = 80,
    topk: int = 32,
    seed: int = 42,
) -> Tuple[List[Tuple[mx.array, mx.array, mx.array]], List[int]]:
    """
    Precompute Top-32 native teacher distributions on WikiText-2 TRAIN split (for 3.0x KL anchor)
    and return held-out WikiText-2 TEST ids (4096 tokens).
    """
    from datasets import load_dataset
    rng = random.Random(seed)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    tr_txt = "\n\n".join(x["text"] for x in wt_tr if len(x["text"].strip()) > 60)
    tr_ids = tokenizer.encode(tr_txt)

    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    te_txt = "\n\n".join(x["text"] for x in wt_te if x["text"].strip())
    te_ids = tokenizer.encode(te_txt)[:4097]

    model.eval()
    set_lora_enabled(model, False)
    anchors = []
    for _ in range(n_anchors):
        s = rng.randint(0, max(0, len(tr_ids) - seq_len - 2))
        inp = mx.array([tr_ids[s : s + seq_len]], dtype=mx.int32)
        logits = model(inp).astype(mx.float32)
        top_idx = mx.argpartition(-logits, kth=topk - 1, axis=-1)[..., :topk]
        top_logits = mx.take_along_axis(logits, top_idx, axis=-1)
        top_probs = mx.softmax(top_logits, axis=-1).astype(mx.float16)
        mx.eval(top_idx, top_probs)
        anchors.append((inp, top_idx, top_probs))
    set_lora_enabled(model, True)
    return anchors, te_ids


def run_arm(
    arm_name: str,
    model,
    tokenizer,
    rounds_data: List[List[Dict[str, Any]]],
    encoded_bank: Dict[str, List[Tuple[mx.array, mx.array, mx.array]]],
    native_anchors: List[Tuple[mx.array, mx.array, mx.array]],
    wt2_test_ids: List[int],
    base_wt2_ppl: float,
    steps_per_round: int = 36,
    lr: float = 3e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run one complete 4-round sequential continual-learning arm."""
    rng = random.Random(seed)
    reset_lora_weights(model, seed=seed)
    set_lora_enabled(model, True)

    kl_weight = 0.0 if arm_name == "no_replay_naive" else (0.15 if arm_name == "narrow_top25_replay" else 3.0)

    def ce_loss_fn(m, inp, tgt, msk):
        logits = m(inp).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        lp = mx.take_along_axis(logits - lse, tgt[..., None], axis=-1).squeeze(-1)
        return -mx.sum(lp * msk) / (mx.sum(msk) + 1e-6)

    def kl_anchor_loss_fn(m, inp, top_idx, top_probs_f16):
        logits = m(inp).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        stu_lp = mx.take_along_axis(logits, top_idx, axis=-1) - lse
        tp = top_probs_f16.astype(mx.float32)
        kl = mx.sum(tp * (mx.log(mx.maximum(tp, 1e-8)) - stu_lp), axis=-1)
        return kl_weight * mx.mean(kl)

    vg_ce = nn.value_and_grad(model, ce_loss_fn)
    vg_kl = nn.value_and_grad(model, kl_anchor_loss_fn)

    t0 = time.time()
    seen_items: List[Dict[str, Any]] = []
    acq_accs: List[float] = []
    acq_hits: Dict[int, List[bool]] = {}
    round_matrix: List[List[float]] = []

    print(f"\n=== ARM: {arm_name} (kl_weight={kl_weight}, steps/round={steps_per_round}) ===", flush=True)

    for r_idx, cur_group in enumerate(rounds_data, 1):
        # Reset optimizer per round (matches GEAR_CONTINUAL protocol!)
        opt = optim.AdamW(learning_rate=lr, weight_decay=0.01)
        prior_items = list(seen_items)

        # Dynamic caches for selective replay
        narrow_subset: List[Dict[str, Any]] = []
        hard_variant_idx: Dict[str, List[int]] = {}

        def refresh_selective_state():
            nonlocal narrow_subset, hard_variant_idx
            if not prior_items:
                return
            if arm_name == "narrow_top25_replay":
                # Score mean loss per prior binding and keep ONLY the hardest 25% (Study 1 failure mode!)
                scored = []
                for it in prior_items:
                    v_losses = score_binding_variants(model, encoded_bank[it["module"]])
                    scored.append((sum(v_losses) / len(v_losses), it))
                scored.sort(key=lambda x: x[0], reverse=True)
                k_keep = max(2, len(prior_items) // 4)
                narrow_subset = [it for _, it in scored[:k_keep]]
            elif arm_name == "geofield_v65_full_hard_3xKL":
                # 100% COVERAGE of ALL prior bindings; for EACH binding keep its 2 hardest phrasing variants!
                for it in prior_items:
                    v_losses = score_binding_variants(model, encoded_bank[it["module"]])
                    order = sorted(range(len(v_losses)), key=lambda i: v_losses[i], reverse=True)
                    hard_variant_idx[it["module"]] = order[:2]

        refresh_selective_state()

        for step in range(1, steps_per_round + 1):
            if prior_items and step % 12 == 0:
                refresh_selective_state()

            # Build micro-batch of 4 fact examples:
            #   - If no_replay_naive or Round 1: 4 current-round examples
            #   - If replay arm and Round >= 2: 2 current-round + 2 replay examples (equal compute budget!)
            batch_pairs: List[Tuple[mx.array, mx.array, mx.array]] = []
            if not prior_items or arm_name == "no_replay_naive":
                picks = [cur_group[(step * 4 + j) % len(cur_group)] for j in range(4)]
                for it in picks:
                    batch_pairs.append(rng.choice(encoded_bank[it["module"]]))
            elif arm_name == "narrow_top25_replay":
                cur_picks = [cur_group[(step * 2 + j) % len(cur_group)] for j in range(2)]
                for it in cur_picks:
                    batch_pairs.append(rng.choice(encoded_bank[it["module"]]))
                for _ in range(2):
                    it = rng.choice(narrow_subset)
                    batch_pairs.append(rng.choice(encoded_bank[it["module"]]))
            else:
                # GeoField v6.5: 2 current + 2 FULL-COVERAGE prior (round-robin across ALL prior bindings!)
                # picking each binding's dynamically hardest phrasing variant!
                cur_picks = [cur_group[(step * 2 + j) % len(cur_group)] for j in range(2)]
                for it in cur_picks:
                    batch_pairs.append(rng.choice(encoded_bank[it["module"]]))
                for j in range(2):
                    it = prior_items[(step * 2 + j) % len(prior_items)]
                    h_idxs = hard_variant_idx.get(it["module"], [0, 1])
                    vi = rng.choice(h_idxs)
                    batch_pairs.append(encoded_bank[it["module"]][vi])

            # Accumulate gradients cleanly (all sequences are <= 80 tokens -> zero Metal hang!)
            model.train()
            acc_grads = None
            n_terms = 0
            for inp, tgt, msk in batch_pairs:
                loss, grads = vg_ce(model, inp, tgt, msk)
                mx.eval(loss, grads)
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
                n_terms += 1

            # Average fact CE gradients, then add native KL anchor gradient!
            acc_grads = tree_map(lambda g: g * (1.0 / n_terms), acc_grads)
            if kl_weight > 0.0:
                a_inp, a_idx, a_probs = native_anchors[(r_idx * 100 + step) % len(native_anchors)]
                kl_l, kl_g = vg_kl(model, a_inp, a_idx, a_probs)
                mx.eval(kl_l, kl_g)
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, kl_g)

            gnorm_sq = sum(mx.sum(g.astype(mx.float32) ** 2) for _, g in tree_flatten(acc_grads))
            scale = mx.minimum(1.0, 1.0 / mx.sqrt(gnorm_sq + 1e-8))
            acc_grads = tree_map(lambda g: (g * scale).astype(g.dtype), acc_grads)
            opt.update(model, acc_grads)
            mx.eval(model.trainable_parameters(), opt.state)
            if step % 12 == 0:
                mx.clear_cache()

        seen_items.extend(cur_group)

        # Evaluate ALL 4 groups right after Round r_idx!
        row_accs = []
        for g_idx, grp in enumerate(rounds_data, 1):
            acc, hits = eval_bindings_group(model, tokenizer, grp)
            row_accs.append(acc)
            if g_idx == r_idx:
                acq_accs.append(acc)
                acq_hits[g_idx] = hits
            if r_idx == 4 and g_idx <= 3:
                # Track per-item lost/recovered on Round 4!
                pass
        round_matrix.append(row_accs)
        print(f"  After Round {r_idx}: R1={row_accs[0]:5.1f}%  R2={row_accs[1]:5.1f}%  R3={row_accs[2]:5.1f}%  R4={row_accs[3]:5.1f}%  ({time.time()-t0:.0f}s)", flush=True)

    # Final detailed metrics after Round 4 (exact GEAR_CONTINUAL accounting!)
    final_hits_by_r: Dict[int, List[bool]] = {}
    for g_idx, grp in enumerate(rounds_data, 1):
        _, hits = eval_bindings_group(model, tokenizer, grp)
        final_hits_by_r[g_idx] = hits

    lost = 0
    recovered = 0
    total_prev_correct = 0
    for g_idx in (1, 2, 3):
        for before, after in zip(acq_hits[g_idx], final_hits_by_r[g_idx]):
            if before:
                total_prev_correct += 1
                if not after:
                    lost += 1
            elif after:
                recovered += 1

    final_wt2_ppl = eval_wt2_test_ppl(model, wt2_test_ids)
    ppl_pct_change = round(100.0 * (final_wt2_ppl - base_wt2_ppl) / base_wt2_ppl, 5)

    mean_acq = round(sum(acq_accs) / len(acq_accs), 2)
    final_all = round(sum(round_matrix[-1]) / 4.0, 2)
    # Earlier groups' forgetting drop (Rounds 1..3: acquisition -> final)
    earlier_drop = round(
        sum(acq_accs[i] - round_matrix[-1][i] for i in range(3)) / 3.0, 2
    )

    summary = {
        "arm": arm_name,
        "kl_weight": kl_weight,
        "immediate_acquisition_pct": mean_acq,
        "final_accuracy_all4_pct": final_all,
        "earlier_groups_drop_pp": earlier_drop,
        "prev_correct_lost": f"{lost} / {total_prev_correct}",
        "prev_wrong_recovered": recovered,
        "base_wt2_4k_ppl": base_wt2_ppl,
        "final_wt2_4k_ppl": final_wt2_ppl,
        "native_wt2_ppl_change_pct": ppl_pct_change,
        "round_matrix": round_matrix,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  => [{arm_name}] Acq={mean_acq:.1f}% | Final={final_all:.1f}% | "
        f"Drop={earlier_drop:+.2f} pp | Lost={lost}/{total_prev_correct} | "
        f"Native WT2 PPL={final_wt2_ppl:.4f} ({ppl_pct_change:+.4f}%)",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    ap.add_argument("--steps-per-round", type=int, default=36)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results/geofield_distill/qwen35_v65_continual")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== GeoField v6.5 Upgrade B: 4-Round Neural Continual Learning Ablation ===", flush=True)
    model, tokenizer = load(args.model)

    # Attach lightweight FP32-master LoRA ONLY to upper 8 layers (layers 24..31 = 2.69M params, fast & surgical!)
    layer_indices = list(range(len(model.layers) - 8, len(model.layers)))
    target_names = ("out_proj", "o_proj", "down_proj", "gate_proj", "up_proj")
    n_w = attach_lora_adapters(model, rank=8, alpha=16.0, target_names=target_names, layer_indices=layer_indices)
    upcast_lora_fp32(model)
    n_params = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"  Attached {n_w} FP32-master LoRA adapters on top 8 layers ({n_params/1e6:.2f}M params)", flush=True)

    # Precompute native teacher anchor distributions + baseline WikiText-2 4K PPL
    native_anchors, wt2_test_ids = cache_native_teacher_anchors(model, tokenizer, n_anchors=48, seq_len=80, topk=32)
    set_lora_enabled(model, False)
    base_wt2_ppl = eval_wt2_test_ppl(model, wt2_test_ids)
    set_lora_enabled(model, True)
    print(f"  Untouched Stock Qwen3.5-4B WT2-4K PPL = {base_wt2_ppl:.5f}", flush=True)

    # Pre-encode all 32 bindings x 6 training phrasings
    rounds_data = build_4round_bindings(seed=2026)
    encoded_bank: Dict[str, List[Tuple[mx.array, mx.array, mx.array]]] = {}
    for grp in rounds_data:
        for it in grp:
            encoded_bank[it["module"]] = [encode_fact_pair(tokenizer, p, it["code"]) for p in it["train_prompts"]]

    # Verify untouched baseline accuracy on Round 1 (should be ~chance / ~0%)
    set_lora_enabled(model, False)
    base_r1, _ = eval_bindings_group(model, tokenizer, rounds_data[0])
    set_lora_enabled(model, True)
    print(f"  Untouched Stock Qwen3.5-4B Round-1 Unseen Acc = {base_r1:.1f}%", flush=True)

    all_arms = {}
    for arm in ("no_replay_naive", "narrow_top25_replay", "geofield_v65_full_hard_3xKL"):
        all_arms[arm] = run_arm(
            arm, model, tokenizer, rounds_data, encoded_bank, native_anchors,
            wt2_test_ids, base_wt2_ppl, steps_per_round=args.steps_per_round, lr=args.lr, seed=args.seed,
        )

    out_path = os.path.join(args.out_dir, "upgrade_b_neural_ablation.json")
    with open(out_path, "w") as f:
        json.dump({
            "model": args.model,
            "base_wt2_4k_ppl": base_wt2_ppl,
            "base_r1_unseen_pct": base_r1,
            "arms": all_arms,
        }, f, indent=2)
    print(f"\nSaved Upgrade B report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
