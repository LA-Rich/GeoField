"""
Head-to-Head Benchmark Runner: Stock Qwen3.5-4B vs GeoField v6 Upgrades.

Measures:
  1. Hard Algorithmic Python (24 held-out tasks, strict binary unit tests)
  2. Live Multi-Step Agentic Tool-Use (24 unseen 2-3 turn tasks)
  3. 1-Shot Cross-Session Repo Rules, Unannounced Reversals & Sleeping Rules (30 tasks)
  4. Long-Context O(1) Memory: 4K Multi-Needle Retrieval + 8,192-tok WikiText-2 Streaming PPL
     comparing Stock KVCache vs Naive RotatingKVCache(512) vs GeoField InterferenceSWACache(512)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm import load

# Ensure repo root on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from geofield_distill.v6_benchmarks import (
    TOOL_SYSTEM_PROMPT,
    build_hard_algo_eval_suite,
    build_long_context_needle_tasks,
    build_multistep_tool_suite,
    build_oneshot_repo_rule_suite,
    execute_sandbox_tool,
    grade_repo_rule,
    grade_tool_final,
    parse_tool_calls,
    verify_python_task,
)
from geofield_distill.v6_upgrades import (
    InterferenceSWACache,
    OneShotEpisodicEngram,
    attach_lora_adapters,
    build_chat_prompt,
    cache_memory_breakdown,
    generate_text,
    load_lora_adapters,
    make_geofield_cache,
    merge_lora_into_quantized,
    requantize_qwen35_mixed,
)


def eval_hard_algo(
    model,
    tokenizer,
    max_tokens: int = 640,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    tasks = build_hard_algo_eval_suite()
    if limit is not None:
        tasks = tasks[:limit]
    passed = 0
    details = []
    tot_tok_s = []
    t0 = time.time()
    for t in tasks:
        msgs = [
            {"role": "system", "content": "You are an expert Python algorithm engineer. Output clean, bug-free Python code handling all edge cases."},
            {"role": "user", "content": t.prompt},
        ]
        prompt = build_chat_prompt(tokenizer, msgs, enable_thinking=False)
        out, st = generate_text(model, tokenizer, prompt, max_tokens=max_tokens, temperature=0.0, cache_mode="stock")
        r, msg = verify_python_task(t, out)
        passed += int(r > 0.5)
        tot_tok_s.append(st["gen_tok_s"])
        details.append({"id": t.task_id, "cat": t.category, "pass": bool(r > 0.5), "reason": msg, "gen_tok": st["gen_tokens"]})
        print(f"  [algo] {t.task_id:28s} {'PASS' if r > 0.5 else 'FAIL':4s} ({st['gen_tokens']:3d} tok, {st['gen_tok_s']:5.1f} tok/s) {'' if r > 0.5 else msg}", flush=True)
    return {
        "passed": passed,
        "total": len(tasks),
        "pass_rate": round(100.0 * passed / max(len(tasks), 1), 2),
        "avg_tok_s": round(sum(tot_tok_s) / max(len(tot_tok_s), 1), 1),
        "elapsed_s": round(time.time() - t0, 1),
        "details": details,
    }


def run_tool_episode(
    model,
    tokenizer,
    task,
    max_turns: int = 6,
    max_tokens_per_turn: int = 160,
    temperature: float = 0.0,
) -> Tuple[float, str, int, List[Dict[str, str]]]:
    msgs = [
        {"role": "system", "content": TOOL_SYSTEM_PROMPT},
        {"role": "user", "content": task.question},
    ]
    n_calls = 0
    last_reply = ""
    for _turn in range(max_turns):
        prompt = build_chat_prompt(tokenizer, msgs, enable_thinking=False)
        reply, _ = generate_text(
            model,
            tokenizer,
            prompt,
            max_tokens=max_tokens_per_turn,
            temperature=temperature,
            cache_mode="stock",
            stop_strings=["</tool_call>"],
        )
        last_reply = reply.strip()
        msgs.append({"role": "assistant", "content": last_reply})
        calls = parse_tool_calls(last_reply)
        if calls:
            responses = []
            for c in calls:
                n_calls += 1
                res_str = execute_sandbox_tool(task, c)
                responses.append(f"<tool_response>{res_str}</tool_response>")
            msgs.append({"role": "user", "content": "\n".join(responses)})
        else:
            break
    r, reason = grade_tool_final(task, last_reply, n_calls)
    return r, reason, n_calls, msgs


def eval_multistep_tools(model, tokenizer, seed: int = 999, n_tasks: int = 24) -> Dict[str, Any]:
    tasks = build_multistep_tool_suite(seed=seed, n_tasks=n_tasks)
    passed = 0
    details = []
    t0 = time.time()
    for t in tasks:
        r, reason, n_calls, _ = run_tool_episode(model, tokenizer, t)
        passed += int(r > 0.5)
        details.append({"id": t.task_id, "pass": bool(r > 0.5), "calls": n_calls, "reason": reason})
        print(f"  [tool] {t.task_id:24s} {'PASS' if r > 0.5 else 'FAIL':4s} (calls={n_calls}) {'' if r > 0.5 else reason}", flush=True)
    return {
        "passed": passed,
        "total": len(tasks),
        "pass_rate": round(100.0 * passed / max(len(tasks), 1), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "details": details,
    }


def eval_oneshot_rules(model, tokenizer, use_engram: bool = False, store_path: Optional[str] = None) -> Dict[str, Any]:
    tasks = build_oneshot_repo_rule_suite()
    engram = OneShotEpisodicEngram(store_path=None) if use_engram else None
    if engram is not None:
        # Phase 1: Teach all initial rules ONCE (plus 40 noisy distractor rules!)
        for d in range(40):
            engram.teach(f"distractor_key_{d:02d}", f"Unused config `distractor_key_{d:02d}` = `noise_{d:02d}`.")
        for t in tasks:
            if t.phase == "oneshot":
                engram.teach(t.key_phrase, t.rule_text, sleeping=False)
            elif t.phase == "reversal":
                engram.teach(t.key_phrase, t.initial_rule_text or "", sleeping=False)
            elif t.phase == "sleeping":
                engram.teach(t.key_phrase, t.rule_text, sleeping=True)
        # Phase 2: Unannounced reversals (1 observation each!)
        for t in tasks:
            if t.phase == "reversal":
                engram.teach(t.key_phrase, t.rule_text, sleeping=False)
        # Verify cross-session persistence round-trip via disk JSON
        if store_path:
            engram.save(store_path)
            engram = OneShotEpisodicEngram(store_path=store_path)

    by_phase: Dict[str, List[int]] = {"oneshot": [], "reversal": [], "sleeping": []}
    prompt_toks = []
    details = []
    t0 = time.time()
    for t in tasks:
        q = t.query
        matched_keys = []
        if engram is not None:
            q, matched_keys = engram.augment_prompt(q)
        msgs = [
            {"role": "system", "content": "You are a concise engineering assistant. Follow verified project memory if provided."},
            {"role": "user", "content": q},
        ]
        prompt = build_chat_prompt(tokenizer, msgs, enable_thinking=False)
        out, st = generate_text(model, tokenizer, prompt, max_tokens=48, temperature=0.0, cache_mode="stock")
        r, reason = grade_repo_rule(t, out)
        by_phase[t.phase].append(int(r > 0.5))
        prompt_toks.append(st["prompt_tokens"])
        details.append({"id": t.rule_id, "phase": t.phase, "pass": bool(r > 0.5), "matched": matched_keys, "reason": reason})

    tot_pass = sum(sum(v) for v in by_phase.values())
    res = {
        "mode": "geofield_engram" if use_engram else "stock_no_engram",
        "total_passed": tot_pass,
        "total": len(tasks),
        "overall_pct": round(100.0 * tot_pass / len(tasks), 2),
        "oneshot_pct": round(100.0 * sum(by_phase["oneshot"]) / len(by_phase["oneshot"]), 2),
        "reversal_pct": round(100.0 * sum(by_phase["reversal"]) / len(by_phase["reversal"]), 2),
        "sleeping_pct": round(100.0 * sum(by_phase["sleeping"]) / len(by_phase["sleeping"]), 2),
        "avg_prompt_tokens": round(sum(prompt_toks) / len(prompt_toks), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [rules/{res['mode']}] overall={res['overall_pct']:.1f}% (1-shot={res['oneshot_pct']:.1f}%, rev={res['reversal_pct']:.1f}%, sleep={res['sleeping_pct']:.1f}%) avg_prompt={res['avg_prompt_tokens']} tok", flush=True)
    return res


def eval_long_context_memory(
    model,
    tokenizer,
    modes: Tuple[str, ...] = ("stock", "rotating", "interference"),
    sink_size: int = 16,
    anchor_size: int = 128,
    window_size: int = 368,
    wt2_tokens: int = 4096,
    needle_chars: int = 14000,
    n_needles: int = 8,
) -> Dict[str, Any]:
    """
    Compare Stock Unlimited KVCache vs Naive RotatingKVCache(512) vs GeoField InterferenceSWACache(512)
    on BOTH:
      (a) ~3.5k-token Multi-Needle Fact Retrieval (needle buried at 6-12% depth, way outside 384-tok window!)
      (b) WikiText-2 streaming perplexity over `wt2_tokens` contiguous tokens
    """
    needles = build_long_context_needle_tasks(target_haystack_chars=needle_chars, n_tasks=n_needles)

    # Load WikiText-2 test split from local HF cache (fast)
    wt2_ids: List[int] = []
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
        wt2_ids = tokenizer.encode(text)[: wt2_tokens + 1]
    except Exception as e:
        print(f"  [warn] WT2 unavailable ({e}), skipping WT2 streaming PPL")

    out_results: Dict[str, Any] = {}
    for mode in modes:
        # (a) Multi-Needle Retrieval
        hits = 0
        kv_mbs = []
        tot_mbs = []
        tok_ss = []
        p_lens = []
        for nd in needles:
            msgs = [{"role": "user", "content": nd["prompt"]}]
            prompt = build_chat_prompt(tokenizer, msgs, enable_thinking=False)
            reply, st = generate_text(
                model,
                tokenizer,
                prompt,
                max_tokens=32,
                temperature=0.0,
                cache_mode=mode,
                sink_size=sink_size,
                anchor_size=anchor_size,
                window_size=window_size,
                chunk_size=512,
            )
            ok = nd["expected"] in reply
            hits += int(ok)
            kv_mbs.append(st["full_attn_kv_mb"])
            tot_mbs.append(st["total_cache_mb"])
            tok_ss.append(st["gen_tok_s"])
            p_lens.append(st["prompt_tokens"])

        # (b) Streaming WikiText-2 PPL in chunks of 512 tokens
        wt2_ppl = None
        wt2_kv_mb = None
        if len(wt2_ids) > 512:
            caches = make_geofield_cache(
                model, mode=mode, sink_size=sink_size, anchor_size=anchor_size, window_size=window_size
            )
            nll_sum = 0.0
            n_tok = 0
            chunk = 512
            pos = 0
            while pos < len(wt2_ids) - 1:
                end = min(len(wt2_ids) - 1, pos + chunk)
                inp = mx.array([wt2_ids[pos:end]], dtype=mx.int32)
                tgt = mx.array([wt2_ids[pos + 1 : end + 1]], dtype=mx.int32)
                logits = model(inp, cache=caches)
                # Compute CE in fp32
                logits_f = logits.astype(mx.float32)
                log_probs = logits_f - mx.logsumexp(logits_f, axis=-1, keepdims=True)
                nll = -mx.take_along_axis(log_probs, tgt[..., None], axis=-1).squeeze(-1)
                mx.eval(nll, *[c.state for c in caches])
                for c in caches:
                    if isinstance(c, InterferenceSWACache):
                        c.finalize_prefill()
                        mx.eval(c.keys, c.values)
                nll_sum += float(mx.sum(nll).item())
                n_tok += int(tgt.shape[1])
                pos = end
            wt2_ppl = round(math.exp(nll_sum / max(n_tok, 1)), 3)
            wt2_kv_mb = cache_memory_breakdown(caches)["full_attn_kv_mb"]

        # Project 262k and 1M token KV memory based on measured bytes/slot
        # For Qwen3.5-4B: 8 full layers * 2 * 4 kv_heads * 256 head_dim * 2B = 32,768 B/tok
        kv_262k_mb = round(262144 * 32768 / 1e6, 1) if mode == "stock" else round((sink_size + anchor_size + window_size) * 32768 / 1e6, 2)
        kv_1m_mb = round(1048576 * 32768 / 1e6, 1) if mode == "stock" else round((sink_size + anchor_size + window_size) * 32768 / 1e6, 2)

        res = {
            "needle_hits": hits,
            "needle_total": len(needles),
            "needle_pct": round(100.0 * hits / len(needles), 1),
            "avg_prompt_tokens": round(sum(p_lens) / len(p_lens), 1),
            "measured_kv_mb": round(sum(kv_mbs) / len(kv_mbs), 2),
            "measured_total_cache_mb": round(sum(tot_mbs) / len(tot_mbs), 2),
            "avg_gen_tok_s": round(sum(tok_ss) / len(tok_ss), 1),
            "wt2_4k_ppl": wt2_ppl,
            "wt2_4k_kv_mb": wt2_kv_mb,
            "projected_262k_kv_mb": kv_262k_mb,
            "projected_1m_kv_mb": kv_1m_mb,
        }
        out_results[mode] = res
        print(
            f"  [long/{mode:12s}] needle={hits}/{len(needles)} ({res['needle_pct']:5.1f}%) | "
            f"WT2-4K PPL={wt2_ppl} | KV={res['measured_kv_mb']:.1f} MB (1M proj: {kv_1m_mb:.1f} MB) | "
            f"{res['avg_gen_tok_s']:.1f} tok/s",
            flush=True,
        )
    return out_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    ap.add_argument("--lora", default=None, help="Optional safetensors LoRA adapter path")
    ap.add_argument("--merge-lora", action="store_true", help="Fuse LoRA back into quantized weights for 0-overhead speed")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--requant-mlp", type=int, default=0, help="Optional mixed requant MLP bits (e.g. 2 or 3)")
    ap.add_argument("--requant-attn", type=int, default=3)
    ap.add_argument("--suites", default="algo,tools,rules,long", help="Comma-separated suites to run")
    ap.add_argument("--out", default="results/geofield_distill/qwen35_v6_eval/baseline_stock.json")
    ap.add_argument("--algo-limit", type=int, default=None)
    ap.add_argument("--tool-limit", type=int, default=24)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"=== Loading {args.model} ===", flush=True)
    model, tokenizer = load(args.model)

    summary: Dict[str, Any] = {"model": args.model, "lora": args.lora}

    if args.requant_mlp > 0:
        print(f"=== Applying Mixed Re-Quantization (MLP={args.requant_mlp}b, Attn={args.requant_attn}b) ===", flush=True)
        summary["requant"] = requantize_qwen35_mixed(model, mlp_bits=args.requant_mlp, attn_bits=args.requant_attn)
        print("  requant:", summary["requant"], flush=True)

    if args.lora:
        meta_path = args.lora + ".meta.json"
        rank, alpha = args.lora_rank, args.lora_alpha
        targets = ("out_proj", "o_proj", "down_proj", "gate_proj", "up_proj")
        layer_indices = None
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                m = json.load(f)
            rank = m.get("rank", rank)
            alpha = m.get("alpha", alpha)
            targets = tuple(m.get("target_names", targets))
            layer_indices = m.get("layer_indices", None)
        n_w = attach_lora_adapters(model, rank=rank, alpha=alpha, target_names=targets, layer_indices=layer_indices)
        n_p = load_lora_adapters(model, args.lora)
        print(f"=== Loaded LoRA {args.lora} ({n_w} modules, {n_p/1e6:.2f}M params) ===", flush=True)
        if args.merge_lora:
            n_m = merge_lora_into_quantized(model)
            print(f"=== Fused {n_m} LoRA adapters into quantized base (0 decode overhead) ===", flush=True)

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    if "rules" in suites:
        print("\n=== Suite 3: 1-Shot Repo Rules, Unannounced Reversals & Sleeping Rules ===", flush=True)
        engram_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "engram_store.json")
        summary["rules_stock"] = eval_oneshot_rules(model, tokenizer, use_engram=False)
        summary["rules_geofield"] = eval_oneshot_rules(model, tokenizer, use_engram=True, store_path=engram_path)

    if "long" in suites:
        print("\n=== Suite 4: Long-Context O(1) Memory (4K Needle + 4K WT2 Streaming) ===", flush=True)
        summary["long_context"] = eval_long_context_memory(model, tokenizer)

    if "tools" in suites:
        print("\n=== Suite 2: Live Multi-Step Agentic Tool-Use ===", flush=True)
        summary["multistep_tools"] = eval_multistep_tools(model, tokenizer, seed=999, n_tasks=args.tool_limit)

    if "algo" in suites:
        print("\n=== Suite 1: 24 Hard Algorithmic Python (Strict Binary Unit Tests) ===", flush=True)
        summary["hard_algo"] = eval_hard_algo(model, tokenizer, limit=args.algo_limit)

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full evaluation report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
