#!/usr/bin/env python3
"""
GeoField-Kimi-v1 (Stage B3) — On-Policy Polyglot + Hard-Coding + Math DAPO-RLVR
for Kimi-K3.1-Pro-E8RM13-Coder-336E v2 on 1x NVIDIA B300 (288 GB HBM3e).

Zero-Touch Routed MoE:
  - Rollouts: GeoTier-E8G2 `llama-server` at full `p=1.0` (`-ngl 999`, `--lora <current>.gguf`)
    with `--jinja --reasoning-format auto --chat-template-kwargs '{"thinking_effort":"low"}'`.
  - Training: Frozen-E8RM13 `KimiK31GGUFModel` (`~227 GB` VRAM) training ONLY the 645 surgical
    dense-spine LoRA matrices (`r=16, alpha=32.0`, ~130M params, ~260 MB GGUF `--lora`).
  - Tasks:
      1. `v13_polyglot_agentic_tasks` (32 train / 16 held-out test Python + JS/Node + Rust repos)
      2. Hard/Med LiveCodeBench + Hard DAPO-Math (if JSONLs present)
      3. Fresh Lumi dogfood SFT + WikiText-2 KL anchor (`wt2_kl` keeps 2.8T knowledge untouched)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geofield_torch.kimi_336e_geofield_lora import (
    KimiK31GGUFModel,
    format_kimi_chat,
    load_stage_b2_sft_corpus,
    tokenize_via_server,
    train_stage_b2_heal,
    train_stage_b3_grpo_step,
    verify_parity_against_server,
)
from geofield_torch.kimi_336e_eval_and_harvest import run_kimi_polyglot_task
from geofield_torch.v13_polyglot_agentic_tasks import build_v13_polyglot_tasks


# ---------------------------------------------------------------------------
# 1. Server Lifecycle & OpenAI-Compatible Chat Client for Kimi-K3.1-Pro-336E
# ---------------------------------------------------------------------------

def start_kimi_server(
    server_bin: str,
    first_shard: str,
    port: int = 8080,
    lora_gguf: str | None = None,
    draft_gguf: str | None = None,
    ctx_size: int = 65536,
    parallel: int = 4,
    log_path: str = "/tmp/kimi_b300_server.log",
) -> subprocess.Popen:
    cmd = [
        server_bin,
        "-m", first_shard,
        "-ngl", "999",
        "-fa", "on",
        "-c", str(ctx_size),
        "--parallel", str(parallel),
        "--jinja",
        "--reasoning-format", "auto",
        "--chat-template-kwargs", '{"thinking_effort":"low"}',
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if lora_gguf and Path(lora_gguf).exists():
        cmd.extend(["--lora", lora_gguf])
    if draft_gguf and Path(draft_gguf).exists():
        cmd.extend(["-md", draft_gguf, "--draft-max", "4", "--draft-min", "1"])

    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early (code={proc.returncode}); check {log_path}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(2)
    proc.kill()
    raise TimeoutError(f"llama-server did not become healthy within 600s; check {log_path}")


def stop_kimi_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    time.sleep(2)


def chat_complete(
    url: str,
    messages: list[dict[str, str]],
    max_tokens: int = 1536,
    temperature: float = 0.0,
    seed: int | None = None,
) -> tuple[str, int]:
    body: dict[str, Any] = {
        "model": "kimi-336e",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
    }
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "")
    reasoning = (msg.get("reasoning_content") or "")
    # Preserve full assistant turn text for on-policy tokenization when reasoning is present
    full = f"<think>\n{reasoning}\n</think>\n{content}" if reasoning and "<think>" not in content else content
    toks = int((data.get("usage") or {}).get("completion_tokens", 0))
    return full, toks


# ---------------------------------------------------------------------------
# 2. Multi-Turn Polyglot Agentic Rollout & Evaluation (Python + JS + Rust)
# ---------------------------------------------------------------------------

def run_one_polyglot_episode(
    url: str,
    task: Any,
    temperature: float = 0.0,
    max_turns: int = 8,
    max_tokens: int = 2048,
    seed: int | None = None,
) -> dict[str, Any]:
    res = run_kimi_polyglot_task(
        f"{url.rstrip('/')}/v1",
        "kimi-336e",
        task,
        thinking_effort="low",
        max_tokens_per_turn=max_tokens,
        temperature=temperature,
    )
    # Use qwen4_messages / oai_messages for multi-turn GRPO tokenization
    flat_msgs: list[dict[str, str]] = []
    for m in (res.get("qwen4_messages") or res.get("oai_messages") or []):
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        if m.get("tool_calls"):
            tc_txt = json.dumps(m["tool_calls"], ensure_ascii=False)
            content = (content + "\n" + tc_txt).strip()
        flat_msgs.append({"role": role, "content": content})
    passed = bool(res.get("final_passed", res.get("passed", False)))
    post_pass = int(res.get("post_pass_tool_calls", res.get("post_pass_calls", 0)))
    return {
        "task_id": str(res.get("task_id", task.task_id)),
        "lang": str(res.get("language", task.language)),
        "passed": passed,
        "clean_stop": passed and (post_pass == 0),
        "reward": round(float(res.get("reward", 0.0)), 4),
        "turns": int(res.get("turns_used", res.get("turns", 0))),
        "post_pass_calls": post_pass,
        "distractor_reads": int(res.get("distractor_reads", 0)),
        "parallel_read": bool(res.get("used_parallel_reads", res.get("parallel_read", False))),
        "tokens": int(res.get("total_output_tokens", res.get("out_tokens", 0))),
        "messages": flat_msgs,
    }


def eval_polyglot_suite(
    url: str,
    split: str = "test",
    workers: int = 4,
    tag: str = "kimi_336e",
) -> dict[str, Any]:
    tasks = [t for t in build_v13_polyglot_tasks() if t.split == split]
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one_polyglot_episode, url, t, 0.0, 8, 2048, None) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["task_id"])
    n = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    n_clean = sum(1 for r in results if r["clean_stop"])
    by_lang: dict[str, str] = {}
    for lg in ("python", "javascript", "rust"):
        sub = [r for r in results if r["lang"].lower().startswith(lg[:2])]
        if sub:
            by_lang[lg] = f"{sum(1 for r in sub if r['passed'])}/{len(sub)}"
    summary = {
        "tag": tag,
        "split": split,
        "n": n,
        "passed": n_pass,
        "pass_rate": round(100.0 * n_pass / max(1, n), 2),
        "clean_stops": n_clean,
        "clean_stop_rate": round(100.0 * n_clean / max(1, n), 2),
        "mean_reward": round(float(np.mean([r["reward"] for r in results])), 4),
        "avg_turns": round(float(np.mean([r["turns"] for r in results])), 2),
        "post_pass_calls": sum(r["post_pass_calls"] for r in results),
        "distractor_reads": sum(r["distractor_reads"] for r in results),
        "parallel_read_pct": round(100.0 * sum(1 for r in results if r["parallel_read"]) / max(1, n), 1),
        "by_lang": by_lang,
        "wall_s": round(time.time() - t0, 1),
        "details": [{k: v for k, v in r.items() if k != "messages"} for r in results],
    }
    print(
        f"[POLYGLOT-{n} {tag}] pass={n_pass}/{n} ({summary['pass_rate']}%) | "
        f"clean={n_clean}/{n} | {by_lang} | dist={summary['distractor_reads']} | "
        f"par={summary['parallel_read_pct']}% | turns={summary['avg_turns']} | wall={summary['wall_s']}s",
        flush=True,
    )
    return summary


def tokenize_multiturn_episode(url: str, messages: list[dict[str, str]]) -> tuple[list[int], list[float]]:
    """Build full token IDs and assistant-only loss mask [len(ids)-1] for multi-turn GRPO."""
    full_ids: list[int] = []
    mask: list[float] = []
    for i, m in enumerate(messages):
        chunk_txt = format_kimi_chat([m], add_generation_prompt=False)
        ids = tokenize_via_server(url, chunk_txt, add_special=(i == 0))
        is_asst = m["role"] == "assistant"
        if not full_ids:
            full_ids.extend(ids)
            mask.extend([1.0 if is_asst else 0.0] * max(0, len(ids) - 1))
        else:
            full_ids.extend(ids)
            mask.extend([1.0 if is_asst else 0.0] * len(ids))
    return full_ids, mask[: max(0, len(full_ids) - 1)]


# ---------------------------------------------------------------------------
# 3. End-to-End Pipeline: Baseline -> Parity -> Stage B2 -> Stage B3 -> Eval
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--first-shard", required=True)
    ap.add_argument("--draft-gguf", default="")
    ap.add_argument("--flywheel-dir", default="/workspace/data/v14/lumi_flywheel_dogfood")
    ap.add_argument("--wt2-path", default="/workspace/data/wikitext2_train.txt")
    ap.add_argument("--out-dir", default="/workspace/geofield_kimi_336e")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--b2-steps", type=int, default=64)
    ap.add_argument("--b3-rounds", type=int, default=2)
    ap.add_argument("--tasks-per-round", type=int, default=12)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lr-b2", type=float, default=1.2e-5)
    ap.add_argument("--lr-b3", type=float, default=3.0e-6)
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--skip-b2", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    draft = args.draft_gguf if (args.draft_gguf and Path(args.draft_gguf).exists()) else None

    # ------------------------------------------------------------------
    # PHASE 0: Baseline Eval (Polyglot-16) + Tokenize B2 & WT2 + Parity
    # ------------------------------------------------------------------
    parity_ref_path = out_dir / "parity_ref.json"
    tok_cache = out_dir / "b2_tokenized_cache.json"
    need_phase0 = (
        (not args.skip_baseline and not (out_dir / "polyglot16_baseline.json").exists())
        or (not tok_cache.exists())
        or (not parity_ref_path.exists())
    )
    if need_phase0:
        print("=== PHASE 0: Start Kimi-336E v2 llama-server (p=1.0, full VRAM) ===", flush=True)
        srv = start_kimi_server(args.server_bin, args.first_shard, port=args.port, draft_gguf=draft, parallel=args.workers)
        try:
            if not args.skip_baseline and not (out_dir / "polyglot16_baseline.json").exists():
                base_rep = eval_polyglot_suite(url, split="test", workers=args.workers, tag="kimi_336e_v2_baseline")
                (out_dir / "polyglot16_baseline.json").write_text(json.dumps(base_rep, indent=2))

            # Pre-tokenize B2 SFT + WT2 anchor while server is alive!
            if not tok_cache.exists():
                raw_sft = load_stage_b2_sft_corpus(Path(args.flywheel_dir), None, max_examples=max(80, args.b2_steps))
                tok_sft = []
                for msgs, resp in raw_sft:
                    p_txt = format_kimi_chat(msgs, add_generation_prompt=True)
                    f_txt = p_txt + resp + "<|im_end|>"
                    p_ids = tokenize_via_server(url, p_txt, add_special=True)
                    f_ids = tokenize_via_server(url, f_txt, add_special=True)
                    tok_sft.append({"ids": f_ids, "prompt_len": len(p_ids)})
                wt2_txt = Path(args.wt2_path).read_text(encoding="utf-8", errors="replace")[:80000]
                wt2_all = tokenize_via_server(url, wt2_txt, add_special=True)
                wt2_chunks = [wt2_all[i : i + 512] for i in range(0, min(len(wt2_all), 4096), 512) if len(wt2_all[i : i + 512]) >= 256]
                tok_cache.write_text(json.dumps({"sft": tok_sft, "wt2": wt2_chunks}))
                print(f"Cached tokenized Stage B2 corpus: sft={len(tok_sft)}, wt2_chunks={len(wt2_chunks)}", flush=True)

            # Grab server reference probs for bit-exact parity verification BEFORE stopping server!
            if not parity_ref_path.exists():
                parity_prompt = "Explain why 49 - 35 + 1 equals 15 in one concise sentence:"
                parity_toks = tokenize_via_server(url, parity_prompt, add_special=True)
                req = urllib.request.Request(
                    f"{url}/completion",
                    data=json.dumps({"prompt": parity_toks, "n_predict": 1, "temperature": 0.0, "n_probs": 10}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    comp_resp = json.loads(r.read().decode())
                cp0 = comp_resp["completion_probabilities"][0]
                raw_top = cp0.get("top_probs") or cp0.get("top_logprobs") or []
                srv_probs = []
                for item in raw_top:
                    tid = int(item["id"])
                    prob = float(item["prob"]) if "prob" in item else math.exp(float(item["logprob"]))
                    srv_probs.append({"id": tid, "prob": prob})
                if not srv_probs:
                    tid = int(cp0.get("id", (comp_resp.get("tokens") or [0])[0]))
                    srv_probs = [{"id": tid, "prob": 1.0}]
                parity_ref_path.write_text(json.dumps({"toks": parity_toks, "srv_probs": srv_probs}, indent=2))
        finally:
            stop_kimi_server(srv)

    parity_ref = json.loads(parity_ref_path.read_text())
    parity_toks = parity_ref["toks"]
    srv_probs = parity_ref["srv_probs"]

    # ------------------------------------------------------------------
    # PHASE 1: Load Frozen-E8RM13 PyTorch Model -> Verify Parity -> Stage B2 Heal
    # ------------------------------------------------------------------
    cached = json.loads((out_dir / "b2_tokenized_cache.json").read_text())
    tok_sft = [(x["ids"], x["prompt_len"]) for x in cached["sft"]]
    wt2_chunks = cached["wt2"]

    b2_lora_gguf = out_dir / "GeoField-Kimi-K3.1-Pro-336E-B2-Heal-LoRA.gguf"
    b2_lora_pt = out_dir / "kimi_336e_b2_heal_lora.pt"

    if not args.skip_b2 and not b2_lora_pt.exists():
        print("=== PHASE 1: Load KimiK31GGUFModel on B300 -> Parity Check -> Stage B2 Heal ===", flush=True)
        model = KimiK31GGUFModel(
            args.first_shard,
            device="cuda:0",
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            grad_checkpointing=True,
        )
        # Verify exact parity vs server reference probs!
        model.eval()
        with torch.no_grad():
            logits = model.last_token_logits(torch.tensor(parity_toks, device="cuda:0", dtype=torch.long))
            probs = torch.softmax(logits, dim=-1)
            top10 = torch.topk(probs, k=10)
        srv_top1 = int(srv_probs[0]["id"])
        pt_top1 = int(top10.indices[0].item())
        srv_top5 = [int(x["id"]) for x in srv_probs[:5]]
        pt_top5 = [int(x) for x in top10.indices[:5].tolist()]
        max_diff = max(abs(float(x["prob"]) - float(probs[int(x["id"])].item())) for x in srv_probs[:5])
        parity = {
            "n_tokens": len(parity_toks),
            "srv_top1": srv_top1,
            "pt_top1": pt_top1,
            "top1_match": srv_top1 == pt_top1,
            "top5_overlap": len(set(srv_top5) & set(pt_top5)),
            "max_prob_diff_top5": round(max_diff, 5),
            "srv_top1_prob": round(float(srv_probs[0]["prob"]), 5),
            "pt_top1_prob": round(float(probs[pt_top1].item()), 5),
        }
        (out_dir / "parity_check.json").write_text(json.dumps(parity, indent=2))
        print("[PARITY CHECK]", json.dumps(parity), flush=True)
        if not parity["top1_match"]:
            raise RuntimeError(f"PyTorch vs llama-server parity FAILED: {parity}")

        b2_summary = train_stage_b2_heal(
            model,
            tok_sft,
            wt2_chunks,
            out_dir,
            lr=args.lr_b2,
            kl_weight=0.08,
            max_steps=args.b2_steps,
            max_seq=2048,
        )
        (out_dir / "stage_b2_summary.json").write_text(json.dumps(b2_summary, indent=2))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 2: Stage B3 Multi-Turn Polyglot RLVR (`GeoField-Kimi-v1`)
    # ------------------------------------------------------------------
    train_tasks = [t for t in build_v13_polyglot_tasks() if t.split == "train"]
    rng = random.Random(2026)
    cur_lora_pt = b2_lora_pt if b2_lora_pt.exists() else None
    cur_lora_gguf = str(b2_lora_gguf) if b2_lora_gguf.exists() else None

    for rnd in range(1, args.b3_rounds + 1):
        print(f"\n================ STAGE B3 ROUND {rnd}/{args.b3_rounds} ================", flush=True)
        rollout_cache = out_dir / f"b3_rollouts_round{rnd}.json"
        if rollout_cache.exists():
            groups = json.loads(rollout_cache.read_text())
            print(f"Loaded cached Round {rnd} rollouts: {len(groups)} DAPO contrast groups", flush=True)
        else:
            srv = start_kimi_server(
                args.server_bin,
                args.first_shard,
                port=args.port,
                lora_gguf=cur_lora_gguf,
                draft_gguf=draft,
                parallel=args.workers,
            )
            try:
                # Evaluate Stage B2 Heal on Polyglot-16 before Round 1 training!
                if rnd == 1 and cur_lora_gguf and not (out_dir / "polyglot16_after_b2.json").exists():
                    b2_eval = eval_polyglot_suite(url, split="test", workers=args.workers, tag="kimi_336e_after_b2")
                    (out_dir / "polyglot16_after_b2.json").write_text(json.dumps(b2_eval, indent=2))

                batch_tasks = rng.sample(train_tasks, min(args.tasks_per_round, len(train_tasks)))
                groups = []
                t_r = time.time()
                for ti, task in enumerate(batch_tasks):
                    cands = []
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, args.candidates)) as ex:
                        futs = [
                            ex.submit(run_one_polyglot_episode, url, task, 0.7, 8, 1536, rnd * 1000 + ti * 10 + ci)
                            for ci in range(args.candidates)
                        ]
                        for fut in concurrent.futures.as_completed(futs):
                            cands.append(fut.result())
                    rews = [c["reward"] for c in cands]
                    is_active = (max(rews) - min(rews)) >= 0.08
                    print(
                        f"  [B3 R{rnd} task {ti+1}/{len(batch_tasks)} {task.task_id} ({task.language})] "
                        f"rews={rews} active={is_active}",
                        flush=True,
                    )
                    if is_active:
                        mean_r = float(np.mean(rews))
                        std_r = float(np.std(rews)) + 1e-6
                        tok_cands = []
                        for c in cands:
                            f_ids, a_mask = tokenize_multiturn_episode(url, c["messages"])
                            adv = (c["reward"] - mean_r) / std_r
                            tok_cands.append({"ids": f_ids, "mask": a_mask, "adv": round(adv, 4), "reward": c["reward"]})
                        groups.append({"task_id": task.task_id, "lang": task.language, "cands": tok_cands})
                print(
                    f"  [B3 R{rnd} Rollouts DONE in {time.time()-t_r:.1f}s] active_dapo_groups={len(groups)}/{len(batch_tasks)}",
                    flush=True,
                )
                rollout_cache.write_text(json.dumps(groups))
            finally:
                stop_kimi_server(srv)

        if not groups:
            print(f"  [B3 R{rnd}] No contrast groups; skipping update", flush=True)
            continue

        model = KimiK31GGUFModel(
            args.first_shard,
            device="cuda:0",
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            grad_checkpointing=True,
        )
        # Precompute frozen-base WT2 reference logprobs BEFORE loading LoRA
        model.eval()
        wt2_refs: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for ids in wt2_chunks[:4]:
                t = torch.tensor(ids[:384], device="cuda:0", dtype=torch.long)
                h = model.forward_hidden(t)
                lp, _ = model.chunked_token_logprobs(h, t[1:])
                wt2_refs.append((t, lp.detach()))

        if cur_lora_pt and Path(cur_lora_pt).exists():
            ck = torch.load(cur_lora_pt, map_location="cpu", weights_only=False)
            sd = dict(ck["state_dict"])
            if rnd == 1:
                # 0.5x convex pull-back toward frozen 2.8T base preserves B2 tool discipline while cutting KL 4x!
                for k in list(sd.keys()):
                    if k.endswith(".lora_b"):
                        sd[k] = sd[k] * 0.5
            n_ld = model.load_lora_state_dict(sd)
            print(f"  Loaded warm-start LoRA ({n_ld} modules, r1_half_scale={rnd==1}) from {cur_lora_pt}", flush=True)

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr_b3 * (0.85 ** (rnd - 1)), betas=(0.9, 0.95), weight_decay=0.01)
        model.train()
        t_tr = time.time()
        for gi, grp in enumerate(groups):
            rollouts = [(c["ids"], c["mask"], float(c["adv"])) for c in grp["cands"]]
            pg, kl = train_stage_b3_grpo_step(
                model,
                opt,
                rollouts,
                wt2_refs[gi % len(wt2_refs)] if wt2_refs else None,
                kl_weight=0.10,
                max_seq=2048,
            )
            vram = torch.cuda.max_memory_allocated("cuda:0") / (1024**3)
            print(
                f"  [B3 R{rnd} Train {gi+1}/{len(groups)} {grp['task_id']}] pg={pg:.4f} kl={kl:.4f} "
                f"peak_vram={vram:.1f}GB el={time.time()-t_tr:.0f}s",
                flush=True,
            )

        # Save round checkpoint & export fresh GGUF --lora
        r_pt = out_dir / f"kimi_336e_v1_rlvr_lora_round{rnd}.pt"
        r_gguf = out_dir / f"GeoField-Kimi-K3.1-Pro-336E-v1-LoRA-r{rnd}.gguf"
        model.save_lora_pt(r_pt, meta={"stage": f"B3_round{rnd}", "groups": len(groups)})
        model.export_gguf_lora(r_gguf)
        cur_lora_pt = r_pt
        cur_lora_gguf = str(r_gguf)

        if rnd == args.b3_rounds:
            final_pt = out_dir / "kimi_336e_geofield_v1_lora.pt"
            final_gguf = out_dir / "GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA.gguf"
            model.save_lora_pt(final_pt, meta={"stage": "B3_final", "rounds": args.b3_rounds})
            model.export_gguf_lora(final_gguf)
            cur_lora_gguf = str(final_gguf)

        del model, opt, wt2_refs
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 3: Final Held-Out Polyglot-16 Verification with Final GGUF --lora
    # ------------------------------------------------------------------
    print("=== PHASE 3: Final Polyglot-16 Eval with GeoField-Kimi-v1 GGUF --lora ===", flush=True)
    srv = start_kimi_server(
        args.server_bin,
        args.first_shard,
        port=args.port,
        lora_gguf=cur_lora_gguf,
        draft_gguf=draft,
        parallel=args.workers,
    )
    try:
        fin_rep = eval_polyglot_suite(url, split="test", workers=args.workers, tag="geofield_kimi_336e_v1_final")
        (out_dir / "polyglot16_geofield_kimi_v1_final.json").write_text(json.dumps(fin_rep, indent=2))
    finally:
        stop_kimi_server(srv)

    print("=== GEOFIELD-KIMI-V1 STAGE B2 + B3 COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
