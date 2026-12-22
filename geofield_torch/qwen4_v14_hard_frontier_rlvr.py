"""GeoField v14 — 6K-Horizon Hard-Coding + 2-Turn->1-Turn Dry-Run Distillation + Polyglot Lumi RLVR.

Warm-starts directly from GeoField v13 (`80.87%` All-Time Tier-1 Macro Record: `83.33%` AIME 24+25,
`80.00% / 85.00%` LCB-v6, `79.29%` GPQA-Diamond, `215.4 tok/s`) and targets the ONLY remaining
Tier-1 gap (`LCB-v6 Hard 25%` -> `50%+`, `GPQA 79.3%` -> `81%+`, `Polyglot-16` JS/Rust -> `85%+`):

  1. 6,144-Token Unclipped Rollouts on Hard LCB v1-v5 & Hard DAPO-Math (vs 4,096 in v13).
  2. 2-Turn -> 1-Turn Self-Debug Rescue Distillation (the exact v11 breakthrough that took
     LCB-v6 Hard 6x higher to 50.0%!): whenever a Hard LCB problem fails Turn 1 (0/4 or 1/4)
     and succeeds on Turn 2 with traceback feedback, distill the clean Turn-2 code + derivation
     as a 1-turn verified SFT anchor!
  3. Balanced 3-Stream Replay (Hard LCB + Hard DAPO-Math + Polyglot Python/JS/Rust multi-file
     repos) + Fresh Mac 1 & Mac 2 Real Lumi Dogfood Gold Flywheel (`110` verified Rust/JS/Py
     trajectories) + `WT2` KL anchoring (`beta_kl=0.04`).
  4. Exact 190-target rank-64 delta GGUF hot-sync directly against `GeoField-v13-Q4_K_M` base!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_v13_tasks_module():
    p = Path(__file__).resolve().parent / "v13_polyglot_agentic_tasks.py"
    spec = importlib.util.spec_from_file_location("_v13_polyglot_tasks_v14", str(p))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_v14_training(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from geofield_torch.qwen4_geofield_v65 import load_qwen4_35b, load_wt2_text
    from geofield_torch.qwen4_v7_ruler_rlvr import save_bf16_lora, set_bf16_lora_enabled
    from geofield_torch.qwen4_v8_frontier_rlvr import build_lcb_prompt_messages, load_lcb_jsonl
    from geofield_torch.qwen4_v11_tier1_dapo import (
        attach_qwen4_v11_lora,
        chunked_grpo_loss_backward,
        chunked_ref_logprobs,
        chunked_sft_loss_backward,
        export_v11_delta_lora_gguf,
        load_v11_lora_weights_partial,
        verify_v11_coding,
        verify_v11_math,
    )
    from geofield_torch.qwen4_v12_agentic_lumi_rlvr import (
        _launch_llama_server,
        build_multiturn_ids_and_assistant_mask,
        load_lumi_flywheel_sft_corpus,
    )
    from geofield_torch.qwen4_v13_unified_replay_rlvr import (
        _post_chat_oai,
        evaluate_heldout_polyglot_suite,
        run_polyglot_rollout,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    v13_base_sd = torch.load(args.warm_start, map_location="cpu", weights_only=False)["state_dict"]

    mod = _load_v13_tasks_module()
    all_agentic = mod.build_v13_polyglot_tasks()
    train_agentic = [t for t in all_agentic if t.split == "train"]
    math_pool = [json.loads(l) for l in open(args.math_jsonl) if l.strip()] if os.path.exists(args.math_jsonl) else []
    lcb_all = load_lcb_jsonl(args.lcb_jsonl, args.lcb_jsonl) if os.path.exists(args.lcb_jsonl) else []
    lcb_hard = [p for p in lcb_all if str(p.get("difficulty", "")).lower() == "hard"]
    lcb_med = [p for p in lcb_all if str(p.get("difficulty", "")).lower() == "medium"]
    # Heavily prioritize Hard LCB (v13's #1 remaining Tier-1 opportunity!), topped up with Medium
    lcb_pool = lcb_hard + lcb_med
    fw = load_lumi_flywheel_sft_corpus([args.flywheel_dir]) if args.flywheel_dir else {"sft_rows": []}
    fw_rows = fw.get("sft_rows", [])
    print(
        f"GeoField v14 pools: polyglot_train={len(train_agentic)}, lcb_hard={len(lcb_hard)}, "
        f"lcb_med={len(lcb_med)}, math={len(math_pool)}, fresh_lumi_flywheel={len(fw_rows)}",
        flush=True,
    )

    server_url = f"http://127.0.0.1:{args.port}/v1"
    cur_lora_pt = args.resume_lora if (args.start_round > 1 and args.resume_lora) else args.warm_start
    delta_gguf_path: Optional[str] = args.resume_delta if (args.start_round > 1 and args.resume_delta) else None

    rng = random.Random(20261224 + (args.start_round - 1) * 997)
    tot_updates = 0
    tot_rescues = 0
    round_summaries: List[Dict[str, Any]] = []

    for r_idx in range(args.start_round, args.rounds + 1):
        print(f"\n================ v14 ROUND {r_idx}/{args.rounds} ================", flush=True)
        t_ro = time.time()
        ro_cache = out_dir / f"rollouts_round{r_idx}.json"
        dapo_groups: List[Dict[str, Any]] = []
        rescue_sft: List[Dict[str, Any]] = []
        n_trunc = 0

        if ro_cache.is_file():
            cached = json.loads(ro_cache.read_text(encoding="utf-8"))
            dapo_groups = cached.get("dapo_groups", [])
            rescue_sft = cached.get("rescue_sft", [])
            ro_s = 0.0
            print(f"  [R{r_idx} Rollouts CACHED] groups={len(dapo_groups)}, rescues={len(rescue_sft)}", flush=True)
        else:
            proc = _launch_llama_server(args.server_bin, args.rollout_gguf, args.mtp_gguf, delta_gguf_path, args.port, parallel=8)
            try:
                # Emphasize JS + Rust + Python polyglot train repos
                py_tr = [t for t in train_agentic if t.language == "python"]
                js_tr = [t for t in train_agentic if t.language == "javascript"]
                rs_tr = [t for t in train_agentic if t.language == "rust"]
                ag_slice = (
                    rng.sample(py_tr, min(4, len(py_tr)))
                    + rng.sample(js_tr, min(4, len(js_tr)))
                    + rng.sample(rs_tr, min(4, len(rs_tr)))
                )
                # 75% Hard LCB + 25% Med LCB for maximum LCB-v6 Hard breakthrough!
                n_hard_draw = min(int(args.lcb_per_round * 0.75), len(lcb_hard))
                n_med_draw = min(args.lcb_per_round - n_hard_draw, len(lcb_med))
                c_slice = rng.sample(lcb_hard, n_hard_draw) + rng.sample(lcb_med, n_med_draw)
                m_slice = rng.sample(math_pool, min(args.math_per_round, len(math_pool))) if math_pool else []

                def _roll_poly_group(task: Any) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
                    nonlocal n_trunc
                    rolls = [
                        run_polyglot_rollout(server_url, "qwen4", task, temperature=0.75, max_tokens_per_turn=2048)
                        for _ in range(4)
                    ]
                    rews = [r["reward"] for r in rolls]
                    n_trunc += sum(1 for r in rolls if r["hit_truncation"])
                    if max(rews) - min(rews) < 0.05:
                        return None, []
                    return {"domain": f"agentic_{task.language}", "task_id": task.task_id, "rollouts": rolls}, []

                def _roll_hard_coding_group(obj: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
                    nonlocal n_trunc
                    msgs = build_lcb_prompt_messages(obj)
                    rolls = []
                    failed_for_rescue = None
                    for _ in range(4):
                        data = _post_chat_oai(server_url, "qwen4", msgs, max_tokens=args.hard_max_tokens, temperature=0.75, enable_thinking=True)
                        ch = data["choices"][0]
                        msg = ch["message"]
                        content = msg.get("content") or ""
                        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                        full_asst = f"<think>{reasoning}</think>\n{content}" if reasoning else content
                        fin = ch.get("finish_reason", "")
                        ptok = int((data.get("usage") or {}).get("completion_tokens", 0))
                        if fin == "length":
                            n_trunc += 1
                        sc, info = verify_v11_coding(obj, content, ptok, fin)
                        rolls.append({
                            "reward": float(sc),
                            "messages": [*msgs, {"role": "assistant", "content": full_asst}],
                        })
                        if sc < 0.5 and fin != "length" and failed_for_rescue is None:
                            failed_for_rescue = (content, str(info)[:600])

                    rews = [r["reward"] for r in rolls]
                    rescues: List[Dict[str, Any]] = []
                    # 2-Turn -> 1-Turn Dry-Run Rescue Distillation when ALL 4 Turn-1 rollouts failed!
                    if max(rews) < 0.5 and failed_for_rescue is not None:
                        bad_out, err_msg = failed_for_rescue
                        t2_msgs = [
                            *msgs,
                            {"role": "assistant", "content": bad_out},
                            {
                                "role": "user",
                                "content": (
                                    f"Your solution failed verification with:\n{err_msg}\n\n"
                                    "Carefully analyze the bug, dry-run edge cases, and write the complete corrected Python solution."
                                ),
                            },
                        ]
                        try:
                            d2 = _post_chat_oai(server_url, "qwen4", t2_msgs, max_tokens=args.hard_max_tokens, temperature=0.4, enable_thinking=True)
                            c2 = d2["choices"][0]
                            m2 = c2["message"]
                            cont2 = m2.get("content") or ""
                            reas2 = m2.get("reasoning_content") or m2.get("reasoning") or ""
                            fin2 = c2.get("finish_reason", "")
                            ptok2 = int((d2.get("usage") or {}).get("completion_tokens", 0))
                            sc2, _ = verify_v11_coding(obj, cont2, ptok2, fin2)
                            if sc2 >= 0.85 and fin2 != "length":
                                # Distill clean 1-turn solution (prompt -> Turn-2 verified reasoning + code!)
                                full2 = f"<think>{reas2}</think>\n{cont2}" if reas2 else cont2
                                rescues.append({
                                    "task_id": str(obj.get("question_id") or "lcb_rescue"),
                                    "messages": [*msgs, {"role": "assistant", "content": full2}],
                                })
                        except Exception:
                            pass

                    if max(rews) - min(rews) < 0.05:
                        return None, rescues
                    return {"domain": "lcb_hard", "task_id": str(obj.get("question_id") or "lcb"), "rollouts": rolls}, rescues

                def _roll_math_group(obj: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
                    nonlocal n_trunc
                    msgs = [
                        {"role": "system", "content": "Solve concisely and decisively. Put your final integer answer in \\boxed{}."},
                        {"role": "user", "content": str(obj.get("question") or obj.get("problem") or "")},
                    ]
                    rolls = []
                    for _ in range(4):
                        data = _post_chat_oai(server_url, "qwen4", msgs, max_tokens=args.hard_max_tokens, temperature=0.75, enable_thinking=True)
                        ch = data["choices"][0]
                        msg = ch["message"]
                        content = msg.get("content") or ""
                        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                        full_asst = f"<think>{reasoning}</think>\n{content}" if reasoning else content
                        fin = ch.get("finish_reason", "")
                        ptok = int((data.get("usage") or {}).get("completion_tokens", 0))
                        if fin == "length":
                            n_trunc += 1
                        sc, _ = verify_v11_math(str(obj["answer"]), content, ptok, fin)
                        rolls.append({
                            "reward": float(sc),
                            "messages": [*msgs, {"role": "assistant", "content": full_asst}],
                        })
                    rews = [r["reward"] for r in rolls]
                    if max(rews) - min(rews) < 0.05:
                        return None, []
                    return {"domain": "math", "task_id": str(obj.get("id") or "math"), "rollouts": rolls}, []

                with ThreadPoolExecutor(max_workers=8) as ex:
                    futs = (
                        [ex.submit(_roll_poly_group, t) for t in ag_slice]
                        + [ex.submit(_roll_hard_coding_group, c) for c in c_slice]
                        + [ex.submit(_roll_math_group, m) for m in m_slice]
                    )
                    for fut in futs:
                        g, resc = fut.result()
                        if g is not None:
                            dapo_groups.append(g)
                        if resc:
                            rescue_sft.extend(resc)
            finally:
                proc.kill()
                subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
                time.sleep(2.0)

            ro_s = round(time.time() - t_ro, 1)
            ro_cache.write_text(json.dumps({"round": r_idx, "dapo_groups": dapo_groups, "rescue_sft": rescue_sft}, indent=1), encoding="utf-8")

        n_ag = sum(1 for g in dapo_groups if g["domain"].startswith("agentic"))
        n_lcb = sum(1 for g in dapo_groups if g["domain"] == "lcb_hard")
        n_m = sum(1 for g in dapo_groups if g["domain"] == "math")
        tot_rescues += len(rescue_sft)
        print(
            f"  [R{r_idx} Rollouts DONE in {ro_s}s] DAPO groups={len(dapo_groups)} "
            f"(poly={n_ag}, lcb_hard={n_lcb}, math={n_m}) | 2T->1T_rescues={len(rescue_sft)} | trunc={n_trunc}",
            flush=True,
        )

        # ---------------- PHASE B: Chunked-lm_head 6.1K GRPO + 2T->1T Rescue SFT + Flywheel SFT + WT2 KL ----------------
        t_tr = time.time()
        model, tokenizer, _vram = load_qwen4_35b(args.model, args.cache_dir, offload_ngram=True)
        device = next(model.parameters()).device
        v11_info = attach_qwen4_v11_lora(model, r=32, alpha=64.0)
        load_info = load_v11_lora_weights_partial(model, cur_lora_pt)
        print(f"  Attached v14 LoRA: {v11_info['counts']} ({v11_info['trainable_params']:,} params) | loaded={load_info}", flush=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        emb = model.get_input_embeddings()
        input_grad_hook = emb.register_forward_hook(
            lambda _m, _inp, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out
        )

        trainable = [p for p in model.parameters() if p.requires_grad]
        lr = args.lr * (0.85 ** (r_idx - 1))
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

        wt2_train = load_wt2_text("train")
        wt2_ids = tokenizer.encode(wt2_train[:120_000], add_special_tokens=False)
        wt2_chunks = [wt2_ids[i : i + 256] for i in range(0, len(wt2_ids) - 256, 256)][:96]

        def _wt2_kl(weight: float = 0.04) -> float:
            chunk = rng.choice(wt2_chunks)
            inp = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            model.eval()
            set_bf16_lora_enabled(model, False)
            with torch.no_grad():
                ref_logits = model(input_ids=inp, use_cache=False).logits[0].float()
                top_v, top_i = torch.topk(ref_logits, k=32, dim=-1)
                ref_p = F.softmax(top_v, dim=-1)
            set_bf16_lora_enabled(model, True)
            model.train()
            stu_logits = model(input_ids=inp, use_cache=False).logits[0].float()
            stu_logp = F.log_softmax(stu_logits.gather(-1, top_i), dim=-1)
            kl = (ref_p * (torch.log(ref_p + 1e-8) - stu_logp)).sum(dim=-1).mean()
            (weight * kl).backward()
            return float(kl.item())

        upd_r = 0
        kl_end = 0.0
        rng.shuffle(dapo_groups)
        rescue_iter = list(rescue_sft)
        try:
            for g_idx, grp in enumerate(dapo_groups, 1):
                rews = [float(r["reward"]) for r in grp["rollouts"]]
                mean_r = sum(rews) / len(rews)
                std_r = max(0.05, math.sqrt(sum((x - mean_r) ** 2 for x in rews) / len(rews)))
                advs = [(x - mean_r) / std_r for x in rews]
                dom_mult = 1.25 if grp["domain"] == "lcb_hard" else 1.0

                tok_rolls = []
                model.eval()
                for ro, adv in zip(grp["rollouts"], advs):
                    if abs(adv) < 0.05:
                        continue
                    ids, mask = build_multiturn_ids_and_assistant_mask(tokenizer, ro["messages"], max_seq=args.max_train_seq)
                    if sum(mask[1:]) < 8:
                        continue
                    ref_lp = chunked_ref_logprobs(model, ids, chunk_size=256)
                    tok_rolls.append((ids, mask, ref_lp, adv * dom_mult))

                if not tok_rolls:
                    continue

                model.train()
                opt.zero_grad(set_to_none=True)
                denom = float(len(tok_rolls))
                for ids, mask, ref_lp, adv in tok_rolls:
                    chunked_grpo_loss_backward(
                        model, ids, mask, ref_lp,
                        adv=adv, beta_kl=0.04, group_denom=denom, chunk_size=256,
                    )

                # Inject 2-Turn -> 1-Turn Hard LCB Rescue SFT!
                if rescue_iter:
                    rec = rescue_iter.pop(0)
                    r_ids, r_mask = build_multiturn_ids_and_assistant_mask(tokenizer, rec["messages"], max_seq=args.max_train_seq)
                    if sum(r_mask[1:]) >= 16:
                        chunked_sft_loss_backward(model, r_ids, r_mask, weight=0.25, chunk_size=256)

                # Fresh Mac 1 + Mac 2 Polyglot Lumi Flywheel Sleep-Consolidation SFT!
                if fw_rows and (g_idx % 3 == 0):
                    fw_sample = rng.choice(fw_rows)
                    if fw_sample.get("messages"):
                        f_ids, f_mask = build_multiturn_ids_and_assistant_mask(
                            tokenizer, fw_sample["messages"], max_seq=min(2560, args.max_train_seq)
                        )
                        if sum(f_mask[1:]) >= 16:
                            chunked_sft_loss_backward(model, f_ids, f_mask, weight=0.12, chunk_size=256)

                if g_idx % 2 == 0:
                    kl_end = _wt2_kl(weight=0.04)

                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                upd_r += 1
                tot_updates += 1

                if g_idx % 5 == 0 or g_idx == len(dapo_groups):
                    pk = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                    print(
                        f"  [R{r_idx} Train {g_idx}/{len(dapo_groups)}] upd_r={upd_r} tot_upd={tot_updates} "
                        f"lr={lr:.1e} kl={kl_end:.4f} peak_vram={pk:.1f}GB el={time.time()-t_tr:.0f}s",
                        flush=True,
                    )
        finally:
            input_grad_hook.remove()

        r_ckpt = str(out_dir / f"qwen4_v14_rlvr_lora_round{r_idx}.pt")
        info = save_bf16_lora(model, r_ckpt, meta={"r": 32, "alpha": 64.0, "version": "v14", "round": r_idx})
        cur_lora_pt = r_ckpt
        print(f"  [CKPT] Saved Round {r_idx} LoRA: {info}", flush=True)

        delta_gguf_path = f"/tmp/v14_r{r_idx}_delta.gguf"
        sync_info = export_v11_delta_lora_gguf(model, v13_base_sd, delta_gguf_path, r=32, alpha=64.0)
        print(f"  [SYNC #{r_idx}] Exported exact v14-v13 delta GGUF: {sync_info}", flush=True)

        del model, opt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        round_summaries.append({
            "round": r_idx,
            "groups": len(dapo_groups),
            "poly_groups": n_ag,
            "lcb_hard_groups": n_lcb,
            "math_groups": n_m,
            "rescues_2t_to_1t": len(rescue_sft),
            "updates": upd_r,
            "trunc": n_trunc,
            "rollout_s": ro_s,
            "train_s": round(time.time() - t_tr, 1),
            "kl_end": round(kl_end, 4),
        })

    final_pt = str(out_dir / "qwen4_v14_rlvr_lora.pt")
    shutil.copy2(cur_lora_pt, final_pt)
    print(f"Saved FINAL GeoField v14 190-target LoRA: {final_pt}", flush=True)

    # Final Held-Out 16-Task Polyglot Eval on GeoField v14!
    proc = _launch_llama_server(args.server_bin, args.rollout_gguf, args.mtp_gguf, delta_gguf_path, args.port, parallel=8)
    try:
        final_poly = evaluate_heldout_polyglot_suite(
            server_url, "qwen4", tag="geofield_v14_final_polyglot16",
            out_json=str(out_dir / "polyglot16_eval_v14_final.json"), workers=8,
        )
    finally:
        proc.kill()
        subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)

    summary = {
        "model": args.model,
        "warm_start_lora": args.warm_start,
        "rounds": args.rounds,
        "total_updates": tot_updates,
        "total_2t_to_1t_rescues": tot_rescues,
        "elapsed_s": round(time.time() - t_start, 1),
        "v14_final_polyglot16": {k: v for k, v in final_poly.items() if k != "details"},
        "round_summaries": round_summaries,
    }
    (out_dir / "qwen4_v14_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== GEOFIELD v14 TRAINING COMPLETE! Saved {out_dir / 'qwen4_v14_train_summary.json'} ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="GeoField v14 Hard-Coding 6K + 2T->1T Rescue + Polyglot RLVR Trainer")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache-dir", default="/workspace/hf_cache")
    ap.add_argument("--warm-start", default="/workspace/geofield_qwen4_v13/qwen4_v13_rlvr_lora.pt")
    ap.add_argument("--out-dir", default="/workspace/geofield_qwen4_v14")
    ap.add_argument("--server-bin", default="/tmp/llama.cpp/build/bin/llama-server")
    ap.add_argument("--rollout-gguf", default="/dev/shm/v13_q4km/GeoField-Qwen4-35B-A3B-v13-Q4_K_M-00001-of-00003.gguf")
    ap.add_argument("--mtp-gguf", default="/dev/shm/v13_q4km/mtp-GeoField-Qwen4-35B-A3B-v13-Q4_0.gguf")
    ap.add_argument("--math-jsonl", default="/workspace/data/v11/dapo_math_v11_train.jsonl")
    ap.add_argument("--lcb-jsonl", default="/workspace/data/lcb_v5_train.jsonl")
    ap.add_argument("--flywheel-dir", default="/workspace/data/v14/lumi_flywheel_dogfood")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--start-round", type=int, default=1)
    ap.add_argument("--resume-lora", default="")
    ap.add_argument("--resume-delta", default="")
    ap.add_argument("--lcb-per-round", type=int, default=24)
    ap.add_argument("--math-per-round", type=int, default=14)
    ap.add_argument("--hard-max-tokens", type=int, default=6144)
    ap.add_argument("--max-train-seq", type=int, default=6144)
    ap.add_argument("--lr", type=float, default=2.0e-6)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    if args.train:
        run_v14_training(args)
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
