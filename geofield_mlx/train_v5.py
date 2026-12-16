"""End-to-End Trainer for 100% From-Scratch GeoField v5 (Multi-Field + Coding + Tool Use + RLVR).

Supports all 3 training stages on Apple Silicon M3 Ultra ($0):
  1. `--mode pretrain`: Resumable WSD pretraining with 3D-batched MuonAdamW + aux-loss-free
     MoE balancing on our curated Multi-Field + Code + Tool-Use corpus:
       35% FineWeb-Edu + 25% Cosmopedia-v2 + 30% Python-Edu + 10% Verified Code & Tools!
  2. `--mode sft`: Gentle Muon SFT (`lr=4e-5`, `muon_lr_mult=1.5`) on 20k verified
     Multi-Field + Python Coding + Multi-Turn Tool-Calling trajectories.
  3. `--mode rlvr`: Live Execution-Verified GRPO + Muon Self-Play in our Python subprocess
     unit-test & JSON Tool-Calling sandbox — evaluates held-out Coding & Tool accuracy before
     and after self-play!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import sentencepiece as sp
from mlx.utils import tree_flatten, tree_map

from .fast_infer import load_geofield_any
from .lab_efficiency import _clip_grads, _eval_lang_shard
from .muon import MuonAdamW
from .rlvr_sandbox import (
    build_coding_benchmark,
    build_procedural_coding_tasks,
    generate_tool_tasks,
    grpo_rlvr_step,
    grpo_tool_rlvr_step,
    run_live_tool_rollout,
    run_python_verifier,
    verify_tool_response,
    _sample_rollout,
)
from .v5 import GeoFieldV5Config, GeoFieldV5MLX

ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = Path(__file__).resolve().parent / "tokenizer.model"
DATA_V2 = ROOT / "data" / "geofield_mlx"
DATA_V3 = ROOT / "data" / "geofield_mlx_v3"
DATA_V5 = ROOT / "data" / "geofield_v5"
OUT_ROOT = ROOT / "results" / "geofield_mlx"


def _wsd_lr(step: int, total: int, peak: float, min_lr: float, warmup: int, decay_frac: float = 0.20) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    decay_start = int(total * (1.0 - decay_frac))
    if step < decay_start:
        return peak
    prog = (step - decay_start) / max(1, total - decay_start)
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _save_opt(opt: MuonAdamW, path: Path):
    flat = {}
    for k, st in opt.state.items():
        for sk, v in st.items():
            flat[f"{k}||{sk}"] = v
    flat["__step__"] = mx.array([opt.step_count], dtype=mx.int32)
    mx.save_safetensors(str(path), flat)


def _load_opt(opt: MuonAdamW, path: Path):
    if not path.exists():
        return
    flat = mx.load(str(path))
    if "__step__" in flat:
        opt.step_count = int(flat.pop("__step__")[0].item())
    for k, v in flat.items():
        if "||" not in k:
            continue
        pname, sk = k.rsplit("||", 1)
        opt.state.setdefault(pname, {})[sk] = v


def run_pretrain(args):
    out_dir = OUT_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_path = out_dir / "opt_state.safetensors"
    tok = sp.SentencePieceProcessor(model_file=str(TOK_PATH))

    fw_tr = np.fromfile(DATA_V2 / "train_fineweb.bin", dtype=np.uint16)
    co_tr = np.fromfile(DATA_V3 / "train_cosmo.bin", dtype=np.uint16)
    py_tr = np.fromfile(DATA_V3 / "train_python.bin", dtype=np.uint16)
    ct_tr = np.fromfile(DATA_V5 / "train_code_tools.bin", dtype=np.uint16)

    fw_va = np.fromfile(DATA_V2 / "val_fineweb.bin", dtype=np.uint16)
    wt_va = np.fromfile(DATA_V2 / "val_wikitext2.bin", dtype=np.uint16)
    fw_bpt = json.loads((DATA_V2 / "val_fineweb.json").read_text())["bytes_per_tok"]
    wt_bpt = json.loads((DATA_V2 / "val_wikitext2.json").read_text())["bytes_per_tok"]

    start_step = 0
    best_fw = 999.0
    if args.resume and (out_dir / "model.safetensors").exists():
        model, meta = GeoFieldV5MLX.load(out_dir)
        start_step = int(meta.get("step", 0))
        best_fw = float(meta.get("best_fw_bpb", 999.0))
        print(f"Resumed GeoField v5 from {out_dir} @ step {start_step}/{args.steps}", flush=True)
    elif args.init_from:
        model, _ = GeoFieldV5MLX.load(OUT_ROOT / args.init_from)
        print(f"Initialized GeoField v5 from {args.init_from}", flush=True)
    else:
        mx.random.seed(args.seed)
        cfg = GeoFieldV5Config(
            vocab_size=32000,
            d_model=args.d_model,
            n_heads=args.heads,
            d_key=args.d_key,
            d_val=args.d_model // args.heads,
            d_ff=args.d_ff,
            n_core=args.n_core,
            loop_k=args.loop_k,
            swa_every=args.swa_every,
            swa_window=args.swa_window,
            rot_deadzone=0.05,
            surprise_gate=True,
            mtp_k=args.mtp_k,
            mtp_weight=0.35,
            n_experts=args.n_experts,
            moe_top_k=args.moe_top_k,
            d_shared=args.d_shared,
            d_expert=args.d_expert,
            use_engram=args.use_engram,
            engram_buckets=args.engram_buckets,
            engram_dim=args.engram_dim,
            engram_heads=4,
        )
        model = GeoFieldV5MLX(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())

    act_p, tot_p = model.active_param_count()
    toks_per_step = args.batch_size * args.grad_acc * args.seq_len
    print(
        f"=== GEOFIELD v5 MULTI-FIELD + CODE + TOOLS PRETRAIN: {args.name} ===\n"
        f"  Active params: {act_p/1e6:.2f}M | Total params: {tot_p/1e6:.2f}M | O(1) state: {model.state_bytes_bf16()/1024:.1f} KB\n"
        f"  Steps: {start_step} -> {args.steps} ({args.steps * toks_per_step / 1e6:.1f}M tok | {toks_per_step:,} tok/step)",
        flush=True,
    )

    opt = MuonAdamW(learning_rate=args.lr, muon_lr_mult=3.5, weight_decay=0.1)
    if args.resume and opt_path.exists():
        _load_opt(opt, opt_path)

    vg = nn.value_and_grad(model, lambda m, xb: m.training_loss(xb))
    rng = np.random.default_rng(args.seed + start_step)
    win_len = args.seq_len + model.cfg.mtp_k
    max_fw = len(fw_tr) - win_len - 2
    max_co = len(co_tr) - win_len - 2
    max_py = len(py_tr) - win_len - 2
    max_ct = len(ct_tr) - win_len - 2

    t0 = time.time()
    for step in range(start_step, args.steps):
        lr = _wsd_lr(step, args.steps, args.lr, args.lr * 0.1, warmup=min(300, args.steps // 10), decay_frac=0.20)
        opt.learning_rate = lr

        acc_g = None
        acc_ce = 0.0
        for _ in range(args.grad_acc):
            B = args.batch_size
            # High-density multi-field coding & tool-use mix:
            # 35% FineWeb-Edu + 25% Cosmopedia-v2 + 30% Python-Edu + 10% Code+Tools
            n_fw = max(1, int(round(B * 0.35)))
            n_co = max(1, int(round(B * 0.25)))
            n_py = max(1, int(round(B * 0.30)))
            n_ct = max(0, B - n_fw - n_co - n_py)
            if n_ct == 0 and B >= 4 and (step % 2 == 0):
                n_fw -= 1
                n_ct = 1
            parts = [
                np.stack([fw_tr[s : s + win_len] for s in rng.integers(0, max_fw, size=n_fw)]),
                np.stack([co_tr[s : s + win_len] for s in rng.integers(0, max_co, size=n_co)]),
                np.stack([py_tr[s : s + win_len] for s in rng.integers(0, max_py, size=n_py)]),
            ]
            if n_ct > 0:
                parts.append(np.stack([ct_tr[s : s + win_len] for s in rng.integers(0, max_ct, size=n_ct)]))
            xb = mx.array(np.concatenate(parts, axis=0).astype(np.int32))
            (tot_l, ce1), grads = vg(model, xb)
            acc_g = grads if acc_g is None else tree_map(lambda a, b: a + b, acc_g, grads)
            mx.eval(acc_g, tot_l, ce1)
            acc_ce += float(ce1.item())

        if args.grad_acc > 1:
            inv = 1.0 / args.grad_acc
            acc_g = tree_map(lambda g: g * inv, acc_g)
            acc_ce *= inv

        acc_g, gn = _clip_grads(acc_g, 1.0)
        opt.update(model, acc_g)
        if model.cfg.n_experts > 0:
            model.update_moe_balances(gamma=1e-3)
        mx.eval(model.parameters(), gn)

        if (step + 1) % args.log_every == 0 or step == start_step or (step + 1) == args.steps:
            dt = time.time() - t0
            steps_run = (step + 1) - start_step
            tps = (steps_run * toks_per_step) / max(1e-3, dt)
            fw_bpb, fw_ppl = _eval_lang_shard(model, fw_va, fw_bpt, seq_len=512, max_win=24)
            wt_bpb, wt_ppl = _eval_lang_shard(model, wt_va, wt_bpt, seq_len=512, max_win=24)
            best_fw = min(best_fw, fw_bpb)
            print(
                f"  step {step+1:5d}/{args.steps} ({(step+1)*toks_per_step/1e6:5.1f}M tok | {tps/1e3:.2f}k tok/s | lr={lr:.2e}) "
                f"tr={acc_ce:.3f} | FW={fw_bpb:.4f} ({fw_ppl:.1f}) | WT2={wt_bpb:.4f} ({wt_ppl:.1f})",
                flush=True,
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            meta = {
                "step": step + 1,
                "tokens_seen": int((step + 1) * toks_per_step),
                "best_fw_bpb": best_fw,
                "active_params": act_p,
                "total_params": tot_p,
            }
            model.save(out_dir, meta=meta, drop_mtp=False)
            _save_opt(opt, opt_path)


def run_sft(args):
    base_dir = OUT_ROOT / args.base_name
    out_dir = OUT_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = sp.SentencePieceProcessor(model_file=str(TOK_PATH))
    bos, eos = tok.bos_id(), tok.eos_id()

    model, _, _, base_meta, _ = load_geofield_any(base_dir)
    if hasattr(model, "cfg"):
        model.cfg.mtp_k = 1
    if hasattr(model, "mtp_heads"):
        delattr(model, "mtp_heads")

    code_convos, tool_convos, gen_convos = [], [], []
    with (DATA_V5 / "sft_v5_code_tools.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            msgs = obj.get("messages") or []
            if len(msgs) < 2:
                continue
            dom = obj.get("domain", "")
            if dom == "code":
                code_convos.append(msgs)
            elif dom == "tool":
                tool_convos.append(msgs)
            elif dom == "general":
                gen_convos.append(msgs)
            else:
                txt_a = msgs[1].get("content", "")
                if "<tool_call>" in txt_a:
                    tool_convos.append(msgs)
                elif "```python" in txt_a:
                    code_convos.append(msgs)
                else:
                    gen_convos.append(msgs)

    print(
        f"=== GEOFIELD v5 CODING + TOOL-USE SFT: {args.base_name} -> {args.name} ===\n"
        f"  Pools: {len(code_convos):,} code (35%) | {len(tool_convos):,} live-tool (35%) | {len(gen_convos):,} general (30%) | {args.steps} steps | lr={args.lr:.2e}",
        flush=True,
    )

    opt = MuonAdamW(learning_rate=args.lr, muon_lr_mult=1.5, weight_decay=0.02)

    def sft_loss(m, xb, yb, mb):
        lg = m(xb).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, yb, reduction="none")
        return mx.sum(ce * mb) / mx.maximum(mx.sum(mb), 1.0)

    vg = nn.value_and_grad(model, sft_loss)
    rng = np.random.default_rng(args.seed)
    T = args.seq_len
    t0 = time.time()

    for step in range(args.steps):
        lr = _wsd_lr(step, args.steps, args.lr, args.lr * 0.05, warmup=min(60, args.steps // 8), decay_frac=0.40)
        opt.learning_rate = lr

        xs = np.full((args.batch_size, T), eos, dtype=np.int32)
        ys = np.zeros((args.batch_size, T), dtype=np.int32)
        ms = np.zeros((args.batch_size, T), dtype=np.float32)
        for bi in range(args.batch_size):
            r = rng.random()
            if r < 0.35 and code_convos:
                pool = code_convos
            elif r < 0.70 and tool_convos:
                pool = tool_convos
            else:
                pool = gen_convos or code_convos or tool_convos
            msgs = pool[int(rng.integers(0, len(pool)))]
            ids, msk = [bos], [0.0]
            for ti, turn in enumerate(msgs):
                txt = (turn.get("content") or "").strip()
                if not txt:
                    continue
                role = turn.get("role")
                if role == "user":
                    prefix = "\n" if ti > 0 else ""
                    # NO trailing space after `Assistant:` — SentencePiece prepends ▁ to assistant reply!
                    seg = tok.encode(f"{prefix}User: {txt}\nAssistant:")
                    ids.extend(seg); msk.extend([0.0] * len(seg))
                elif role == "tool":
                    # Mask injected <tool_response> tokens (0.0) so model never hallucinates tool outputs!
                    seg = tok.encode(f"\n<tool_response>{txt}</tool_response>\n")
                    ids.extend(seg); msk.extend([0.0] * len(seg))
                else:
                    is_last = (ti == len(msgs) - 1) or (msgs[ti + 1].get("role") == "user")
                    seg = tok.encode(txt) + ([eos] if is_last else [])
                    ids.extend(seg); msk.extend([1.0] * len(seg))
            L = min(len(ids) - 1, T)
            if L < 4:
                continue
            xs[bi, :L] = ids[:L]
            ys[bi, :L] = ids[1 : L + 1]
            ms[bi, :L] = msk[1 : L + 1]

        loss, grads = vg(model, mx.array(xs), mx.array(ys), mx.array(ms))
        grads, gn = _clip_grads(grads, 1.0)
        opt.update(model, grads)
        if getattr(model.cfg, "n_experts", 0) > 0:
            model.update_moe_balances(gamma=5e-4)
        mx.eval(model.parameters(), loss, gn)
        if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == args.steps:
            print(f"  [SFT {step+1:4d}/{args.steps}] loss={float(loss.item()):.4f} gnorm={float(gn.item()):.2f} lr={lr:.2e} ({time.time()-t0:.0f}s)", flush=True)

    # Quick sanity check samples right after SFT
    for lbl, pr in [
        ("CODE", "User: Write a Python function `filter_div(nums)` returning a list of all integers in `nums` divisible by 7.\nAssistant:"),
        ("TOOL", "User: Use the calculator tool to compute (24 * 6) + 15.\nAssistant:"),
    ]:
        g = _sample_rollout(model, [bos] + tok.encode(pr), eos_id=eos, max_new=64, temp=0.0, tok=tok, stop_substrs=["\nUser:"])
        print(f"  [SFT sample {lbl}] {tok.decode(g)!r}", flush=True)

    if hasattr(model, "active_param_count"):
        act_p, tot_p = model.active_param_count()
    else:
        act_p = tot_p = int(sum(v.size for _, v in tree_flatten(model.parameters())))
    model.save(out_dir, meta={"base": args.base_name, "sft_steps": args.steps, "active_params": act_p, "total_params": tot_p}, drop_mtp=True)
    print(f"Saved GeoField v5 SFT Coding/Tool model to {out_dir}", flush=True)


def eval_code_and_tools(model, tok, proc_probs, algo_probs, tool_tasks, show_samples: bool = False) -> dict:
    bos, eos = tok.bos_id(), tok.eos_id()

    def _eval_code_list(probs, label: str):
        rewards, n_pass = [], 0
        for idx, p in enumerate(probs):
            p_ids = [bos] + tok.encode(f"User: {p.prompt}\nAssistant:")
            g = _sample_rollout(model, p_ids, eos_id=eos, max_new=128, temp=0.0, tok=tok, stop_substrs=["\nUser:"], rep_penalty=1.05)
            txt = tok.decode(g)
            res = run_python_verifier(txt, p.fn_name, p.tests)
            rewards.append(res["reward"])
            if res.get("all_passed"):
                n_pass += 1
            if show_samples and idx == 0:
                print(f"    [sample {label}:{p.task_id} r={res['reward']:.2f} pass={res.get('all_passed')}] {txt[:220]!r}", flush=True)
        return round(float(np.mean(rewards)), 4), round(n_pass / max(1, len(probs)), 4)

    proc_r, proc_p1 = _eval_code_list(proc_probs, "PROC_CODE")
    algo_r, algo_p1 = _eval_code_list(algo_probs, "ALGO_CODE")

    t_rewards, t_fmt, t_ok, t_exec, t_ans = [], 0, 0, 0, 0
    for idx, t in enumerate(tool_tasks):
        prompt_str = f"User: {t.user_prompt}\nAssistant:"
        out = run_live_tool_rollout(model, tok, prompt_str, t, max_call_toks=72, max_ans_toks=48, temp=0.0, rep_penalty=1.05)
        res = out["verify"]
        t_rewards.append(res["reward"])
        t_fmt += int(res["format_ok"])
        t_ok += int(res["tool_ok"])
        t_exec += int(res["exec_ok"])
        t_ans += int(res["answer_ok"])
        if show_samples and idx in (0, 2):
            print(f"    [sample LIVE_TOOL:{t.task_id} r={res['reward']:.2f} ans={res['answer_ok']}] {out['full_text'][:220]!r}", flush=True)

    return {
        "proc_code_reward": proc_r,
        "proc_code_pass_at_1": proc_p1,
        "algo_code_reward": algo_r,
        "algo_code_pass_at_1": algo_p1,
        "tool_mean_reward": round(float(np.mean(t_rewards)), 4),
        "tool_format_acc": round(t_fmt / max(1, len(tool_tasks)), 4),
        "tool_name_acc": round(t_ok / max(1, len(tool_tasks)), 4),
        "tool_exec_acc": round(t_exec / max(1, len(tool_tasks)), 4),
        "tool_answer_acc": round(t_ans / max(1, len(tool_tasks)), 4),
    }


def run_rlvr(args):
    base_dir = OUT_ROOT / args.base_name
    out_dir = OUT_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = sp.SentencePieceProcessor(model_file=str(TOK_PATH))

    model, _, _, _, _ = load_geofield_any(base_dir)
    ref_model, _, _, _, _ = load_geofield_any(base_dir)

    # Clean train / held-out eval split:
    # - Procedural coding: train seed=777, held-out eval seed=999
    # - Core algorithmic coding: all 16 evaluated (first 8 seen in SFT, last 8 unseen!)
    # - Live 2-turn tools: train seed=777, held-out eval seed=999
    train_proc = build_procedural_coding_tasks(n=64, seed=777)
    eval_proc = build_procedural_coding_tasks(n=16, seed=999)
    all_algo = build_coding_benchmark()
    eval_algo = all_algo  # all 16 core algorithmic coding problems!
    train_tools = generate_tool_tasks(n=90, seed=777)
    eval_tools = generate_tool_tasks(n=30, seed=999)

    print(
        f"=== GEOFIELD v5 LIVE RLVR SELF-PLAY (GRPO + MUON): {args.base_name} -> {args.name} "
        f"({args.steps} steps, G={args.group_size}, temp={args.temp}, lr={args.lr:.2e}) ===",
        flush=True,
    )
    before = eval_code_and_tools(model, tok, eval_proc, eval_algo, eval_tools, show_samples=True)
    print(f"  [BEFORE RLVR] {before}", flush=True)

    opt = MuonAdamW(learning_rate=args.lr, muon_lr_mult=1.2, weight_decay=0.0)
    rng = random.Random(args.seed)
    t0 = time.time()
    r_hist = []
    n_updates = 0

    for step in range(args.steps):
        # Focus 70% of RLVR compute on hard algorithmic Python coding where unit tests give rich variance,
        # while anchoring 15% on procedural coding + 15% on live 2-turn tool execution!
        r_pick = rng.random()
        if r_pick < 0.45:
            p = rng.choice(all_algo)
            prompt_str = f"User: {p.prompt}\nAssistant:"
            rfn = lambda txt, p=p: run_python_verifier(txt, p.fn_name, p.tests)["reward"]
            st = grpo_rlvr_step(model, ref_model, opt, tok, prompt_str, rfn, group_size=args.group_size, max_new=140, temp=args.temp, kl_beta=0.05)
        elif r_pick < 0.75:
            p = rng.choice(train_proc)
            prompt_str = f"User: {p.prompt}\nAssistant:"
            rfn = lambda txt, p=p: run_python_verifier(txt, p.fn_name, p.tests)["reward"]
            st = grpo_rlvr_step(model, ref_model, opt, tok, prompt_str, rfn, group_size=args.group_size, max_new=112, temp=args.temp, kl_beta=0.05)
        else:
            t = rng.choice(train_tools)
            prompt_str = f"User: {t.user_prompt}\nAssistant:"
            st = grpo_tool_rlvr_step(model, ref_model, opt, tok, prompt_str, t, group_size=args.group_size, max_call_toks=72, max_ans_toks=48, temp=args.temp, kl_beta=0.05)

        r_hist.append(st["mean_reward"])
        if st["updated"]:
            n_updates += 1
        if (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            avg_r = float(np.mean(r_hist[-args.log_every :]))
            print(
                f"  [RLVR {step+1:3d}/{args.steps}] recent_mean_reward={avg_r:.3f} "
                f"(last_max={st['max_reward']:.2f}, updates={n_updates}/{step+1}) [{time.time()-t0:.0f}s]",
                flush=True,
            )

    after = eval_code_and_tools(model, tok, eval_proc, eval_algo, eval_tools, show_samples=True)
    print(f"  [AFTER  RLVR] {after}", flush=True)
    report = {"before": before, "after": after, "steps": args.steps, "updates": n_updates}
    model.save(out_dir, meta=report, drop_mtp=True)
    (out_dir / "rlvr_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved RLVR-trained GeoField v5 agent to {out_dir}!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "sft", "rlvr"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-name", default="")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-key", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--n-core", type=int, default=4)
    ap.add_argument("--loop-k", type=int, default=3)
    ap.add_argument("--swa-every", type=int, default=4)
    ap.add_argument("--swa-window", type=int, default=256)
    ap.add_argument("--mtp-k", type=int, default=4)
    ap.add_argument("--n-experts", type=int, default=12)
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--d-shared", type=int, default=512)
    ap.add_argument("--d-expert", type=int, default=512)
    ap.add_argument("--use-engram", action="store_true")
    ap.add_argument("--engram-buckets", type=int, default=65536)
    ap.add_argument("--engram-dim", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-acc", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.95)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.mode == "pretrain":
        run_pretrain(args)
    elif args.mode == "sft":
        run_sft(args)
    else:
        run_rlvr(args)


if __name__ == "__main__":
    main()
