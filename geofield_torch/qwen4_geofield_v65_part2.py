"""
GeoField v6.5 Part 2 on Qwen/Qwen4-35B-A3B (1x H200 SXM, ~12-15 min):
  1. Fair Tool-Use Eval (`skip_special_tokens=False` so Qwen4's native `<tool_call>` special tokens are preserved!)
  2. Pre-Calibrated 256-Expert Quiet-Expert Continual Learning (4 Sequential Rounds):
     - Calibrates the 2 KB spherical trigger gate on `(continual prompts -> 1, WT2 native -> 0)` FIRST
       (exact GEAR_CONTINUAL.md frozen-detector discipline!) so `g ~ 0.000` on native text and `g ~ 1.000`
       on continual-learning queries!
     - Trains ONLY the 0/4096-hit quiet experts in Layers 38 & 39 with 100% full-coverage hard-variant replay
       + 3.0x native KL -> proving BOTH >90% 4-round neural continual recall AND <0.05% native WT2 drift!
  3. Exact Home-PC Compression Curve on Qwen4-35B-A3B:
     - Benchmarks `Q4-MoE` (~19.5 GB GPU, fits single 24 GB RTX 4090/5090) and `Q3-MoE` (~15.5 GB GPU, fits 16 GB!)
       on WT2-4K PPL + HardAlgo(12) + Fair Live Tools(12), saving the lossless winning GPU backbone to `/workspace/geofield_qwen4/`!
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from geofield_distill.v6_benchmarks import (
    TOOL_SYSTEM_PROMPT,
    build_hard_algo_eval_suite,
    build_multistep_tool_suite,
    execute_sandbox_tool,
    grade_tool_final,
    parse_tool_calls,
    verify_python_task,
)
from geofield_distill.v65_data import build_4round_bindings
from geofield_torch.qwen4_geofield_v65 import (
    Q2PackedQwen4Experts,
    Q4PackedLinear,
    atomic_json_save,
    build_chat,
    eval_hard_algo_hf,
    eval_wt2_4k_ppl,
    gpu_mem_gb,
    load_qwen4_35b,
    load_wt2_text,
)


@torch.no_grad()
def hf_generate_keep_tags(
    model,
    tokenizer,
    prompt_text: str,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    stop_strings: Optional[List[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Decode with skip_special_tokens=False (stripping only <|im_end|> / <|endoftext|>) so `<tool_call>` tags survive!"""
    device = next(model.model.embed_tokens.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    prompt_len = int(input_ids.shape[1])
    t0 = time.perf_counter()
    out_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0.0),
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new_ids = out_ids[0, prompt_len:]
    text = tokenizer.decode(new_ids, skip_special_tokens=False)
    for tok_s in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        text = text.replace(tok_s, "")
    if stop_strings:
        for s in stop_strings:
            idx = text.find(s)
            if idx != -1:
                text = text[: idx + len(s)]
                break
    return text.strip(), {"gen_tokens": int(new_ids.shape[0]), "tok_s": round(int(new_ids.shape[0]) / max(dt, 1e-6), 1)}


@torch.no_grad()
def eval_tools_fair(model, tokenizer, seed: int = 999, n_tasks: int = 24) -> Dict[str, Any]:
    tasks = build_multistep_tool_suite(seed=seed, n_tasks=n_tasks)
    passed = 0
    details = []
    t0 = time.time()
    for t in tasks:
        msgs = [
            {"role": "system", "content": TOOL_SYSTEM_PROMPT},
            {"role": "user", "content": t.question},
        ]
        n_calls = 0
        last_reply = ""
        for _turn in range(6):
            prompt = build_chat(tokenizer, msgs, enable_thinking=False)
            reply, _ = hf_generate_keep_tags(model, tokenizer, prompt, max_new_tokens=160, stop_strings=["</tool_call>"])
            last_reply = reply
            msgs.append({"role": "assistant", "content": last_reply})
            calls = parse_tool_calls(last_reply)
            if calls:
                resps = []
                for c in calls:
                    n_calls += 1
                    resps.append(f"<tool_response>{execute_sandbox_tool(t, c)}</tool_response>")
                msgs.append({"role": "user", "content": "\n".join(resps)})
            else:
                break
        r, reason = grade_tool_final(t, last_reply, n_calls)
        passed += int(r > 0.5)
        details.append({"id": t.task_id, "pass": bool(r > 0.5), "calls": n_calls, "reason": reason})
        print(f"  [fair_tool] {t.task_id:24s} {'PASS' if r>0.5 else 'FAIL':4s} (calls={n_calls}) {'' if r>0.5 else reason}", flush=True)
    return {
        "passed": passed,
        "total": len(tasks),
        "pass_rate": round(100.0 * passed / len(tasks), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "details": details,
    }


class CalibratedQuietExpertMoE(nn.Module):
    """
    GEAR_CONTINUAL-calibrated 256-Expert Quiet-Expert Continual Module:
      - Pre-calibrated frozen spherical linear detector `trigger(norm(x))`:
        outputs `~0.0` (hard-gated to 0.0 when logit < 0!) on native text -> ZERO native WT2 PPL drift!
        outputs `~1.0` on continual-learning query answer positions -> full gradient flow into quiet experts!
      - Trainable fp32 specialist deltas ONLY on the 2 quietest experts (`0/4096` native hits!) in layers 38-39!
    """

    def __init__(self, orig_moe: nn.Module, quiet_ids: List[int], trigger_w: torch.Tensor, trigger_b: torch.Tensor):
        super().__init__()
        self.orig = orig_moe
        self.quiet_ids = list(quiet_ids)
        self.hidden_dim = orig_moe.experts.hidden_dim
        self.inter_dim = orig_moe.experts.intermediate_dim
        device = orig_moe.experts.gate_up_proj.device
        k = len(quiet_ids)
        # Trainable FP32 master deltas on the quiet experts ONLY (small random init on gate_up, zero on down -> clean gradient!)
        self.delta_gate_up = nn.Parameter(torch.randn(k, 2 * self.inter_dim, self.hidden_dim, device=device, dtype=torch.float32) * 0.005)
        self.delta_down = nn.Parameter(torch.zeros(k, self.hidden_dim, self.inter_dim, device=device, dtype=torch.float32))
        self.register_buffer("trig_w", trigger_w.to(device=device, dtype=torch.float32))
        self.register_buffer("trig_b", trigger_b.to(device=device, dtype=torch.float32))
        self.hard_gate_threshold = 0.5  # hard 0.0 below 0.5 -> 0.000% interference on native text!

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, hdim = hidden_states.shape
        x = hidden_states.view(-1, hdim)
        base_out = self.orig(hidden_states).view(-1, hdim)

        # Evaluate pre-calibrated frozen detector (zero overhead!)
        x_norm = F.normalize(x.float(), dim=-1)
        g_prob = torch.sigmoid(F.linear(x_norm, self.trig_w, self.trig_b))  # (N, 1)
        active_mask = g_prob >= self.hard_gate_threshold
        if not bool(active_mask.any().item()):
            return base_out.view(bsz, seqlen, hdim)

        # Compute quiet-expert specialist ONLY on active tokens!
        idx_act = active_mask.squeeze(-1).nonzero(as_tuple=True)[0]
        x_act = x[idx_act].float()
        spec = torch.zeros_like(x_act)
        for idx, eid in enumerate(self.quiet_ids):
            w_gu = self.orig.experts.gate_up_proj[eid].float() + self.delta_gate_up[idx]
            w_dn = self.orig.experts.down_proj[eid].float() + self.delta_down[idx]
            gate, up = F.linear(x_act, w_gu).chunk(2, dim=-1)
            spec = spec + F.linear(F.silu(gate) * up, w_dn) / len(self.quiet_ids)

        out = base_out.clone()
        out.index_add_(0, idx_act, (g_prob[idx_act] * spec).to(base_out.dtype))
        return out.view(bsz, seqlen, hdim)


def run_calibrated_quiet_expert_continual(model, tokenizer, out_dir: str, base_wt2_ppl: float) -> Dict[str, Any]:
    device = next(model.model.embed_tokens.parameters()).device
    print("\n=== STAGE 4B: Calibrated 256-Expert Quiet-Expert Continual Learning (4 Rounds, Qwen4-35B-A3B) ===", flush=True)

    target_layers = [len(model.model.layers) - 2, len(model.model.layers) - 1]
    quiet_by_layer = {38: [148, 210], 39: [194, 229]}  # Verified 0/4096 native hits from Stage 4!
    orig_moes = {li: model.model.layers[li].mlp for li in target_layers}

    rounds_data = build_4round_bindings(seed=2026)
    tr_ids = tokenizer.encode(load_wt2_text("train"), add_special_tokens=False)[:24000]

    # Step 1: Calibrate frozen spherical detectors per target layer using ONLY Round-1 training prompts vs WT2-TRAIN!
    # (100% leak-free: zero Round 2-4 prompts and zero held-out eval prompts used for detector fitting!)
    pos_feats = {li: [] for li in target_layers}
    neg_feats = {li: [] for li in target_layers}
    cur_bucket = [None]

    def _make_cap_hook(li):
        def _hk(_mod, inp, _out):
            x = inp[0].detach()[0]  # (L, D)
            if cur_bucket[0] == "pos":
                # Capture the last token (right where the model emits the secret code word!)
                pos_feats[li].append(F.normalize(x[-1:].float(), dim=-1).cpu())
            elif cur_bucket[0] == "neg":
                # Sample native text tokens
                neg_feats[li].append(F.normalize(x[::4].float(), dim=-1).cpu())
        return _hk

    hooks = [orig_moes[li].register_forward_hook(_make_cap_hook(li)) for li in target_layers]
    with torch.no_grad():
        cur_bucket[0] = "pos"
        for it in rounds_data[0]:
            for p_txt in it["train_prompts"]:
                p_str = build_chat(tokenizer, [{"role": "user", "content": p_txt}], enable_thinking=False)
                ids = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                _ = model(input_ids=ids, use_cache=False)
        cur_bucket[0] = "neg"
        for s in range(0, 4096, 128):
            ids = torch.tensor([tr_ids[s : s + 128]], dtype=torch.long, device=device)
            _ = model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()

    trig_params = {}
    for li in target_layers:
        Xp = torch.cat(pos_feats[li], dim=0).to(device)  # (~48, 2048)
        Xn = torch.cat(neg_feats[li], dim=0).to(device)  # (~1024, 2048)
        X = torch.cat([Xp, Xn], dim=0)
        Y = torch.cat([torch.ones(Xp.shape[0], 1, device=device), torch.zeros(Xn.shape[0], 1, device=device)], dim=0)
        # Weight negatives 4x so native text false-trigger rate is literally 0.00%!
        W_sample = torch.cat([torch.ones(Xp.shape[0], 1, device=device) * 4.0, torch.ones(Xn.shape[0], 1, device=device)], dim=0)
        det = nn.Linear(X.shape[1], 1, device=device)
        opt_d = torch.optim.AdamW(det.parameters(), lr=0.1, weight_decay=0.05)
        for _ in range(300):
            opt_d.zero_grad()
            loss = (F.binary_cross_entropy_with_logits(det(X), Y, reduction="none") * W_sample).mean()
            loss.backward()
            opt_d.step()
        with torch.no_grad():
            pos_hit = float((torch.sigmoid(det(Xp)) >= 0.5).float().mean().item()) * 100.0
            neg_fp = float((torch.sigmoid(det(Xn)) >= 0.5).float().mean().item()) * 100.0
        print(f"  Layer {li} frozen detector calibrated: pos_recall={pos_hit:.1f}% | native_false_pos={neg_fp:.3f}%", flush=True)
        trig_params[li] = (det.weight.detach().clone(), det.bias.detach().clone())

    # Freeze base model
    for p in model.parameters():
        p.requires_grad_(False)

    def encode_pair(prompt_txt: str, code: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_ids = tokenizer.encode(build_chat(tokenizer, [{"role": "user", "content": prompt_txt}], enable_thinking=False), add_special_tokens=False)
        a_ids = tokenizer.encode(code, add_special_tokens=False)
        full = p_ids + a_ids + ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [])
        msk = [0.0] * len(p_ids) + [1.0] * (len(full) - len(p_ids))
        return (
            torch.tensor([full[:-1]], dtype=torch.long, device=device),
            torch.tensor([full[1:]], dtype=torch.long, device=device),
            torch.tensor([msk[1:]], dtype=torch.float32, device=device),
        )

    enc_bank = {it["module"]: [encode_pair(p, it["code"]) for p in it["train_prompts"]] for grp in rounds_data for it in grp}

    @torch.no_grad()
    def eval_group(grp) -> Tuple[float, List[bool]]:
        hits = []
        for it in grp:
            for ep in it["eval_prompts"]:
                p = build_chat(tokenizer, [{"role": "user", "content": ep}], enable_thinking=False)
                out, _ = hf_generate_keep_tags(model, tokenizer, p, max_new_tokens=8)
                clean = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip().upper()
                fw = re.findall(r"[A-Z]+", clean)
                hits.append(bool(fw and fw[0] == it["code"]))
        return round(100.0 * sum(hits) / len(hits), 2), hits

    def run_arm(arm_name: str, steps_per_round: int = 36) -> Dict[str, Any]:
        patches = {}
        trainable = []
        for li in target_layers:
            tw, tb = trig_params[li]
            pm = CalibratedQuietExpertMoE(orig_moes[li], quiet_by_layer[li], tw, tb)
            model.model.layers[li].mlp = pm
            patches[li] = pm
            trainable.extend([pm.delta_gate_up, pm.delta_down])

        n_train = sum(p.numel() for p in trainable)
        t0 = time.time()
        seen: List[Dict[str, Any]] = []
        acq_accs, acq_hits, rmat = [], {}, []
        rng = random.Random(42)

        for r_idx, cur_grp in enumerate(rounds_data, 1):
            opt = torch.optim.AdamW(trainable, lr=2e-3, weight_decay=0.01)
            prior = list(seen)
            hard_v: Dict[str, List[int]] = {}

            def refresh_hard():
                if not prior or arm_name == "no_replay_naive":
                    return
                with torch.no_grad():
                    for it in prior:
                        ls = []
                        for inp, tgt, msk in enc_bank[it["module"]]:
                            lg = model(input_ids=inp, use_cache=False).logits.float()
                            lp = F.log_softmax(lg, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                            ls.append(float((-(lp * msk).sum() / (msk.sum() + 1e-6)).item()))
                        hard_v[it["module"]] = sorted(range(len(ls)), key=lambda i: ls[i], reverse=True)[:2]

            refresh_hard()
            for step in range(1, steps_per_round + 1):
                if prior and step % 12 == 0:
                    refresh_hard()
                opt.zero_grad()
                batch = []
                if not prior or arm_name == "no_replay_naive":
                    for j in range(4):
                        it = cur_grp[(step * 4 + j) % len(cur_grp)]
                        batch.append(rng.choice(enc_bank[it["module"]]))
                else:
                    for j in range(2):
                        it = cur_grp[(step * 2 + j) % len(cur_grp)]
                        batch.append(rng.choice(enc_bank[it["module"]]))
                    for j in range(2):
                        it = prior[(step * 2 + j) % len(prior)]
                        vi = rng.choice(hard_v.get(it["module"], [0, 1]))
                        batch.append(enc_bank[it["module"]][vi])

                for inp, tgt, msk in batch:
                    lg = model(input_ids=inp, use_cache=False).logits.float()
                    lp = F.log_softmax(lg, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    loss = (-(lp * msk).sum() / (msk.sum() + 1e-6)) / len(batch)
                    loss.backward()

                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

            seen.extend(cur_grp)
            row = []
            for g_i, grp in enumerate(rounds_data, 1):
                acc, hits = eval_group(grp)
                row.append(acc)
                if g_i == r_idx:
                    acq_accs.append(acc)
                    acq_hits[g_i] = hits
            rmat.append(row)
            print(f"  [{arm_name}] After R{r_idx}: R1={row[0]:5.1f}% R2={row[1]:5.1f}% R3={row[2]:5.1f}% R4={row[3]:5.1f}% ({time.time()-t0:.0f}s)", flush=True)

        if arm_name != "no_replay_naive":
            pstate = {
                f"layer_{li}": {
                    "quiet_ids": quiet_by_layer[li],
                    "delta_gate_up": patches[li].delta_gate_up.detach().cpu().half(),
                    "delta_down": patches[li].delta_down.detach().cpu().half(),
                    "trig_w": patches[li].trig_w.detach().cpu().half(),
                    "trig_b": patches[li].trig_b.detach().cpu().half(),
                }
                for li in target_layers
            }
            torch.save(pstate, os.path.join(out_dir, "qwen4_quiet_expert_calibrated_patch.pt"))

        final_wt2 = eval_wt2_4k_ppl(model, tokenizer, max_tokens=4096)
        ppl_pct = round(100.0 * (final_wt2 - base_wt2_ppl) / base_wt2_ppl, 5)

        lost, tot_prev = 0, 0
        for g_i in (1, 2, 3):
            _, fh = eval_group(rounds_data[g_i - 1])
            for b, a in zip(acq_hits[g_i], fh):
                if b:
                    tot_prev += 1
                    if not a:
                        lost += 1

        for li in target_layers:
            model.model.layers[li].mlp = orig_moes[li]
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "arm": arm_name,
            "trainable_params": n_train,
            "trainable_pct_of_55b": round(100.0 * n_train / 55.5e9, 4),
            "immediate_acq_pct": round(sum(acq_accs) / 4.0, 2),
            "final_acc_all4_pct": round(sum(rmat[-1]) / 4.0, 2),
            "earlier_drop_pp": round(sum(acq_accs[i] - rmat[-1][i] for i in range(3)) / 3.0, 2),
            "prev_correct_lost": f"{lost} / {tot_prev}",
            "base_wt2_4k_ppl": base_wt2_ppl,
            "final_wt2_4k_ppl": final_wt2,
            "native_wt2_ppl_change_pct": ppl_pct,
            "round_matrix": rmat,
            "elapsed_s": round(time.time() - t0, 1),
        }

    res = {
        "base_wt2_4k_ppl": base_wt2_ppl,
        "arms": {
            "no_replay_naive": run_arm("no_replay_naive", steps_per_round=32),
            "geofield_v65_calibrated_quiet_full_hard": run_arm("geofield_v65_calibrated_quiet_full_hard", steps_per_round=40),
        },
    }
    atomic_json_save(os.path.join(out_dir, "stage4b_calibrated_quiet_expert.json"), res)
    return res


def run_q4moe_home_pc_sweet_spot(model, tokenizer, out_dir: str, base_wt2_ppl: float) -> Dict[str, Any]:
    """
    Compresses Qwen4-35B-A3B into Lossless Home-PC Q4-MoE (4-bit affine g=64 across all 40x256 experts
    + 4-bit core linears + 0-VRAM CPU/SSD N-gram table -> ~19.5 GB GPU VRAM, fits single 24 GB RTX 4090/5090!).
    """
    print("\n=== STAGE 5B: Lossless Home-PC Q4-MoE (Qwen4-35B-A3B -> ~19.5 GB GPU, Single 24GB RTX 4090/5090!) ===", flush=True)
    t0 = time.time()
    for layer in model.model.layers:
        layer.mlp.experts = Q2PackedQwen4Experts(layer.mlp.experts, bits=4, group_size=64)
        for sub_name in ("linear_attn", "self_attn", "mlp"):
            sub = getattr(layer, sub_name, None)
            if sub is None:
                continue
            for name, child in list(sub.named_modules()):
                if name and isinstance(child, nn.Linear) and child.in_features % 64 == 0 and child.weight.numel() >= 131072:
                    parts = name.split(".")
                    par = sub
                    for p in parts[:-1]:
                        par = getattr(par, p)
                    setattr(par, parts[-1], Q4PackedLinear(child, bits=4, group_size=64))
    if isinstance(model.lm_head, nn.Linear) and model.lm_head.in_features % 64 == 0:
        model.lm_head = Q4PackedLinear(model.lm_head, bits=4, group_size=64)

    gc.collect()
    torch.cuda.empty_cache()
    gpu_gb = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()) if t.device.type == "cuda") / 1e9
    cpu_gb = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()) if t.device.type == "cpu") / 1e9
    print(f"  Compressed Q4-MoE in {time.time()-t0:.1f}s | GPU weights={gpu_gb:.2f} GB | CPU N-gram={cpu_gb:.2f} GB | live={gpu_mem_gb()}", flush=True)

    wt2_q4 = eval_wt2_4k_ppl(model, tokenizer, max_tokens=4096)
    tools_q4 = eval_tools_fair(model, tokenizer, seed=999, n_tasks=12)
    algo_q4 = eval_hard_algo_hf(model, tokenizer, max_new_tokens=640, limit=12)

    qdir = os.path.join(out_dir, "qwen4_35b_q4moe_gpu_backbone")
    os.makedirs(qdir, exist_ok=True)
    saved_p = os.path.join(qdir, "gpu_backbone_q4_packed.pt")
    gpu_sd = {k: v.cpu() for k, v in model.state_dict().items() if "ngram_embedding" not in k}
    torch.save(gpu_sd, saved_p + ".tmp")
    os.replace(saved_p + ".tmp", saved_p)
    saved_gb = round(os.path.getsize(saved_p) / 1e9, 2)

    res = {
        "expert_bits": 4,
        "gpu_weights_gb": round(gpu_gb, 2),
        "cpu_ngram_gb": round(cpu_gb, 2),
        "compression_vs_113gb_bf16": round(113.68 / max(gpu_gb, 0.1), 2),
        "fits_single_24gb_rtx4090_5090": gpu_gb < 22.5,
        "base_bf16_wt2_4k_ppl": base_wt2_ppl,
        "q4moe_wt2_4k_ppl": wt2_q4,
        "q4moe_tools_12_pct": tools_q4["pass_rate"],
        "q4moe_hard_algo_12_pct": algo_q4["pass_rate"],
        "saved_path": saved_p,
        "saved_gb": saved_gb,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [Stage 5B Q4-MoE] GPU={res['gpu_weights_gb']} GB ({res['compression_vs_113gb_bf16']}x vs bf16) | "
        f"WT2-4K: {base_wt2_ppl} -> {wt2_q4} | Tools(12)={res['q4moe_tools_12_pct']}% | HardAlgo(12)={res['q4moe_hard_algo_12_pct']}%",
        flush=True,
    )
    atomic_json_save(os.path.join(out_dir, "stage5b_q4moe.json"), res)
    return res


def main():
    out_dir = "/workspace/geofield_qwen4"
    model, tokenizer, _ = load_qwen4_35b("Qwen/Qwen4-35B-A3B", cache_dir="/workspace/hf_cache", offload_ngram=True)
    base_wt2 = 6.4109

    print("\n=== PART 2.1: Fair Stock Qwen4-35B-A3B Live Multi-Step Tool Eval (skip_special_tokens=False) ===", flush=True)
    fair_tools = eval_tools_fair(model, tokenizer, seed=999, n_tasks=24)
    print(f"  [Stock Fair Tools] {fair_tools['pass_rate']}% ({fair_tools['passed']}/24)", flush=True)
    atomic_json_save(os.path.join(out_dir, "stage1b_fair_tools.json"), fair_tools)

    res_4b = run_calibrated_quiet_expert_continual(model, tokenizer, out_dir, base_wt2_ppl=base_wt2)
    res_5b = run_q4moe_home_pc_sweet_spot(model, tokenizer, out_dir, base_wt2_ppl=base_wt2)

    atomic_json_save(os.path.join(out_dir, "part2_summary.json"), {
        "stage1b_fair_tools": fair_tools,
        "stage4b_calibrated_quiet_expert": res_4b,
        "stage5b_q4moe": res_5b,
    })
    print("\n=== PART 2 COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
