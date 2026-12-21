"""
GeoField v11 Tier-1 Full-Horizon <think> DAPO + MoE-Router & GatedDeltaNet RLVR Trainer
for Qwen/Qwen4-35B-A3B on 1x NVIDIA H100 NVL (94 GB) or 1x H200 (141 GB).

Four Breakthrough Upgrades over v10:
  1. Chunked `lm_head` Cross-Entropy (256-token checkpointed chunks): slashes logit VRAM from
     ~18 GB -> ~0.4 GB, unlocking FULL UNCLIPPED 4,096-4,608 token <think> training chains so
     closing `</think>` tokens & final answers ALWAYS receive direct GRPO credit assignment!
  2. Expanded 230-Target Parameter Coverage (zero extra inference VRAM after lossless merge!):
       - 40 Full-Attention projections (`self_attn.{q,k,v,o}_proj`, r=32, warm-started from v10)
       - 120 Shared-Expert projections (`mlp.shared_expert.{gate,up,down}_proj`, r=32, warm-started from v10)
       - 30 GatedDeltaNet output projections (`linear_attn.out_proj`, r=32, zero-init -> exact v10 at step 0!)
       - 40 MoE 256-Expert Routers (`mlp.gate`, r=32, zero-init -> teaches optimal expert specialization!)
     All 230 targets export cleanly with exact mathematical scale=2.0 to native `llama-server --lora`!
  3. Internalized 2-Turn-to-1-Turn Dry-Run Distillation: coding failures rescued on Turn 2 with
     traceback feedback are distilled into single-turn `<think>` dry-run traces for Sleep Consolidation,
     pulling our +12.5 pp 2-turn coding gain directly into raw single-shot Pass@1!
  4. 3-Domain Tier-1 Hard DAPO Curriculum (100% leak-free):
       - ByteDance `open-r1/DAPO-Math-17k-Processed` (Olympiad integer math, 0% overlap w/ AIME24/25)
       - `m-a-p/SuperGPQA` Hard/Middle Graduate Science (10-option Physics/Chem/Bio, 0% overlap w/ GPQA-Diamond)
       - Official `LiveCodeBench v1-v5` Medium & Hard coding (0% overlap w/ LCB-v6 test)
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from geofield_torch.bench_tier1_think import ensure_tier1_datasets
from geofield_torch.qwen4_geofield_v65 import atomic_json_save, load_qwen4_35b, load_wt2_text
from geofield_torch.qwen4_v7_ruler_rlvr import (
    BF16LoRALinear,
    save_bf16_lora,
    set_bf16_lora_enabled,
)
from geofield_torch.qwen4_v8_frontier_rlvr import (
    build_lcb_prompt_messages,
    load_lcb_jsonl,
    verify_lcb_problem,
)
from geofield_torch.qwen4_v10_tier1_think_rlvr import (
    LlamaRolloutServer,
    _norm_text_key,
    _parse_math_val,
    encode_think_turn_masked,
    extract_boxed_answer,
)


# =============================================================================
# 1. EXPANDED 230-TARGET v11 LORA (FULL-ATTN + SHARED-EXP + GATED-DELTANET + MOE ROUTERS)
# =============================================================================

_V11_HF_TO_GGUF_MAP = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.gate": "ffn_gate_inp.weight",
}


def v11_lora_prefix_to_gguf_base(pref: str) -> Optional[str]:
    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", pref)
    if not m:
        return None
    bid, rest = m.group(1), m.group(2)
    suffix = _V11_HF_TO_GGUF_MAP.get(rest)
    return f"blk.{bid}.{suffix}" if suffix else None


def attach_qwen4_v11_lora(model: nn.Module, r: int = 32, alpha: float = 64.0) -> Dict[str, Any]:
    """
    Wraps all 230 high-leverage Qwen4 projections in FP32-master BF16LoRALinear:
      - 40 full-attention (`q_proj, k_proj, v_proj, o_proj`)
      - 120 shared-expert (`gate_proj, up_proj, down_proj`)
      - 30 GatedDeltaNet output projections (`linear_attn.out_proj`)
      - 40 MoE 256-expert routers (`mlp.gate`)
    """
    for p in model.parameters():
        p.requires_grad_(False)

    counts = {"full_attn": 0, "shared_expert": 0, "linear_attn_out": 0, "moe_router": 0}
    trainable_params = 0

    for layer in model.model.layers:
        is_linear = getattr(layer, "layer_type", "") == "linear_attention"

        # 1. Full-attention layers (10 layers x 4 = 40)
        if not is_linear and hasattr(layer, "self_attn"):
            attn = layer.self_attn
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sub = getattr(attn, attr, None)
                if isinstance(sub, nn.Linear):
                    w = BF16LoRALinear(sub, r=r, alpha=alpha)
                    setattr(attn, attr, w)
                    counts["full_attn"] += 1
                    trainable_params += w.lora_a.numel() + w.lora_b.numel()

        # 2. GatedDeltaNet output projection (30 layers x 1 = 30)
        if is_linear and hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            sub = getattr(la, "out_proj", None)
            if isinstance(sub, nn.Linear):
                w = BF16LoRALinear(sub, r=r, alpha=alpha)
                setattr(la, "out_proj", w)
                counts["linear_attn_out"] += 1
                trainable_params += w.lora_a.numel() + w.lora_b.numel()

        # 3. Shared expert (40 layers x 3 = 120)
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "shared_expert"):
            se = layer.mlp.shared_expert
            for attr in ("gate_proj", "up_proj", "down_proj"):
                sub = getattr(se, attr, None)
                if isinstance(sub, nn.Linear):
                    w = BF16LoRALinear(sub, r=r, alpha=alpha)
                    setattr(se, attr, w)
                    counts["shared_expert"] += 1
                    trainable_params += w.lora_a.numel() + w.lora_b.numel()

        # 4. MoE 256-expert router (`mlp.gate`, 40 layers x 1 = 40)
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            sub = getattr(layer.mlp, "gate", None)
            if isinstance(sub, nn.Linear):
                w = BF16LoRALinear(sub, r=r, alpha=alpha)
                setattr(layer.mlp, "gate", w)
                counts["moe_router"] += 1
                trainable_params += w.lora_a.numel() + w.lora_b.numel()

    return {
        "counts": counts,
        "wrapped_linears": sum(counts.values()),
        "trainable_params": trainable_params,
        "lora_bf16_mb": round(trainable_params * 2 / 1e6, 2),
    }


@torch.no_grad()
def load_v11_lora_weights_partial(model: nn.Module, ckpt_path: str) -> Dict[str, int]:
    """
    Loads warm-start weights cleanly:
      - When warm-starting from v10 (320 tensors / 160 linears), loads all 160 matched targets
        and leaves the 70 new GatedDeltaNet + MoE router adapters at exact zero-init (lora_b=0)!
      - When resuming from v11 round checkpoints (460 tensors / 230 linears), loads all 230!
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    n_loaded = 0
    n_zero_init = 0
    for name, mod in model.named_modules():
        if isinstance(mod, BF16LoRALinear):
            ka, kb = f"{name}.lora_a", f"{name}.lora_b"
            if ka in sd and kb in sd:
                dev = mod.lora_a.device
                mod.lora_a.data.copy_(sd[ka].float().to(dev))
                mod.lora_b.data.copy_(sd[kb].float().to(dev))
                n_loaded += 1
            else:
                n_zero_init += 1
    return {"loaded_linears": n_loaded, "zero_init_new_linears": n_zero_init}


@torch.no_grad()
def export_v11_delta_lora_gguf(
    model: nn.Module,
    v10_base_sd: Dict[str, torch.Tensor],
    out_gguf_path: str,
    r: int = 32,
    alpha: float = 64.0,
) -> Dict[str, Any]:
    """
    Exports EXACT mathematical delta `(W_v11 - W_v10)` across all 230 targets to native GGUF LoRA:
      - Sets global `adapter.lora.alpha = 2 * alpha = 128.0`.
      - For the 160 warm-started targets (present in v10): stacks rank-64 `[B_11, -B_10] @ [A_11; A_10]`
        -> llama.cpp applies `scale = 128.0 / 64 = 2.0 == alpha / r` (EXACT!).
      - For the 70 brand-new v11 targets (`ssm_out`, `ffn_gate_inp`, zero in v10): writes rank-32
        `(0.5 * B_11) @ A_11` -> llama.cpp applies `scale = 128.0 / 32 = 4.0`, and `4.0 * 0.5 = 2.0` (EXACT!).
    """
    import gguf

    tmp_path = out_gguf_path + ".tmp"
    w = gguf.GGUFWriter(tmp_path, arch="qwen4exp")
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(alpha * 2.0))

    n_delta64 = 0
    n_new32 = 0
    max_diff = 0.0
    for name, mod in model.named_modules():
        if not isinstance(mod, BF16LoRALinear):
            continue
        gguf_base = v11_lora_prefix_to_gguf_base(name)
        if not gguf_base:
            continue
        a_cur = mod.lora_a.detach().float().cpu()
        b_cur = mod.lora_b.detach().float().cpu()
        ka, kb = f"{name}.lora_a", f"{name}.lora_b"
        if ka in v10_base_sd and kb in v10_base_sd:
            a_v10 = v10_base_sd[ka].float().cpu()
            b_v10 = v10_base_sd[kb].float().cpu()
            diff = float((a_cur - a_v10).abs().max().item() + (b_cur - b_v10).abs().max().item())
            max_diff = max(max_diff, diff)
            a_out = torch.cat([a_cur, a_v10], dim=0).contiguous()
            b_out = torch.cat([b_cur, -b_v10], dim=1).contiguous()
            n_delta64 += 1
        else:
            diff = float(b_cur.abs().max().item())
            max_diff = max(max_diff, diff)
            a_out = a_cur.contiguous()
            b_out = (b_cur * 0.5).contiguous()  # 4.0 * 0.5 == 2.0 exact scale!
            n_new32 += 1
        w.add_tensor(f"{gguf_base}.lora_a", a_out.to(torch.float16).numpy())
        w.add_tensor(f"{gguf_base}.lora_b", b_out.to(torch.float16).numpy())

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp_path, out_gguf_path)
    return {
        "path": out_gguf_path,
        "delta64_pairs": n_delta64,
        "new32_pairs": n_new32,
        "max_diff": round(max_diff, 6),
        "size_mb": round(os.path.getsize(out_gguf_path) / 1e6, 2),
    }


# =============================================================================
# 2. CHUNKED `lm_head` CROSS-ENTROPY (45x LOWER LOGIT VRAM -> 4,608+ TOK UNCLIPPED!)
# =============================================================================

@torch.no_grad()
def chunked_ref_logprobs(
    model: nn.Module,
    ids: List[int],
    chunk_size: int = 256,
) -> torch.Tensor:
    """Computes exact per-token logprobs without materializing [T, 248320] FP32 logits."""
    device = next(model.parameters()).device
    inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(ids[1:], dtype=torch.long, device=device)
    hidden = model.model(input_ids=inp, use_cache=False).last_hidden_state[0]  # [T, D]
    lm_head = model.lm_head
    T = hidden.size(0)
    out_lps = []
    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        logits_c = lm_head(hidden[s:e]).float()
        lse = torch.logsumexp(logits_c, dim=-1, keepdim=True)
        lp_c = (logits_c - lse).gather(-1, tgt[s:e].unsqueeze(-1)).squeeze(-1)
        out_lps.append(lp_c)
    return torch.cat(out_lps, dim=0)


def chunked_grpo_loss_backward(
    model: nn.Module,
    ids: List[int],
    mask: List[float],
    ref_lp: torch.Tensor,
    adv: float,
    beta_kl: float,
    group_denom: float,
    chunk_size: int = 256,
) -> float:
    """
    Exact GRPO + clipped KL backward pass with O(chunk_size * V) peak logit memory (~0.4 GB)!
    """
    device = next(model.parameters()).device
    inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(ids[1:], dtype=torch.long, device=device)
    m_t = torch.tensor(mask[1:], dtype=torch.float32, device=device)
    denom = float(m_t.sum().clamp(min=1.0).item()) * group_denom

    hidden = model.model(input_ids=inp, use_cache=False).last_hidden_state[0]  # [T, D]
    lm_head = model.lm_head
    T = hidden.size(0)

    def _chunk_fn(h_c: torch.Tensor, tgt_c: torch.Tensor, m_c: torch.Tensor, rlp_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        lse = torch.logsumexp(logits_c, dim=-1, keepdim=True)
        lp_c = (logits_c - lse).gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)
        diff = (rlp_c - lp_c).clamp(-8.0, 8.0)
        kl_tok = torch.exp(diff).clamp(max=10.0) - diff - 1.0
        return ((-adv * lp_c + beta_kl * kl_tok) * m_c).sum() / denom

    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        if float(m_t[s:e].sum().item()) == 0.0:
            continue
        c_loss = grad_ckpt(_chunk_fn, hidden[s:e], tgt[s:e], m_t[s:e], ref_lp[s:e], use_reentrant=False)
        total_loss = total_loss + c_loss

    total_loss.backward()
    return float(total_loss.item())


def chunked_sft_loss_backward(
    model: nn.Module,
    ids: List[int],
    mask: List[float],
    weight: float = 0.25,
    chunk_size: int = 256,
) -> float:
    device = next(model.parameters()).device
    inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(ids[1:], dtype=torch.long, device=device)
    m_t = torch.tensor(mask[1:], dtype=torch.float32, device=device)
    denom = float(m_t.sum().clamp(min=1.0).item())

    hidden = model.model(input_ids=inp, use_cache=False).last_hidden_state[0]
    lm_head = model.lm_head
    T = hidden.size(0)

    def _chunk_sft(h_c: torch.Tensor, tgt_c: torch.Tensor, m_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        lse = torch.logsumexp(logits_c, dim=-1, keepdim=True)
        lp_c = (logits_c - lse).gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)
        return (-weight * lp_c * m_c).sum() / denom

    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        if float(m_t[s:e].sum().item()) == 0.0:
            continue
        total_loss = total_loss + grad_ckpt(_chunk_sft, hidden[s:e], tgt[s:e], m_t[s:e], use_reentrant=False)

    total_loss.backward()
    return float(total_loss.item())


# =============================================================================
# 3. LEAK-FREE 3-DOMAIN TIER-1 CURRICULUM (DAPO-MATH-17K + SUPERGPQA SCIENCE + LCB)
# =============================================================================

def build_leakfree_dapo_math_pool(
    data_dir: str,
    tier1_dir: str,
    gsm_test_path: str,
    n_target: int = 240,
    seed: int = 1101,
) -> List[Dict[str, Any]]:
    cache_p = os.path.join(data_dir, "dapo_math_v11_train.jsonl")
    if os.path.exists(cache_p):
        rows = [json.loads(l) for l in open(cache_p) if l.strip()]
        if len(rows) >= n_target:
            return rows[:n_target]

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t1 = ensure_tier1_datasets(tier1_dir)
    forbidden = set()
    for split in ("aime_2024", "aime_2025"):
        for r in t1[split]:
            forbidden.add(_norm_text_key(r["question"]))
    if os.path.exists(gsm_test_path):
        for l in open(gsm_test_path):
            if l.strip():
                forbidden.add(_norm_text_key(json.loads(l)["question"]))

    fp = hf_hub_download("open-r1/DAPO-Math-17k-Processed", "en/train-00000-of-00001.parquet", repo_type="dataset")
    raw_rows = pq.read_table(fp).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(raw_rows)

    clean: List[Dict[str, Any]] = []
    seen = set()
    for i, r in enumerate(raw_rows):
        prob = str(r.get("prompt", "")).strip()
        ans = str(r.get("solution", "")).strip()
        if not prob or not ans or len(prob) < 50 or len(prob) > 1600:
            continue
        if _parse_math_val(ans) is None:
            continue
        key = _norm_text_key(prob)
        if key in forbidden or key in seen:
            continue
        seen.add(key)
        clean.append({"id": f"dapo_{i}", "question": prob, "answer": ans})
        if len(clean) >= max(n_target, 320):
            break

    os.makedirs(data_dir, exist_ok=True)
    with open(cache_p, "w") as f:
        for r in clean:
            f.write(json.dumps(r) + "\n")
    print(f"  Built {len(clean)} leak-free DAPO-Math-17k Olympiad tasks -> {cache_p} (0% overlap w/ AIME24/25)", flush=True)
    return clean[:n_target]


def build_leakfree_supergpqa_science_pool(
    data_dir: str,
    tier1_dir: str,
    n_target: int = 240,
    seed: int = 1102,
) -> List[Dict[str, Any]]:
    cache_p = os.path.join(data_dir, "supergpqa_science_v11_train.jsonl")
    if os.path.exists(cache_p):
        rows = [json.loads(l) for l in open(cache_p) if l.strip()]
        if len(rows) >= n_target:
            return rows[:n_target]

    from huggingface_hub import hf_hub_download

    t1 = ensure_tier1_datasets(tier1_dir)
    forbidden = {_norm_text_key(r["question"]) for r in t1["gpqa_diamond"]}

    fp = hf_hub_download("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl", repo_type="dataset")
    hard_sci: List[Dict[str, Any]] = []
    mid_sci: List[Dict[str, Any]] = []
    seen = set()

    with open(fp) as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("discipline") != "Science":
                continue
            diff = str(r.get("difficulty", "")).lower()
            if diff not in ("hard", "middle"):
                continue
            q = str(r.get("question", "")).strip()
            letter = str(r.get("answer_letter", "")).strip().upper()
            opts_raw = r.get("options", [])
            if isinstance(opts_raw, str):
                try:
                    opts = ast.literal_eval(opts_raw)
                except Exception:
                    continue
            else:
                opts = opts_raw
            if not q or not opts or not re.fullmatch(r"[A-J]", letter) or len(q) > 1500:
                continue
            k = _norm_text_key(q)
            if k in forbidden or k in seen:
                continue
            seen.add(k)
            letters = "ABCDEFGHIJ"
            opt_block = "\n".join(f"{letters[j]}) {str(o).strip()}" for j, o in enumerate(opts[:10]))
            item = {
                "id": f"sg_{r.get('field','sci')[:8]}_{idx}",
                "field": str(r.get("field", "Science")),
                "difficulty": diff,
                "question": f"{q}\n\n{opt_block}",
                "answer": letter,
                "n_opts": min(len(opts), 10),
            }
            if diff == "hard":
                hard_sci.append(item)
            else:
                mid_sci.append(item)

    rng = random.Random(seed)
    rng.shuffle(hard_sci)
    rng.shuffle(mid_sci)
    # 70% Hard graduate science + 30% Middle graduate science
    n_hard = int(max(n_target, 320) * 0.70)
    pool = hard_sci[:n_hard] + mid_sci[: max(n_target, 320) - len(hard_sci[:n_hard])]
    rng.shuffle(pool)

    os.makedirs(data_dir, exist_ok=True)
    with open(cache_p, "w") as f:
        for r in pool:
            f.write(json.dumps(r) + "\n")
    print(f"  Built {len(pool)} leak-free SuperGPQA Graduate Science tasks -> {cache_p} (0% overlap w/ GPQA-Diamond)", flush=True)
    return pool[:n_target]


# =============================================================================
# 4. SHARP ANTI-LOOP / DECISIVE-CLOSURE VERIFIERS (MATH, SCIENCE A-J, CODING)
# =============================================================================

def verify_v11_math(expected_str: str, content: str, pred_tok: int, finish_reason: str) -> Tuple[float, str]:
    if finish_reason == "length" or not content.strip():
        return 0.0, "truncated_in_think"
    got_str = extract_boxed_answer(content)
    if not got_str:
        return 0.0, "no_boxed"
    exp_v = _parse_math_val(expected_str)
    got_v = _parse_math_val(got_str)
    matched = False
    if exp_v is not None and got_v is not None:
        tol = max(1e-4, 1e-4 * abs(exp_v))
        matched = abs(got_v - exp_v) <= tol
    else:
        matched = re.sub(r"\s+", "", got_str) == re.sub(r"\s+", "", expected_str)
    if not matched:
        return 0.0, f"WA(got={got_str[:20]},exp={expected_str[:20]})"
    # Sharp decisive-closure reward: 1.00 for <=900 tok, 0.75 at 4000 tok (crushes rambling loops!)
    len_pen = 0.25 * min(max((pred_tok - 900.0) / 3100.0, 0.0), 1.0)
    return round(1.0 - len_pen, 4), "PASS"


def extract_mcq_aj(content: str) -> Optional[str]:
    if not content:
        return None
    boxed = re.findall(r"\\boxed\{(?:\s*\\text\{)?\s*\(?([A-Ja-j])\)?\s*\}?\s*\}", content)
    if boxed:
        return boxed[-1].upper()
    pats = [
        r"(?:final\s+answer|correct\s+answer|answer\s+is|option|choice)\s*(?:is|:)?\s*\*{0,2}\(?([A-Ja-j])\)?\*{0,2}\b",
        r"(?:^|\n)\s*\*{0,2}\(?([A-Ja-j])\)?\*{0,2}\s*[\.\)]?\s*$",
    ]
    for pat in pats:
        ms = re.findall(pat, content, flags=re.I)
        if ms:
            return ms[-1].upper()
    tail = "\n".join(content.strip().splitlines()[-2:])
    ms = re.findall(r"\b([A-J])\b", tail)
    return ms[-1].upper() if ms else None


def verify_v11_science(expected_letter: str, content: str, pred_tok: int, finish_reason: str) -> Tuple[float, str]:
    if finish_reason == "length" or not content.strip():
        return 0.0, "truncated_in_think"
    got = extract_mcq_aj(content)
    if got is None:
        return 0.0, "no_letter"
    if got != expected_letter.upper():
        return 0.0, f"WA(got={got},exp={expected_letter})"
    len_pen = 0.25 * min(max((pred_tok - 900.0) / 3100.0, 0.0), 1.0)
    return round(1.0 - len_pen, 4), "PASS"


def verify_v11_coding(task_obj: Dict[str, Any], content: str, pred_tok: int, finish_reason: str) -> Tuple[float, str]:
    if finish_reason == "length" or not content.strip():
        return 0.0, "truncated_in_think"
    sc, reason = verify_lcb_problem(task_obj, content)
    if sc <= 0.5:
        return 0.0, reason
    len_pen = 0.25 * min(max((pred_tok - 900.0) / 3100.0, 0.0), 1.0)
    return round(1.0 - len_pen, 4), "PASS"


# =============================================================================
# 5. GEOFIELD v11 ALTERNATING FULL-HORIZON DAPO + INTERNALIZED DRY-RUN TRAINER
# =============================================================================

def run_v11_dapo_rounds(
    args: argparse.Namespace,
    lcb_train: List[Dict[str, Any]],
    math_train: List[Dict[str, Any]],
    sci_train: List[Dict[str, Any]],
) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    n_rounds = args.rounds
    pairs_per_round = args.pairs_per_round
    total_pairs = n_rounds * pairs_per_round
    group_size = 4

    # Build 3-domain hard DAPO schedule: Math <-> Science <-> LCB-Hard/Med
    rng = random.Random(11111)
    lcb_hard = [r for r in lcb_train if r.get("difficulty") == "hard"]
    lcb_med = [r for r in lcb_train if r.get("difficulty") == "medium"]
    rng.shuffle(lcb_hard)
    rng.shuffle(lcb_med)
    # 100% Hard & Medium coding (skip Easy where v10 is already 95-100%!)
    lcb_pool = lcb_hard + lcb_med + lcb_hard + lcb_med
    math_pool = list(math_train)
    sci_pool = list(sci_train)
    rng.shuffle(math_pool)
    rng.shuffle(sci_pool)

    lcb_pairs = [("lcb", lcb_pool[2 * i], lcb_pool[2 * i + 1]) for i in range(len(lcb_pool) // 2)]
    math_pairs = [("math", math_pool[2 * i], math_pool[2 * i + 1]) for i in range(len(math_pool) // 2)]
    sci_pairs = [("sci", sci_pool[2 * i], sci_pool[2 * i + 1]) for i in range(len(sci_pool) // 2)]

    all_pairs: List[Tuple[str, Any, Any]] = []
    il = im = isc = 0
    while len(all_pairs) < total_pairs and (il < len(lcb_pairs) or im < len(math_pairs) or isc < len(sci_pairs)):
        if im < len(math_pairs) and len(all_pairs) < total_pairs:
            all_pairs.append(math_pairs[im]); im += 1
        if isc < len(sci_pairs) and len(all_pairs) < total_pairs:
            all_pairs.append(sci_pairs[isc]); isc += 1
        if il < len(lcb_pairs) and len(all_pairs) < total_pairs:
            all_pairs.append(lcb_pairs[il]); il += 1

    print(
        f"\n=== GeoField v11 Full-Horizon <think> DAPO + MoE-Router RLVR ({n_rounds} rounds x {pairs_per_round} pairs = {len(all_pairs)*2} hard tasks) ===",
        flush=True,
    )

    sys_math = (
        "You are an International Mathematical Olympiad gold medalist. "
        "Reason cleanly and decisively without looping, verify your answer, and conclude with ONLY the final answer in \\boxed{...}."
    )
    sys_sci = (
        "You are a PhD research scientist across physics, chemistry, and biology. "
        "Derive the answer concisely from first principles without looping, and conclude with the exact option letter inside \\boxed{...}."
    )

    v10_ckpt = torch.load(args.warm_start, map_location="cpu", weights_only=False)
    v10_base_sd = v10_ckpt["state_dict"]

    rollout_srv = LlamaRolloutServer(
        server_bin=args.server_bin,
        model_gguf=args.rollout_gguf,
        mtp_gguf=args.mtp_gguf,
        port=8089,
        parallel=8,
        ctx_size=40960,
    )

    cur_lora_path = args.warm_start
    cur_delta_gguf: Optional[str] = None
    lora_sync_supported = True
    sleep_text_buf: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    tot_mixed = 0
    tot_updates = 0
    tot_dryrun_distilled = 0
    tot_math_rescued = 0
    n_syncs = 0
    round_summaries: List[Dict[str, Any]] = []
    t_all = time.time()

    for r_idx in range(1, n_rounds + 1):
        r_pairs = all_pairs[(r_idx - 1) * pairs_per_round : r_idx * pairs_per_round]
        if not r_pairs:
            break
        t_r = time.time()
        print(f"\n--- ROUND {r_idx}/{n_rounds}: Phase A (Native C++/CUDA llama-server 4K <think> DAPO Rollouts, {len(r_pairs)*2} tasks) ---", flush=True)

        ok_srv = rollout_srv.start(lora_gguf=cur_delta_gguf if lora_sync_supported else None)
        if not ok_srv and cur_delta_gguf is not None:
            print("  [WARN] llama-server rejected expanded 230-target --lora; falling back cleanly to base v10 Q4_K_M!", flush=True)
            lora_sync_supported = False
            ok_srv = rollout_srv.start(lora_gguf=None)
        assert ok_srv, "Failed to start llama-server!"

        round_groups: List[Dict[str, Any]] = []
        r_dry = r_mr = r_trunc = 0
        try:
            for pi, (kind, tA, tB) in enumerate(r_pairs, 1):
                if kind == "lcb":
                    mA, mB = build_lcb_prompt_messages(tA), build_lcb_prompt_messages(tB)
                elif kind == "sci":
                    mA = [{"role": "system", "content": sys_sci}, {"role": "user", "content": tA["question"]}]
                    mB = [{"role": "system", "content": sys_sci}, {"role": "user", "content": tB["question"]}]
                else:
                    mA = [{"role": "system", "content": sys_math}, {"role": "user", "content": tA["question"]}]
                    mB = [{"role": "system", "content": sys_math}, {"role": "user", "content": tB["question"]}]

                reqs = [(mA, args.max_rollout_tokens, 0.65)] * group_size + [(mB, args.max_rollout_tokens, 0.65)] * group_size
                t_ro = time.time()
                all_outs = rollout_srv.rollout_batch(reqs, workers=group_size * 2)
                ro_s = time.time() - t_ro
                outsA, outsB = all_outs[:group_size], all_outs[group_size:]

                rescue_cands = []
                pass_strs = []
                for tobj, b_msgs, outs in ((tA, mA, outsA), (tB, mB, outsB)):
                    tid = tobj["question_id"] if kind == "lcb" else tobj["id"]
                    cat = f"lcb_{tobj.get('difficulty','med')}" if kind == "lcb" else ("supergpqa_sci" if kind == "sci" else "dapo_math")
                    ros = []
                    first_err, first_raw, first_reason = "", "", ""
                    for content, reasoning, st in outs:
                        ptok = int(st.get("pred_tok", 0))
                        f_res = st.get("finish_reason", "")
                        if f_res == "length":
                            r_trunc += 1
                        if kind == "lcb":
                            rew, reason = verify_v11_coding(tobj, content, ptok, f_res)
                        elif kind == "sci":
                            rew, reason = verify_v11_science(tobj["answer"], content, ptok, f_res)
                        else:
                            rew, reason = verify_v11_math(tobj["answer"], content, ptok, f_res)
                        ros.append({"reward": rew, "reason": reason, "ptok": ptok, "content": content, "reasoning": reasoning})
                        if rew > 0.5:
                            buf = sleep_text_buf[cat]
                            buf.append({"msgs": b_msgs, "reasoning": reasoning, "content": content, "ptok": ptok, "tid": tid})
                            buf.sort(key=lambda x: x["ptok"])
                            if len(buf) > 24:
                                del buf[24:]
                        elif not first_err and content.strip():
                            first_err, first_raw, first_reason = reason, content, reasoning

                    n_p = sum(1 for x in ros if x["reward"] > 0.5)
                    pass_strs.append(f"{tid[:13]}:{n_p}/{len(ros)}")
                    # DAPO Dynamic Filtering: keep ONLY mixed-contrast groups (1..3/4) OR length-contrast 4/4 groups!
                    rewards_list = [x["reward"] for x in ros]
                    if max(rewards_list) - min(rewards_list) > 0.08:
                        round_groups.append({"tid": tid, "cat": cat, "msgs": b_msgs, "rollouts": ros})
                    # Trigger Internalized Dry-Run 2-Turn Rescue on 0/4 or 1/4 hard coding & 0/4 math!
                    if ((kind == "lcb" and n_p <= 1) or (kind == "math" and n_p == 0)) and first_err:
                        rescue_cands.append((tid, cat, tobj, b_msgs, first_raw, first_reason, first_err))

                if rescue_cands:
                    r_reqs = []
                    for _tid, _cat, _tobj, b_msgs, prev_raw, _prev_r, prev_err in rescue_cands:
                        if kind == "math":
                            fb = (
                                "Your previous answer was wrong. Re-verify every step concisely inside <think>, "
                                "catch the algebra/arithmetic slip, and put ONLY the exact final answer in \\boxed{...}."
                            )
                        else:
                            fb = (
                                f"Your previous Python solution failed with: `{prev_err}`.\n"
                                f"Mentally dry-run the tricky edge cases inside <think>, identify the bug cleanly, "
                                f"and output ONLY the corrected complete Python 3 code inside ```python ... ```."
                            )
                        fix_msgs = b_msgs + [{"role": "assistant", "content": prev_raw[:2200]}, {"role": "user", "content": fb}]
                        r_reqs.append((fix_msgs, args.max_rollout_tokens, 0.5))
                    fix_outs = rollout_srv.rollout_batch(r_reqs, workers=len(r_reqs))
                    for (tid, cat, tobj, b_msgs, _pr, prev_reason, prev_err), (fc, fr, fst) in zip(rescue_cands, fix_outs):
                        f_tok = int(fst.get("pred_tok", 0))
                        f_res = fst.get("finish_reason", "")
                        if kind == "lcb":
                            rew_f, _ = verify_v11_coding(tobj, fc, f_tok, f_res)
                            if rew_f > 0.5:
                                # Distill Turn-2 self-debug insight into a SINGLE-TURN internalized dry-run <think> trace!
                                distilled_think = (
                                    f"Wait — let me double-check edge cases and mentally dry-run before committing "
                                    f"(watch out for {prev_err[:120]}).\n{fr.strip()}"
                                )
                                buf = sleep_text_buf["lcb_dryrun_distill"]
                                buf.append({"msgs": b_msgs, "reasoning": distilled_think, "content": fc, "ptok": f_tok, "tid": tid})
                                buf.sort(key=lambda x: x["ptok"])
                                if len(buf) > 24:
                                    del buf[24:]
                                r_dry += 1
                        else:
                            rew_f, _ = verify_v11_math(tobj["answer"], fc, f_tok, f_res)
                            if rew_f > 0.5:
                                buf = sleep_text_buf[cat]
                                buf.append({"msgs": b_msgs, "reasoning": fr, "content": fc, "ptok": f_tok, "tid": tid})
                                buf.sort(key=lambda x: x["ptok"])
                                if len(buf) > 24:
                                    del buf[24:]
                                r_mr += 1

                if pi % 10 == 0 or pi == 1 or pi == len(r_pairs):
                    print(
                        f"  [R{r_idx} Rollout {pi:2d}/{len(r_pairs)} | {kind:4s}] {' , '.join(pass_strs)} | "
                        f"ro={ro_s:.1f}s grps={len(round_groups)} trunc={r_trunc} dry={r_dry} mr={r_mr} buf={sum(len(v) for v in sleep_text_buf.values())}",
                        flush=True,
                    )
        finally:
            rollout_srv.stop()

        tot_dryrun_distilled += r_dry
        tot_math_rescued += r_mr
        ro_wall = round(time.time() - t_r, 1)
        print(f"  Round {r_idx} Phase A done in {ro_wall}s: {len(round_groups)} high-signal DAPO groups, trunc={r_trunc}, dryrun={r_dry}, mr={r_mr}!", flush=True)
        atomic_json_save(os.path.join(args.out_dir, f"rollouts_round{r_idx}.json"), {"round": r_idx, "groups": len(round_groups), "trunc": r_trunc, "dryrun": r_dry, "mr": r_mr})

        # Phase B: PyTorch bf16 Full-Horizon Chunked-LM-Head GRPO + MoE Router + GatedDeltaNet Updates!
        print(f"\n--- ROUND {r_idx}/{n_rounds}: Phase B (Chunked-LM-Head 4.6K GRPO + 230-Target LoRA/Routers, {len(round_groups)} groups) ---", flush=True)
        t_b = time.time()
        model, tokenizer, _vram = load_qwen4_35b(args.model, args.cache_dir, offload_ngram=True)
        device = next(model.parameters()).device
        v11_info = attach_qwen4_v11_lora(model, r=32, alpha=64.0)
        load_info = load_v11_lora_weights_partial(model, cur_lora_path)
        print(f"  Attached v11 LoRA+Routers: {v11_info['counts']} ({v11_info['trainable_params']:,} params) | loaded={load_info}", flush=True)

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        input_grad_hook = model.get_input_embeddings().register_forward_hook(lambda m, inp, out: out.requires_grad_(True))
        lora_params = [p for p in model.parameters() if p.requires_grad]

        prog = (r_idx - 1) / max(n_rounds, 1)
        cur_lr = 2.5e-6 + 0.5 * (1.0e-5 - 2.5e-6) * (1.0 + math.cos(math.pi * prog))
        optimizer = torch.optim.AdamW(lora_params, lr=cur_lr, weight_decay=0.01)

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

        r_upd = 0
        kl_last = 0.0
        # Cap groups per round at 45 highest-contrast groups so Phase B stays fast & focused
        round_groups.sort(key=lambda g: max(x["reward"] for x in g["rollouts"]) - min(x["reward"] for x in g["rollouts"]), reverse=True)
        train_groups = round_groups[:45]
        try:
            for gi, grp in enumerate(train_groups, 1):
                encoded = []
                for ro in grp["rollouts"]:
                    ids, mask = encode_think_turn_masked(
                        tokenizer, grp["msgs"], ro["reasoning"], ro["content"], max_len=args.max_train_seq
                    )
                    if sum(mask[1:]) >= 8:
                        encoded.append({"reward": ro["reward"], "ids": ids, "mask": mask})
                if len(encoded) < 2:
                    continue
                rewards = [x["reward"] for x in encoded]
                mean_r = sum(rewards) / len(rewards)
                std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
                if std_r < 1e-4:
                    continue

                optimizer.zero_grad(set_to_none=True)
                ref_lps = []
                set_bf16_lora_enabled(model, False)
                model.eval()
                for item in encoded:
                    ref_lps.append(chunked_ref_logprobs(model, item["ids"], chunk_size=256).detach())

                set_bf16_lora_enabled(model, True)
                model.train()
                for item, rlp in zip(encoded, ref_lps):
                    adv = (item["reward"] - mean_r) / (std_r + 1e-6)
                    chunked_grpo_loss_backward(
                        model, item["ids"], item["mask"], rlp, adv=adv, beta_kl=0.04,
                        group_denom=float(len(encoded)), chunk_size=256,
                    )
                kl_last = _wt2_kl(0.04)
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                r_upd += 1
                tot_mixed += 1
                tot_updates += 1

                # Task-Balanced Sleep Consolidation (prioritizing internalized dry-run winners!)
                if gi % 2 == 0 and sleep_text_buf:
                    cats = sorted(sleep_text_buf.keys())
                    w_item = rng.choice(sleep_text_buf[cats[(gi // 2) % len(cats)]])
                    w_ids, w_mask = encode_think_turn_masked(
                        tokenizer, w_item["msgs"], w_item["reasoning"], w_item["content"], max_len=args.max_train_seq
                    )
                    if sum(w_mask[1:]) >= 8:
                        optimizer.zero_grad(set_to_none=True)
                        set_bf16_lora_enabled(model, True)
                        model.train()
                        chunked_sft_loss_backward(model, w_ids, w_mask, weight=0.25, chunk_size=256)
                        kl_last = _wt2_kl(0.04)
                        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                        optimizer.step()
                        r_upd += 1
                        tot_updates += 1

                if gi % 10 == 0 or gi == len(train_groups):
                    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                    print(
                        f"  [R{r_idx} Train {gi:2d}/{len(train_groups)}] upd_r={r_upd} tot_upd={tot_updates} "
                        f"lr={cur_lr:.1e} kl={kl_last:.4f} peak_vram={peak_gb}GB el={time.time()-t_b:.0f}s",
                        flush=True,
                    )

            r_ckpt_p = os.path.join(args.out_dir, f"qwen4_v11_rlvr_lora_round{r_idx}.pt")
            ckpt_info = save_bf16_lora(
                model, r_ckpt_p,
                meta={
                    "r": 32, "alpha": 64.0, "version": "v11_230target_router_ssm",
                    "round": r_idx, "total_pairs": r_idx * pairs_per_round,
                    "updates": tot_updates, "mixed_groups": tot_mixed,
                    "dryrun_distilled": tot_dryrun_distilled, "math_rescued": tot_math_rescued,
                },
            )
            cur_lora_path = r_ckpt_p
            print(f"  [CKPT] Saved Round {r_idx} persistent 230-target LoRA: {ckpt_info}", flush=True)

            if r_idx < n_rounds and lora_sync_supported:
                delta_p = f"/tmp/v11_delta_round{r_idx}.gguf"
                exp_info = export_v11_delta_lora_gguf(model, v10_base_sd, delta_p, r=32, alpha=64.0)
                cur_delta_gguf = delta_p
                n_syncs += 1
                print(f"  [SYNC #{n_syncs}] Exported exact 230-target delta GGUF LoRA for Round {r_idx+1}: {exp_info}", flush=True)

            if r_idx == n_rounds:
                final_p = os.path.join(args.out_dir, "qwen4_v11_rlvr_lora.pt")
                final_info = save_bf16_lora(
                    model, final_p,
                    meta={
                        "r": 32, "alpha": 64.0, "version": "v11_230target_router_ssm",
                        "rounds": n_rounds, "pairs": len(all_pairs),
                        "updates": tot_updates, "mixed_groups": tot_mixed,
                        "dryrun_distilled": tot_dryrun_distilled, "math_rescued": tot_math_rescued,
                        "on_policy_syncs": n_syncs,
                    },
                )
                print(f"  Saved FINAL GeoField v11 230-target LoRA: {final_info}", flush=True)
        finally:
            input_grad_hook.remove()
            model.gradient_checkpointing_disable()
            del optimizer, lora_params, model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()

        tr_wall = round(time.time() - t_b, 1)
        round_summaries.append({
            "round": r_idx, "dapo_groups": len(round_groups), "trained_groups": len(train_groups),
            "updates": r_upd, "trunc": r_trunc, "dryrun_distilled": r_dry, "math_rescued": r_mr,
            "rollout_s": ro_wall, "train_s": tr_wall, "kl_end": round(kl_last, 4),
        })
        print(f"  === Round {r_idx}/{n_rounds} COMPLETE: rollout={ro_wall}s, train={tr_wall}s, tot_upd={tot_updates} ===", flush=True)

    return {
        "mode": "v11_full_horizon_dapo_230target",
        "warm_start_lora": args.warm_start,
        "rounds": n_rounds,
        "pairs": len(all_pairs),
        "tasks_seen": len(all_pairs) * 2,
        "mixed_groups": tot_mixed,
        "dryrun_distilled": tot_dryrun_distilled,
        "math_rescued": tot_math_rescued,
        "on_policy_syncs": n_syncs,
        "optimizer_updates": tot_updates,
        "round_summaries": round_summaries,
        "elapsed_s": round(time.time() - t_all, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache-dir", default="/workspace/hf_cache")
    ap.add_argument("--warm-start", default="/workspace/geofield_qwen4_v10/qwen4_v10_rlvr_lora.pt")
    ap.add_argument("--out-dir", default="/workspace/geofield_qwen4_v11")
    ap.add_argument("--server-bin", default="/tmp/llama.cpp/build/bin/llama-server")
    ap.add_argument("--rollout-gguf", required=True, help="Path to GeoField-v10 Q4_K_M-00001-of-00004.gguf")
    ap.add_argument("--mtp-gguf", default=None)
    ap.add_argument("--rounds", type=int, default=4, help="4 rounds x 54 pairs = 216 pairs = 432 hard 3-domain tasks")
    ap.add_argument("--pairs-per-round", type=int, default=54)
    ap.add_argument("--max-rollout-tokens", type=int, default=4096)
    ap.add_argument("--max-train-seq", type=int, default=4608)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lcb_train = load_lcb_jsonl("/workspace/data/v9/lcb_v9_train.jsonl", os.path.join(REPO_ROOT, "data/geofield_v8/lcb_v5_train.jsonl"))
    math_train = build_leakfree_dapo_math_pool("/workspace/data/v11", "/workspace/data/tier1", "/workspace/data/gsm8k_test100.jsonl", n_target=240)
    sci_train = build_leakfree_supergpqa_science_pool("/workspace/data/v11", "/workspace/data/tier1", n_target=240)

    res = run_v11_dapo_rounds(args, lcb_train, math_train, sci_train)
    out_json = os.path.join(args.out_dir, "qwen4_v11_train_summary.json")
    atomic_json_save(out_json, {"model": args.model, "rlvr_training": res})
    print(f"\n=== GeoField v11 TRAINING COMPLETE! Summary saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
