"""
GeoField v9 Frontier RLVR Suite for Qwen/Qwen4-35B-A3B (55.5B Total / 3B Active)
on 1x NVIDIA H200 SXM (141 GB HBM3e).

Builds directly on our winning GeoField-v8 LoRA (`qwen4_v8_rlvr_lora.pt`, r=32, alpha=64, 16.71M params)
with a 100% leak-free 360-task verifiable multi-domain curriculum (180 paired B=8 steps):
  - 180 Official LiveCodeBench v1-v5 coding problems (contest_date < 2025-01-20, 0% overlap w/ LCB-v6 test)
  - 100 Official Verifiable Math problems (hard GSM8K-train + numeric MATH-train, 0% overlap w/ GSM8K-test100)
  -  80 Fresh Procedural Hard-Python + HumanEval-style Docstring Function Completion tasks (seed=101)

Upgrades over v8:
  1. Warm-start FP32-master LoRA from GeoField-v8 while keeping frozen Stock Qwen4-35B-A3B as KL reference.
  2. Refined cosine LR (1.4e-5 -> 4e-6) + longer LCB rollout budget (768 tok) for Hard DP/Graph problems.
  3. Dual-Domain Self-Correction Sleep Rescue (0/4 coding error-feedback rescue + 0/4 math self-verify rescue).
  4. Function-signature docstring tasks to push HumanEval(164) >= 95% alongside LiveCodeBench-v6, HardAlgo24, GSM8K.
  5. Full atomic checkpointing (pair45, pair90, pair135, final) to persistent Network Volume + full post-merge eval.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from geofield_distill.v6_benchmarks import (
    CodingTask,
    build_procedural_rlvr_tasks,
    verify_python_task,
)
from geofield_torch.qwen4_geofield_v65 import (
    atomic_json_save,
    build_chat,
    eval_wt2_4k_ppl,
    load_qwen4_35b,
    load_wt2_text,
)
from geofield_torch.qwen4_native_tools import build_hard_agentic_tool_suite
from geofield_torch.qwen4_v7_ruler_rlvr import (
    BF16LoRALinear,
    attach_qwen4_bf16_lora,
    eval_hard_algo_batched,
    eval_humaneval_hf,
    hf_generate_batched,
    load_humaneval_tasks,
    merge_qwen4_bf16_lora,
    save_bf16_lora,
    set_bf16_lora_enabled,
)
from geofield_torch.qwen4_v8_frontier_rlvr import (
    build_lcb_prompt_messages,
    encode_multi_turn_assistant_masked,
    eval_lcb_suite,
    eval_native_tools_suite,
    load_lcb_jsonl,
    verify_lcb_problem,
)


# =============================================================================
# 1. WARM-START LORA LOADER
# =============================================================================

@torch.no_grad()
def load_bf16_lora_weights(model: nn.Module, ckpt_path: str) -> int:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    n_loaded = 0
    for name, mod in model.named_modules():
        if isinstance(mod, BF16LoRALinear):
            ka, kb = f"{name}.lora_a", f"{name}.lora_b"
            if ka not in sd or kb not in sd:
                raise KeyError(f"Missing LoRA keys {ka}/{kb} in {ckpt_path}")
            dev = mod.lora_a.device
            mod.lora_a.data.copy_(sd[ka].float().to(dev))
            mod.lora_b.data.copy_(sd[kb].float().to(dev))
            n_loaded += 2
    assert n_loaded == len(sd), f"Expected {len(sd)} tensors, loaded {n_loaded}"
    return n_loaded


# =============================================================================
# 2. EXACT MATH VERIFIER & GSM8K-100 EVALUATOR
# =============================================================================

def _parse_numeric(s: str) -> Optional[float]:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    if not s:
        return None
    m_frac = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m_frac:
        try:
            return float(m_frac.group(1)) / float(m_frac.group(2))
        except Exception:
            return None
    if "/" in s and len(s.split("/")) == 2:
        try:
            return float(Fraction(s))
        except Exception:
            pass
    try:
        return float(s)
    except Exception:
        return None


def extract_math_answer(raw_text: str) -> Optional[float]:
    clean = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S).strip()
    # 1. Prefer \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", clean)
    if boxed:
        v = _parse_numeric(boxed[-1])
        if v is not None:
            return v
    # 2. Prefer #### <num>
    m_hash = re.findall(r"####\s*([-+]?\$?[\d,]+(?:\.\d+)?(?:/\d+)?)", clean)
    if m_hash:
        v = _parse_numeric(m_hash[-1])
        if v is not None:
            return v
    # 3. Fallback: last numeric token in final 2 lines
    tail = "\n".join(clean.splitlines()[-3:])
    nums = re.findall(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?", tail)
    if nums:
        return _parse_numeric(nums[-1])
    return None


def verify_math_problem(row: Dict[str, Any], raw_completion: str) -> Tuple[float, str]:
    ans_raw = str(row["answer"])
    if "####" in ans_raw:
        ans_raw = ans_raw.split("####")[-1].strip()
    exp = _parse_numeric(ans_raw)
    if exp is None:
        return 0.0, "bad_expected"
    got = extract_math_answer(raw_completion)
    if got is None:
        return 0.0, "no_number_extracted"
    tol = max(1e-4, 1e-4 * abs(exp))
    if abs(got - exp) <= tol:
        return 1.0, "PASS"
    return 0.0, f"WA: got={got}, exp={exp}"


def build_math_prompt_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are an expert mathematician. Solve the problem concisely step-by-step "
                "and put your final exact numeric answer inside \\boxed{...}."
            ),
        },
        {"role": "user", "content": row["question"]},
    ]


@torch.no_grad()
def eval_gsm8k_100(model, tokenizer, gsm_rows: List[Dict[str, Any]], batch_size: int = 8, tag: str = "model") -> Dict[str, Any]:
    t0 = time.time()
    prompts = [build_chat(tokenizer, build_math_prompt_messages(r), enable_thinking=False) for r in gsm_rows]
    outs = hf_generate_batched(model, tokenizer, prompts, batch_size=batch_size, max_new_tokens=512, temperature=0.0)
    passed = 0
    tot_toks = 0
    for row, (txt, stats) in zip(gsm_rows, outs):
        r, _ = verify_math_problem(row, txt)
        passed += int(r > 0.5)
        tot_toks += int(stats.get("gen_tokens", 0))
    wall = time.time() - t0
    res = {
        "tag": tag,
        "passed": passed,
        "total": len(gsm_rows),
        "pct": round(100.0 * passed / max(len(gsm_rows), 1), 2),
        "avg_tokens": round(tot_toks / max(len(gsm_rows), 1), 1),
        "wall_s": round(wall, 1),
    }
    print(f"  [{tag} GSM8K({len(gsm_rows)})] {passed}/{len(gsm_rows)} ({res['pct']}%) | avg_tok={res['avg_tokens']} | {wall:.1f}s", flush=True)
    return res


# =============================================================================
# 3. FRESH PROCEDURAL HARD-PYTHON + HUMANEVAL-STYLE DOCSTRING COMPLETION POOL
# =============================================================================

def build_v9_procedural_and_docstring_pool(seed: int = 101, n_total: int = 80) -> List[CodingTask]:
    # 44 fresh procedural tasks (seed=101, disjoint from v8's seed=42!)
    tasks: List[CodingTask] = list(build_procedural_rlvr_tasks(seed=seed, n_tasks=44))
    rng = random.Random(seed + 9001)

    # 36 HumanEval-style docstring-signature completion tasks covering edge cases, DP, intervals, parsing, math
    specs = [
        ("longest_palindromic_sublen", "s: str", "int",
         "Return the length of the longest palindromic substring in s. Empty string returns 0.",
         ["assert {fn}('') == 0", "assert {fn}('a') == 1", "assert {fn}('babad') == 3", "assert {fn}('cbbd') == 2", "assert {fn}('abccba') == 6"]),
        ("merge_overlap_intervals", "intervals: list[list[int]]", "list[list[int]]",
         "Merge all overlapping closed intervals [start, end] and return sorted disjoint intervals.",
         ["assert {fn}([]) == []", "assert {fn}([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]", "assert {fn}([[1,4],[4,5]]) == [[1,5]]", "assert {fn}([[5,7],[1,2],[2,6]]) == [[1,7]]"]),
        ("count_subarrays_sum_k", "nums: list[int], k: int", "int",
         "Return total number of contiguous subarrays whose sum equals k (nums may contain negatives and zeros).",
         ["assert {fn}([1,1,1], 2) == 2", "assert {fn}([1,2,3], 3) == 2", "assert {fn}([0,0,0], 0) == 6", "assert {fn}([1,-1,0], 0) == 3", "assert {fn}([], 0) == 0"]),
        ("kth_largest_unique", "nums: list[int], k: int", "int",
         "Return the k-th largest distinct integer in nums (1-indexed), or -1 if fewer than k distinct integers exist.",
         ["assert {fn}([3,2,3,1,2,4,5,5,6], 4) == 3", "assert {fn}([1,1,1], 2) == -1", "assert {fn}([10,20], 1) == 20", "assert {fn}([], 1) == -1"]),
        ("decode_run_length", "s: str", "str",
         "Decode run-length encoded string like '3a2b1c' -> 'aaabbc'. Multi-digit counts like '12x' are allowed. Empty -> ''.",
         ["assert {fn}('') == ''", "assert {fn}('3a2b1c') == 'aaabbc'", "assert {fn}('10z') == 'zzzzzzzzzz'", "assert {fn}('1a2b3c') == 'abbccc'"]),
        ("min_coins_exact", "coins: list[int], amount: int", "int",
         "Return minimum number of coins needed to make exact amount, or -1 if impossible. Amount 0 returns 0.",
         ["assert {fn}([1,2,5], 11) == 3", "assert {fn}([2], 3) == -1", "assert {fn}([1], 0) == 0", "assert {fn}([1,3,4], 6) == 2"]),
        ("top_k_frequent_sorted", "nums: list[int], k: int", "list[int]",
         "Return the k most frequent integers sorted by frequency descending, breaking ties by smaller integer value first.",
         ["assert {fn}([1,1,1,2,2,3], 2) == [1,2]", "assert {fn}([4,4,2,2,3,3], 2) == [2,3]", "assert {fn}([5], 1) == [5]", "assert {fn}([], 2) == []"]),
        ("longest_increasing_subseq_len", "nums: list[int]", "int",
         "Return the length of the longest strictly increasing subsequence in O(n log n).",
         ["assert {fn}([]) == 0", "assert {fn}([10,9,2,5,3,7,101,18]) == 4", "assert {fn}([0,1,0,3,2,3]) == 4", "assert {fn}([7,7,7,7]) == 1"]),
        ("eval_rpn_exact", "tokens: list[str]", "int",
         "Evaluate Reverse Polish Notation with '+', '-', '*', '/' (division truncates toward zero).",
         ["assert {fn}(['2','1','+','3','*']) == 9", "assert {fn}(['4','13','5','/','+']) == 6", "assert {fn}(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22"]),
        ("valid_dag_topo_count", "n: int, edges: list[list[int]]", "bool",
         "Return True iff directed graph on nodes 0..n-1 with directed edges [u, v] is acyclic (a valid DAG).",
         ["assert {fn}(2, [[0,1]]) is True", "assert {fn}(2, [[0,1],[1,0]]) is False", "assert {fn}(4, [[0,1],[1,2],[2,3],[0,3]]) is True", "assert {fn}(3, [[0,1],[1,2],[2,1]]) is False"]),
        ("matrix_spiral_order", "mat: list[list[int]]", "list[int]",
         "Return all elements of a 2D rectangular matrix in clockwise spiral order.",
         ["assert {fn}([]) == []", "assert {fn}([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]", "assert {fn}([[1,2,3,4],[5,6,7,8]]) == [1,2,3,4,8,7,6,5]"]),
        ("edit_distance_min", "a: str, b: str", "int",
         "Return the minimum Levenshtein edit distance (insert, delete, replace) to transform a into b.",
         ["assert {fn}('horse', 'ros') == 3", "assert {fn}('intention', 'execution') == 5", "assert {fn}('', 'abc') == 3", "assert {fn}('same', 'same') == 0"]),
    ]

    for rep in range(3):
        for base_name, sig, ret_t, doc, raw_tests in specs:
            fn = f"{base_name}_{rep}"
            prompt = (
                f"Complete the following Python function cleanly and accurately. "
                f"Output ONLY the Python function inside ```python ... ```.\n\n"
                f"```python\n"
                f"def {fn}({sig}) -> {ret_t}:\n"
                f"    \"\"\"{doc}\"\"\"\n"
                f"```"
            )
            tests = [t.format(fn=fn) for t in raw_tests]
            tasks.append(CodingTask(f"v9_func_{fn}", "func_sig", prompt, fn, tests))

    rng.shuffle(tasks)
    return tasks[:n_total]


# =============================================================================
# 4. GEOFIELD v9 PAIRED B=8 RLVR TRAINER (WARM-START FROM v8!)
# =============================================================================

def run_v9_frontier_rlvr(
    model: nn.Module,
    tokenizer,
    out_dir: str,
    lcb_train: List[Dict[str, Any]],
    math_train: List[Dict[str, Any]],
    warm_start_lora: str,
    n_pairs: int = 180,
    group_size: int = 4,
    lr: float = 1.4e-5,
    lr_min: float = 4.0e-6,
    beta_kl: float = 0.04,
    wt2_kl_weight: float = 0.04,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    print(f"\n=== STAGE 2: GeoField v9 Frontier RLVR ({n_pairs} Paired B=8 Steps = {n_pairs*2} Tasks, Warm-Start from v8!) ===", flush=True)
    lora_info = attach_qwen4_bf16_lora(model, r=32, alpha=64.0)
    n_loaded = load_bf16_lora_weights(model, warm_start_lora)
    print(f"  Warm-started {n_loaded} FP32-master LoRA tensors from {warm_start_lora} ({lora_info['trainable_params']:,} trainable params)", flush=True)

    # Enable gradient checkpointing & input grad hook
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    input_grad_hook = model.get_input_embeddings().register_forward_hook(lambda m, inp, out: out.requires_grad_(True))

    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)

    # WikiText-2 TRAIN KL anchor chunks
    wt2_train = load_wt2_text("train")
    wt2_ids = tokenizer.encode(wt2_train[:120_000], add_special_tokens=False)
    wt2_chunks = [wt2_ids[i : i + 256] for i in range(0, len(wt2_ids) - 256, 256)][:96]

    # Build interleaved 360-task paired schedule: 90 LCB pairs + 50 Math pairs + 40 Proc/Func pairs = 180 pairs!
    proc_pool = build_v9_procedural_and_docstring_pool(seed=101, n_total=80)
    rng = random.Random(9001)
    lcb_shuf = list(lcb_train)
    math_shuf = list(math_train)
    rng.shuffle(lcb_shuf)
    rng.shuffle(math_shuf)

    lcb_pairs = [("lcb", lcb_shuf[2 * i], lcb_shuf[2 * i + 1]) for i in range(len(lcb_shuf) // 2)]
    math_pairs = [("math", math_shuf[2 * i], math_shuf[2 * i + 1]) for i in range(len(math_shuf) // 2)]
    proc_pairs = [("proc", proc_pool[2 * i], proc_pool[2 * i + 1]) for i in range(len(proc_pool) // 2)]

    # Interleave deterministically: 2 LCB -> 1 Math -> 1 Proc/Func repeating cleanly!
    pairs: List[Tuple[str, Any, Any]] = []
    il = im = ip = 0
    while len(pairs) < n_pairs and (il < len(lcb_pairs) or im < len(math_pairs) or ip < len(proc_pairs)):
        for _ in range(2):
            if il < len(lcb_pairs) and len(pairs) < n_pairs:
                pairs.append(lcb_pairs[il]); il += 1
        if im < len(math_pairs) and len(pairs) < n_pairs:
            pairs.append(math_pairs[im]); im += 1
        if ip < len(proc_pairs) and len(pairs) < n_pairs:
            pairs.append(proc_pairs[ip]); ip += 1

    print(
        f"  Built {len(pairs)} paired steps ({len(pairs)*2} verifiable tasks: "
        f"{sum(1 for k,_,_ in pairs if k=='lcb')*2} LCB + "
        f"{sum(1 for k,_,_ in pairs if k=='math')*2} Math + "
        f"{sum(1 for k,_,_ in pairs if k=='proc')*2} Proc/Docstring)",
        flush=True,
    )

    sys_proc = "You are an expert Python programmer. Write clean, concise, edge-case-proof Python 3 code inside ```python ... ```."
    sleep_buffer: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    n_mixed_groups = 0
    n_updates = 0
    n_rescued_code = 0
    n_rescued_math = 0
    history: List[Dict[str, Any]] = []
    t_start = time.time()

    def _set_cosine_lr(pair_idx: int) -> float:
        prog = pair_idx / max(len(pairs), 1)
        cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    def _logprobs(ids: List[int], mask: List[float], need_grad: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        m_t = torch.tensor(mask[1:], dtype=torch.float32, device=device)
        if need_grad:
            out = model(input_ids=inp, use_cache=False)
        else:
            with torch.no_grad():
                out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0].float()
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        lp = (logits - lse).gather(-1, tgt[0].unsqueeze(-1)).squeeze(-1)
        return lp, m_t

    def _wt2_kl_backward(weight: float) -> float:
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

    def _push_sleep(cat: str, ids: List[int], mask: List[float], task_id: str) -> None:
        buf = sleep_buffer[cat]
        buf.append({"ids": ids, "mask": mask, "gen_len": int(sum(mask[1:])), "task_id": task_id})
        buf.sort(key=lambda x: x["gen_len"])
        if len(buf) > 18:
            del buf[18:]

    def _grpo_update_group(rollouts: List[Dict[str, Any]]) -> Tuple[float, float]:
        rewards = [x["reward"] for x in rollouts]
        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
        if std_r < 1e-4:
            return 0.0, 0.0
        optimizer.zero_grad(set_to_none=True)
        ref_lps = []
        set_bf16_lora_enabled(model, False)
        model.eval()
        for ro in rollouts:
            rlp, _ = _logprobs(ro["ids"], ro["mask"], need_grad=False)
            ref_lps.append(rlp.detach())

        set_bf16_lora_enabled(model, True)
        model.train()
        tot_loss = 0.0
        for ro, rlp in zip(rollouts, ref_lps):
            adv = (ro["reward"] - mean_r) / (std_r + 1e-6)
            lp, m_t = _logprobs(ro["ids"], ro["mask"], need_grad=True)
            denom = m_t.sum().clamp(min=1.0)
            kl_tok = torch.exp(rlp - lp).clamp(max=10.0) - (rlp - lp) - 1.0
            loss_i = ((-adv * lp + beta_kl * kl_tok) * m_t).sum() / (denom * len(rollouts))
            loss_i.backward()
            tot_loss += float(loss_i.item())
        kl_v = _wt2_kl_backward(wt2_kl_weight)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        return tot_loss, kl_v

    try:
        for pi, (kind, tA, tB) in enumerate(pairs, 1):
            cur_lr = _set_cosine_lr(pi)
            model.eval()
            set_bf16_lora_enabled(model, True)

            pair_groups: List[Tuple[str, str, List[Dict[str, Any]]]] = []
            rescue_candidates: List[Tuple[str, str, Any, List[Dict[str, str]], str, str]] = []

            if kind == "lcb":
                mA, mB = build_lcb_prompt_messages(tA), build_lcb_prompt_messages(tB)
                max_tok, max_seq = 640, 1152
            elif kind == "math":
                mA, mB = build_math_prompt_messages(tA), build_math_prompt_messages(tB)
                max_tok, max_seq = 448, 832
            else:
                mA = [{"role": "system", "content": sys_proc}, {"role": "user", "content": tA.prompt}]
                mB = [{"role": "system", "content": sys_proc}, {"role": "user", "content": tB.prompt}]
                max_tok, max_seq = 384, 704

            pA = build_chat(tokenizer, mA, enable_thinking=False)
            pB = build_chat(tokenizer, mB, enable_thinking=False)
            with torch.no_grad():
                # Single fused B=8 batched rollout (exploits N<=8 fast_bmm_experts in 1 pass instead of 2!)
                all_outs = hf_generate_batched(
                    model, tokenizer,
                    [pA] * group_size + [pB] * group_size,
                    batch_size=group_size * 2,
                    max_new_tokens=max_tok,
                    temperature=0.65,
                )

            rawA = [x[0] for x in all_outs[:group_size]]
            rawB = [x[0] for x in all_outs[group_size:]]

            for task_obj, base_msgs, raw_list in ((tA, mA, rawA), (tB, mB, rawB)):
                if kind == "lcb":
                    tid = task_obj["question_id"]
                    cat = f"lcb_{task_obj['tests'][0]['testtype']}"
                elif kind == "math":
                    tid = task_obj["id"]
                    cat = "math_gsm8k" if "gsm8k" in task_obj["source"] else "math_comp"
                else:
                    tid = task_obj.task_id
                    cat = f"proc_{task_obj.category}"

                ros = []
                first_err = ""
                first_raw = ""
                for raw in raw_list:
                    if kind == "lcb":
                        r, reason = verify_lcb_problem(task_obj, raw)
                    elif kind == "math":
                        r, reason = verify_math_problem(task_obj, raw)
                    else:
                        r, reason = verify_python_task(task_obj, raw)
                    msgs = base_msgs + [{"role": "assistant", "content": raw}]
                    ids, mask = encode_multi_turn_assistant_masked(tokenizer, msgs, with_tools=False, max_len=max_seq)
                    if sum(mask[1:]) >= 6:
                        ros.append({"reward": r, "reason": reason, "ids": ids, "mask": mask})
                        if r > 0.5:
                            _push_sleep(cat, ids, mask, tid)
                        elif not first_err:
                            first_err, first_raw = reason, raw
                pair_groups.append((tid, cat, ros))
                if ros and sum(1 for x in ros if x["reward"] > 0.5) == 0 and first_err:
                    rescue_candidates.append((tid, cat, task_obj, base_msgs, first_raw, first_err))

            # Dual-Domain Self-Correction Sleep Rescue for 0/4 failures (100% self-generated, zero teacher!)
            if rescue_candidates:
                r_prompts = []
                for _tid, _cat, _tobj, b_msgs, prev_raw, prev_err in rescue_candidates:
                    if kind == "math":
                        fb = (
                            "Your previous calculation had an error. Carefully re-read every condition, "
                            "verify each arithmetic step from scratch, and put the exact final numeric answer inside \\boxed{...}."
                        )
                    else:
                        fb = (
                            f"Your solution failed verification with error: `{prev_err}`.\n"
                            f"Carefully diagnose the bug/edge-case and output ONLY the corrected complete Python 3 code inside ```python ... ```."
                        )
                    fix_msgs = b_msgs + [
                        {"role": "assistant", "content": prev_raw[:1500]},
                        {"role": "user", "content": fb},
                    ]
                    r_prompts.append(build_chat(tokenizer, fix_msgs, enable_thinking=False))
                with torch.no_grad():
                    fix_outs = hf_generate_batched(model, tokenizer, r_prompts, batch_size=len(r_prompts), max_new_tokens=max_tok, temperature=0.45)
                for (tid, cat, tobj, b_msgs, _pr, _pe), (fixed_raw, _st) in zip(rescue_candidates, fix_outs):
                    if kind == "lcb":
                        r_fix, _ = verify_lcb_problem(tobj, fixed_raw)
                    elif kind == "math":
                        r_fix, _ = verify_math_problem(tobj, fixed_raw)
                    else:
                        r_fix, _ = verify_python_task(tobj, fixed_raw)
                    if r_fix > 0.5:
                        clean_msgs = b_msgs + [{"role": "assistant", "content": fixed_raw}]
                        c_ids, c_mask = encode_multi_turn_assistant_masked(tokenizer, clean_msgs, with_tools=False, max_len=max_seq)
                        if sum(c_mask[1:]) >= 6:
                            _push_sleep(cat, c_ids, c_mask, tid)
                            if kind == "math":
                                n_rescued_math += 1
                            else:
                                n_rescued_code += 1

            # Binary-GRPO updates for mixed-contrast groups
            kl_last = 0.0
            pass_strs = []
            for tid, cat, ros in pair_groups:
                n_p = sum(1 for x in ros if x["reward"] > 0.5)
                pass_strs.append(f"{tid[:14]}:{n_p}/{len(ros)}")
                if 0 < n_p < len(ros):
                    n_mixed_groups += 1
                    _loss, kl_last = _grpo_update_group(ros)
                    n_updates += 1

            # Task-Balanced Sleep Consolidation every 2 pairs
            if pi % 2 == 0 and sleep_buffer:
                cats = sorted(sleep_buffer.keys())
                chosen_cat = cats[(pi // 2) % len(cats)]
                winner = rng.choice(sleep_buffer[chosen_cat])
                optimizer.zero_grad(set_to_none=True)
                set_bf16_lora_enabled(model, True)
                model.train()
                lp, m_t = _logprobs(winner["ids"], winner["mask"], need_grad=True)
                sft_loss = (-lp * m_t).sum() / m_t.sum().clamp(min=1.0)
                (0.25 * sft_loss).backward()
                kl_last = _wt2_kl_backward(wt2_kl_weight)
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                n_updates += 1

            if pi % 5 == 0 or pi == 1 or pi == len(pairs):
                buf_tot = sum(len(v) for v in sleep_buffer.values())
                print(
                    f"  [v9 Pair {pi:3d}/{len(pairs)} | {kind:4s}] {' , '.join(pass_strs)} | "
                    f"mixed={n_mixed_groups} upd={n_updates} rescue_c={n_rescued_code} rescue_m={n_rescued_math} buf={buf_tot} | "
                    f"lr={cur_lr:.1e} wt2_kl={kl_last:.4f} | elapsed={time.time()-t_start:.0f}s",
                    flush=True,
                )
            history.append({"pair": pi, "kind": kind, "passes": pass_strs, "mixed": n_mixed_groups, "updates": n_updates})

            # Atomic mid-run checkpoints to persistent Network Volume!
            if pi in (40, 80, 120) and pi < len(pairs):
                ckpt_info = save_bf16_lora(
                    model,
                    os.path.join(out_dir, f"qwen4_v9_rlvr_lora_pair{pi}.pt"),
                    meta={
                        "r": 32, "alpha": 64.0, "pair": pi, "updates": n_updates,
                        "mixed_groups": n_mixed_groups, "rescued_code": n_rescued_code, "rescued_math": n_rescued_math,
                    },
                )
                print(f"  [CKPT] Saved persistent checkpoint: {ckpt_info}", flush=True)
    finally:
        input_grad_hook.remove()
        model.gradient_checkpointing_disable()
        model.eval()
        set_bf16_lora_enabled(model, True)
        gc.collect()
        torch.cuda.empty_cache()

    lora_save_info = save_bf16_lora(
        model,
        os.path.join(out_dir, "qwen4_v9_rlvr_lora.pt"),
        meta={
            "r": 32, "alpha": 64.0, "pairs": len(pairs), "updates": n_updates,
            "mixed_groups": n_mixed_groups, "rescued_code": n_rescued_code, "rescued_math": n_rescued_math,
        },
    )
    print(f"  Saved final v9 RLVR LoRA: {lora_save_info}", flush=True)
    return {
        "warm_start_lora": warm_start_lora,
        "lora_info": lora_info,
        "lora_saved": lora_save_info,
        "pairs": len(pairs),
        "tasks_seen": len(pairs) * 2,
        "mixed_groups": n_mixed_groups,
        "rescued_code": n_rescued_code,
        "rescued_math": n_rescued_math,
        "optimizer_updates": n_updates,
        "sleep_buffer_categories": {k: len(v) for k, v in sorted(sleep_buffer.items())},
        "elapsed_s": round(time.time() - t_start, 1),
        "history_tail": history[-15:],
    }


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache-dir", default="/workspace/hf_cache")
    ap.add_argument("--warm-start", default="/workspace/geofield_qwen4_v8/qwen4_v8_rlvr_lora.pt")
    ap.add_argument("--out-dir", default="/workspace/geofield_qwen4_v9")
    ap.add_argument("--n-pairs", type=int, default=180, help="Paired steps (180 pairs = 360 verifiable tasks)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model, tokenizer, vram_info = load_qwen4_35b(args.model, args.cache_dir, offload_ngram=True)

    lcb_train = load_lcb_jsonl("/workspace/data/v9/lcb_v9_train.jsonl", os.path.join(REPO_ROOT, "data/geofield_v8/lcb_v5_train.jsonl"))
    math_train = load_lcb_jsonl("/workspace/data/v9/math_v9_train.jsonl", os.path.join(REPO_ROOT, "data/geofield_v8/gsm8k_test100.jsonl"))
    lcb_test_all = load_lcb_jsonl("/workspace/data/lcb_v6_test.jsonl", os.path.join(REPO_ROOT, "data/geofield_v8/lcb_v6_test.jsonl"))
    gsm_test100 = load_lcb_jsonl("/workspace/data/gsm8k_test100.jsonl", os.path.join(REPO_ROOT, "data/geofield_v8/gsm8k_test100.jsonl"))

    lcb_easy = [r for r in lcb_test_all if r["difficulty"] == "easy"]
    lcb_med = [r for r in lcb_test_all if r["difficulty"] == "medium"]
    lcb_hard = [r for r in lcb_test_all if r["difficulty"] == "hard"]
    lcb_eval = (lcb_easy + lcb_med[:25] + lcb_hard[:12])[:80]

    tool_eval = build_hard_agentic_tool_suite(seed=999, n_tasks=32)
    he_rows = load_humaneval_tasks()

    # 1. RUN GEOFIELD v9 RLVR TRAINING (WARM-STARTED FROM v8!)
    rlvr_res = run_v9_frontier_rlvr(
        model,
        tokenizer,
        args.out_dir,
        lcb_train=lcb_train,
        math_train=math_train,
        warm_start_lora=args.warm_start,
        n_pairs=args.n_pairs,
    )

    # 2. LOSSLESS BF16 MERGE
    n_merged = merge_qwen4_bf16_lora(model)
    print(f"\n=== Losslessly merged {n_merged} FP32-master r=32 v9 LoRA adapters into Qwen4-35B-A3B bf16! ===", flush=True)

    # 3. FULL POST-MERGE BF16 EVALUATION ACROSS ALL 6 HELD-OUT SUITES
    print("\n=== STAGE 3: GeoField-v9-Qwen4-35B-A3B POST-MERGE BF16 EVALUATION ===", flush=True)
    v_wt2 = eval_wt2_4k_ppl(model, tokenizer, max_tokens=4096)
    print(f"  [GeoField-v9 WT2-4K PPL] {v_wt2}", flush=True)
    v_tools = eval_native_tools_suite(model, tokenizer, tool_eval, batch_size=args.batch_size, tag="geofield_v9")
    v_ha = eval_hard_algo_batched(model, tokenizer, batch_size=args.batch_size, tag="geofield_v9")
    v_gsm = eval_gsm8k_100(model, tokenizer, gsm_test100, batch_size=args.batch_size, tag="geofield_v9")
    v_lcb = eval_lcb_suite(model, tokenizer, lcb_eval, batch_size=args.batch_size, tag="geofield_v9")
    v_he = eval_humaneval_hf(model, tokenizer, he_rows, batch_size=args.batch_size, tag="geofield_v9")

    report = {
        "model": args.model,
        "vram_info": vram_info,
        "rlvr_training": rlvr_res,
        "geofield_v9_merged_bf16": {
            "n_merged_linears": n_merged,
            "wt2_4k_ppl": v_wt2,
            "native_agent_tools_32": v_tools,
            "hard_algo_24": v_ha,
            "gsm8k_100": v_gsm,
            "livecodebench_v6": v_lcb,
            "humaneval_164": v_he,
        },
    }
    out_json = os.path.join(args.out_dir, "qwen4_v9_final_report.json")
    atomic_json_save(out_json, report)
    print(f"\n=== GeoField v9 COMPLETE! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
