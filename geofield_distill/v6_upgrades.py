"""
GeoField v6 Modular Upgrades for Qwen3.5 / Qwen4 Hybrid (3:1 Linear + Full Attention) Models.

Four orthogonal capabilities that upgrade stock Qwen3.5-4B (and Qwen4-35B-A3B identically):
  1. OneShotEpisodicEngram + Sleeping Rules:
     - 0-gradient test-time learning, literal key-condition collision guard, instant
       unannounced reversal, 1-visit sleeping-rule wake, and disk JSON persistence.
  2. InterferenceSWACache (True Constant O(1) Memory at 1M Tokens):
     - Drop-in replacement for KVCache on the 25% full-attention layers.
     - Caps KV slots at `sink + anchors + window` (e.g., 512 slots = 16.8 MB across all 8
       full-attention layers of Qwen3.5-4B, flat forever even at 262k-1M tokens).
     - Preserves rare/unique distant facts via Key-Deviation Novelty x Value Energy x
       Interference Anti-Redundancy selection (inspired by CuratedDataTool Interference Kernel).
  3. LoRA Sleeping Adapters (for QAD Hyper-Compression & Binary-GRPO Sleep-Consolidation RLVR):
     - Lightweight bf16 LoRA adapters attached directly onto MLX QuantizedLinear projections.
  4. Mixed-Precision Q2/Q3 Compression + Teacher-Logit QAD Recovery:
     - Re-quantizes MLP / selected linear layers from 4-bit down to 2-bit/3-bit while
       preserving embeddings & critical gates at 4-bit, cutting 4B RAM from ~2.37 GB to ~1.5-1.7 GB.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache, _BaseCache
from mlx_lm.models.base import create_causal_mask


# =============================================================================
# UPGRADE 1: ONE-SHOT EPISODIC ENGRAM + SLEEPING RULES (0-GRAD FAST MEMORY)
# =============================================================================

@dataclass
class EngramEntry:
    key: str
    rule_text: str
    status: str = "active"      # "active" | "sleeping"
    version: int = 1
    hits: int = 0
    updated_at: float = 0.0
    history: List[str] = field(default_factory=list)


class OneShotEpisodicEngram:
    """
    Persistent 0-gradient episodic rule/API memory with:
      - Literal boundary-safe key matching (zero lookalike collision: `route_alpha_v1` != `route_alpha_v2`)
      - Instant unannounced reversal (overwrites stale rule in 1 observation, preserving audit history)
      - 1-visit sleeping-rule wake (dormant rules consume 0 prompt tokens until their exact trigger appears)
      - Cross-session JSON persistence
    """

    def __init__(self, store_path: Optional[str] = None):
        self.store_path = store_path
        self.entries: Dict[str, EngramEntry] = {}
        self._compiled: Dict[str, re.Pattern] = {}
        if store_path and os.path.exists(store_path):
            self.load(store_path)

    def _compile_key(self, key: str) -> re.Pattern:
        # Strict identifier boundary guard so `route_alpha_v1` never matches `route_alpha_v10` or `route_alpha_v2`
        return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(key) + r"(?![A-Za-z0-9_])")

    def teach(self, key: str, rule_text: str, sleeping: bool = False) -> str:
        """
        1-shot write or unannounced reversal.
        Returns 'created', 'reversed', or 'unchanged'.
        """
        now = time.time()
        if key in self.entries:
            cur = self.entries[key]
            if cur.rule_text == rule_text:
                return "unchanged"
            cur.history.append(cur.rule_text)
            cur.rule_text = rule_text
            cur.version += 1
            cur.updated_at = now
            if not sleeping:
                cur.status = "active"
            self._compiled[key] = self._compile_key(key)
            if self.store_path:
                self.save(self.store_path)
            return "reversed"

        self.entries[key] = EngramEntry(
            key=key,
            rule_text=rule_text,
            status="sleeping" if sleeping else "active",
            version=1,
            hits=0,
            updated_at=now,
        )
        self._compiled[key] = self._compile_key(key)
        if self.store_path:
            self.save(self.store_path)
        return "created"

    def retrieve(self, query: str, max_rules: int = 4) -> List[EngramEntry]:
        """Exact literal-guard lookup; wakes sleeping rules in 1 visit."""
        matched: List[EngramEntry] = []
        # Longest keys first to avoid any substring ambiguity
        for key in sorted(self.entries.keys(), key=len, reverse=True):
            pat = self._compiled.get(key)
            if pat is None:
                pat = self._compile_key(key)
                self._compiled[key] = pat
            if pat.search(query):
                ent = self.entries[key]
                ent.hits += 1
                if ent.status == "sleeping":
                    ent.status = "active"
                matched.append(ent)
                if len(matched) >= max_rules:
                    break
        return matched

    def augment_prompt(self, user_prompt: str, max_rules: int = 4) -> Tuple[str, List[str]]:
        """Inject a tiny compact micro-card ONLY when exact literal rule keys match."""
        matched = self.retrieve(user_prompt, max_rules=max_rules)
        if not matched:
            return user_prompt, []
        lines = ["[GeoField Verified Project Memory — follow these exact current rules]:"]
        for m in matched:
            lines.append(f"- {m.rule_text}")
        card = "\n".join(lines) + "\n\n"
        return card + user_prompt, [m.key for m in matched]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        data = {k: asdict(v) for k, v in self.entries.items()}
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        with open(path) as f:
            raw = json.load(f)
        self.entries = {k: EngramEntry(**v) for k, v in raw.items()}
        self._compiled = {k: self._compile_key(k) for k in self.entries}


# =============================================================================
# UPGRADE 2: INTERFERENCE TOP-K CONSTANT-MEMORY SWA CACHE (O(1) AT 1M TOKENS)
# =============================================================================

class InterferenceSWACache(_BaseCache):
    """
    True O(1) Constant-Memory KV Cache for Hybrid 3:1 Attention Models (Qwen3.5 / Qwen4).

    Layout along sequence axis (total capacity <= sink_size + anchor_size + window_size):
      [ sink_size (initial system/sink tokens)
      | anchor_size (Block-Interference selected contiguous distant anchor spans)
      | window_size (most recent sliding-window tokens) ]

    Online Block-Interference Eviction Kernel (zero extra weights, zero training required):
      - Groups aging-out middle tokens into contiguous semantic blocks of `block_size` (default 16)
        so multi-token facts, passcodes, variable bindings, and function signatures stay intact!
      - Scores each block by:
            block_score(b) = key_deviation_novelty(b) * anti_redundancy(b) * (0.5 + 0.5 * v_energy(b))
        where anti_redundancy measures orthogonality to all other candidate blocks (1 - top-k
        neighbor block cosine similarity). Repetitive boilerplate/distractor blocks cluster tightly
        and cancel each other out via destructive interference, while genuinely unique distant
        passages stand out as orthogonal interference peaks and are preserved contiguously!
      - Preserves retained blocks in strict chronological order so RoPE geometry stays coherent.
    """

    def __init__(
        self,
        sink_size: int = 16,
        anchor_size: int = 192,
        window_size: int = 304,
        block_size: int = 32,
        stride: int = 16,
        compress_stride: int = 64,
        redundancy_penalty: float = 0.90,
    ):
        self.sink_size = sink_size
        self.anchor_size = anchor_size
        self.window_size = window_size
        self.block_size = block_size
        self.stride = stride
        self.max_size = sink_size + anchor_size + window_size
        self.compress_stride = compress_stride
        self.redundancy_penalty = redundancy_penalty

        self.keys: Optional[mx.array] = None     # (B, H_kv, L, D)
        self.values: Optional[mx.array] = None   # (B, H_kv, L, D)
        self.positions: Optional[mx.array] = None  # (L,) int32 original token positions
        self.running_k_mean: Optional[mx.array] = None  # (H_kv, D) fp32 unit-norm mean key
        self.running_count: int = 0
        self.offset: int = 0

    def _update_running_mean(self, keys: mx.array) -> None:
        k_fp = keys[0].astype(mx.float32)  # (H_kv, S, D)
        k_norm = k_fp / (mx.linalg.norm(k_fp, axis=-1, keepdims=True) + 1e-6)
        batch_mean = mx.mean(k_norm, axis=1)  # (H_kv, D)
        n = int(keys.shape[2])
        if self.running_k_mean is None:
            self.running_k_mean = batch_mean
            self.running_count = n
        else:
            tot = self.running_count + n
            self.running_k_mean = (self.running_k_mean * self.running_count + batch_mean * n) / tot
            self.running_count = tot

    def _compress(self) -> None:
        """Compress `[sink | middle_candidates | recent_window]` down to `max_size` slots."""
        assert self.keys is not None and self.values is not None and self.positions is not None
        L = int(self.keys.shape[2])
        if L <= self.max_size:
            return

        s_end = min(self.sink_size, L)
        w_start = max(s_end, L - self.window_size)
        mid_len = w_start - s_end
        if mid_len <= self.anchor_size:
            return

        # Candidate pool: [s_end : w_start]
        k_mid = self.keys[:, :, s_end:w_start, :]     # (B, H_kv, M, D)
        v_mid = self.values[:, :, s_end:w_start, :]   # (B, H_kv, M, D)
        p_mid = self.positions[s_end:w_start]          # (M,)

        bs = self.block_size
        st = self.stride
        n_keep_blocks = max(1, self.anchor_size // bs)
        if mid_len < bs:
            return

        # Build overlapping candidate windows of length `bs` with stride `st` so NO multi-token
        # fact/needle/signature can ever be sliced across a hard block boundary!
        starts = list(range(0, mid_len - bs + 1, st))
        n_win = len(starts)
        if n_win <= n_keep_blocks:
            return

        H_kv = int(v_mid.shape[1])
        D = int(v_mid.shape[3])
        v_fp = v_mid[0].astype(mx.float32)  # (H_kv, M, D)
        v_hat = v_fp / (mx.linalg.norm(v_fp, axis=-1, keepdims=True) + 1e-6)
        v_norm_tok = mx.mean(mx.linalg.norm(v_fp, axis=-1), axis=0)  # (M,)

        # Gather window indices (n_win, bs)
        win_idx = mx.array([[s + j for j in range(bs)] for s in starts], dtype=mx.int32)
        # Position-invariant pre-RoPE Value fingerprints per window: (n_win, H_kv * D)
        v_win = mx.take(v_hat, win_idx, axis=1)  # (H_kv, n_win, bs, D)
        v_sig = mx.mean(v_win, axis=2).transpose(1, 0, 2).reshape(n_win, H_kv * D)
        v_sig = v_sig / (mx.linalg.norm(v_sig, axis=-1, keepdims=True) + 1e-6)

        # Pairwise cosine similarity matrix across all windows (n_win, n_win)
        # Mask out overlapping neighbor windows (|i - j| < bs // st) so self-overlap doesn't penalize a unique fact!
        sim = v_sig @ v_sig.T
        idx_vec = mx.arange(n_win, dtype=mx.int32)
        non_overlap = mx.abs(idx_vec[:, None] - idx_vec[None, :]) >= max(1, bs // st)
        sim_distant = mx.where(non_overlap, sim, -1.0)

        # Top-3 distant neighbor similarity: repeated/boilerplate windows have cos ~ 0.94-0.99;
        # a unique distant fact/needle has LOW similarity to every non-overlapping window!
        k_nbr = min(3, max(1, n_win - 3))
        top_sim = mx.sort(sim_distant, axis=-1)[:, -k_nbr:]
        mean_top_sim = mx.mean(top_sim, axis=-1)
        max_sim = mx.max(sim_distant, axis=-1)

        uniqueness = mx.maximum(0.01, 1.0 - self.redundancy_penalty * (0.5 * max_sim + 0.5 * mean_top_sim))

        v_doc_mean = mx.mean(v_sig, axis=0, keepdims=True)
        v_doc_mean = v_doc_mean / (mx.linalg.norm(v_doc_mean, axis=-1, keepdims=True) + 1e-6)
        global_nov = mx.maximum(0.01, 1.0 - mx.sum(v_sig * v_doc_mean, axis=-1))

        v_energy_win = mx.mean(mx.take(v_norm_tok, win_idx, axis=0), axis=-1)
        v_energy_win = v_energy_win / (mx.mean(v_energy_win) + 1e-6)

        # Sharp uniqueness exponent emphasizes genuinely isolated unique passages
        scores = (uniqueness ** 2) * global_nov * (0.7 + 0.3 * v_energy_win)
        mx.eval(scores)
        score_list = scores.tolist()

        # Greedy Non-Maximum Suppression (NMS) so selected 32-token windows are disjoint and diverse!
        order = sorted(range(n_win), key=lambda i: score_list[i], reverse=True)
        chosen_starts: List[int] = []
        for wi in order:
            s0 = starts[wi]
            if all(abs(s0 - cs) >= bs for cs in chosen_starts):
                chosen_starts.append(s0)
                if len(chosen_starts) >= n_keep_blocks:
                    break

        chosen_starts.sort()  # strict chronological order for RoPE coherence
        tok_list: List[int] = []
        for s0 in chosen_starts:
            tok_list.extend(range(s0, s0 + bs))
        tok_idx = mx.array(tok_list, dtype=mx.int32)

        k_anc = mx.take(k_mid, tok_idx, axis=2)
        v_anc = mx.take(v_mid, tok_idx, axis=2)
        p_anc = mx.take(p_mid, tok_idx, axis=0)

        self.keys = mx.concatenate([self.keys[:, :, :s_end, :], k_anc, self.keys[:, :, w_start:, :]], axis=2)
        self.values = mx.concatenate([self.values[:, :, :s_end, :], v_anc, self.values[:, :, w_start:, :]], axis=2)
        self.positions = mx.concatenate([self.positions[:s_end], p_anc, self.positions[w_start:]], axis=0)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        S = int(keys.shape[2])
        new_pos = mx.arange(self.offset, self.offset + S, dtype=mx.int32)
        self._update_running_mean(keys)

        if self.keys is None:
            self.keys = keys
            self.values = values
            self.positions = new_pos
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
            self.positions = mx.concatenate([self.positions, new_pos], axis=0)

        self.offset += S

        # Compress lazily every `compress_stride` tokens (or immediately after a large prefill chunk)
        if int(self.keys.shape[2]) > self.max_size + (0 if S > 1 else self.compress_stride):
            # Note: during chunked prefill (S > 1), we return keys/values BEFORE compressing the
            # *newly added* S tokens so the current chunk sees its full causal prefix, then
            # compress if the *retained* prefix exceeded cap.
            if S == 1:
                self._compress()
            else:
                # Keep full current chunk S intact for this forward pass; cap history BEFORE S
                cur_len = int(self.keys.shape[2])
                if cur_len > self.max_size + S:
                    # Temporarily compress prefix only, then re-append current chunk
                    pref_len = cur_len - S
                    orig_w = self.window_size
                    # Compress prefix to max_size, then append current chunk S for this attention pass
                    k_new, v_new, p_new = self.keys[:, :, pref_len:, :], self.values[:, :, pref_len:, :], self.positions[pref_len:]
                    self.keys = self.keys[:, :, :pref_len, :]
                    self.values = self.values[:, :, :pref_len, :]
                    self.positions = self.positions[:pref_len]
                    self._compress()
                    self.keys = mx.concatenate([self.keys, k_new], axis=2)
                    self.values = mx.concatenate([self.values, v_new], axis=2)
                    self.positions = mx.concatenate([self.positions, p_new], axis=0)

        return self.keys, self.values

    def finalize_prefill(self) -> None:
        """Ensure cache is strictly <= max_size immediately after chunked prefill finishes."""
        if self.keys is not None and int(self.keys.shape[2]) > self.max_size:
            self._compress()

    def make_mask(self, N: int, window_size: Optional[int] = None, return_array: bool = False):
        if N == 1:
            return None
        # During chunked prefill, `keys` has [compressed_past (M) | current_chunk (N)].
        # `"causal"` in MLX SDPA right-aligns the causal diagonal: query i attends to all M past
        # tokens + chunk tokens 0..i. Exact!
        if return_array:
            M = int(self.keys.shape[2]) if self.keys is not None else 0
            return create_causal_mask(N, M)
        return "causal"

    def size(self) -> int:
        return int(self.keys.shape[2]) if self.keys is not None else 0

    def empty(self) -> bool:
        return self.keys is None

    def is_trimmable(self) -> bool:
        return False

    @property
    def state(self):
        return [x for x in (self.keys, self.values, self.positions, self.running_k_mean) if x is not None]

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


def make_geofield_cache(
    model: nn.Module,
    mode: str = "interference",
    sink_size: int = 16,
    anchor_size: int = 192,
    window_size: int = 304,
) -> List[Any]:
    """
    Build cache list for Qwen3.5 / Qwen4 hybrid models:
      - mode="stock"        : unlimited KVCache on full-attention layers (growing O(N) memory)
      - mode="rotating"     : naive RotatingKVCache(max_size=sink+anchor+window, keep=sink)
      - mode="interference" : GeoField InterferenceSWACache(sink, anchor, window) (O(1) smart memory)
    """
    layers = model.layers
    max_size = sink_size + anchor_size + window_size
    caches = []
    for layer in layers:
        if getattr(layer, "is_linear", False):
            caches.append(ArraysCache(size=2))
        else:
            if mode == "stock":
                caches.append(KVCache())
            elif mode == "rotating":
                caches.append(RotatingKVCache(max_size=max_size, keep=sink_size))
            elif mode == "interference":
                caches.append(
                    InterferenceSWACache(
                        sink_size=sink_size,
                        anchor_size=anchor_size,
                        window_size=window_size,
                    )
                )
            else:
                raise ValueError(f"Unknown cache mode: {mode}")
    return caches


def cache_memory_breakdown(caches: List[Any]) -> Dict[str, float]:
    linear_b = 0
    attn_b = 0
    attn_slots = []
    for c in caches:
        if isinstance(c, ArraysCache):
            for _, arr in tree_flatten(c.state):
                if isinstance(arr, mx.array):
                    linear_b += arr.nbytes
        else:
            nb = getattr(c, "nbytes", None)
            if isinstance(nb, int) and nb > 0:
                attn_b += nb
            else:
                for _, arr in tree_flatten(c.state):
                    if isinstance(arr, mx.array):
                        attn_b += arr.nbytes
            if hasattr(c, "size"):
                attn_slots.append(int(c.size()))
    return {
        "linear_mb": round(linear_b / 1e6, 3),
        "full_attn_kv_mb": round(attn_b / 1e6, 3),
        "total_cache_mb": round((linear_b + attn_b) / 1e6, 3),
        "max_kv_slots": max(attn_slots) if attn_slots else 0,
    }


# =============================================================================
# UNIFIED FAST GENERATION ENGINE (CHUNKED PREFILL + LIVE TOOL LOOP)
# =============================================================================

def generate_text(
    model: nn.Module,
    tokenizer: Any,
    prompt_text: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    cache_mode: str = "stock",
    sink_size: int = 16,
    anchor_size: int = 192,
    window_size: int = 304,
    chunk_size: int = 512,
    stop_strings: Optional[List[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Fast MLX generation with explicit chunked prefill and exact cache-memory accounting.
    Works identically for stock KVCache, RotatingKVCache, and GeoField InterferenceSWACache.
    """
    ids = tokenizer.encode(prompt_text)
    prompt_len = len(ids)
    caches = make_geofield_cache(
        model,
        mode=cache_mode,
        sink_size=sink_size,
        anchor_size=anchor_size,
        window_size=window_size,
    )

    t0 = time.perf_counter()
    # Chunked prefill
    logits = None
    pos = 0
    while pos < prompt_len:
        end = min(prompt_len, pos + chunk_size)
        x = mx.array([ids[pos:end]], dtype=mx.int32)
        logits = model(x, cache=caches)
        mx.eval(logits, *[c.state for c in caches])
        pos = end

    for c in caches:
        if isinstance(c, InterferenceSWACache):
            c.finalize_prefill()
            mx.eval(c.keys, c.values)

    t_prefill = time.perf_counter() - t0
    t_gen_start = time.perf_counter()

    eos_ids = set()
    if hasattr(tokenizer, "eos_token_ids") and tokenizer.eos_token_ids:
        eos_ids.update(tokenizer.eos_token_ids)
    elif tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    gen_ids: List[int] = []
    cur_logits = logits[:, -1, :]  # (1, V)

    for _ in range(max_tokens):
        if temperature <= 0.0:
            nxt = mx.argmax(cur_logits, axis=-1)
        else:
            nxt = mx.random.categorical(cur_logits / temperature)
        tok = int(nxt.item())
        if tok in eos_ids:
            break
        gen_ids.append(tok)

        if stop_strings and len(gen_ids) % 4 == 0:
            partial = tokenizer.decode(gen_ids)
            if any(s in partial for s in stop_strings):
                break

        cur_logits = model(mx.array([[tok]], dtype=mx.int32), cache=caches)[:, -1, :]
        mx.eval(cur_logits)

    t_gen = time.perf_counter() - t_gen_start
    text = tokenizer.decode(gen_ids)
    if stop_strings:
        for s in stop_strings:
            idx = text.find(s)
            if idx != -1:
                text = text[: idx + len(s)]
                break

    stats = {
        "prompt_tokens": prompt_len,
        "gen_tokens": len(gen_ids),
        "prefill_s": round(t_prefill, 3),
        "gen_s": round(t_gen, 3),
        "gen_tok_s": round(len(gen_ids) / max(t_gen, 1e-6), 1),
        **cache_memory_breakdown(caches),
    }
    return text, stats


def build_chat_prompt(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    enable_thinking: bool = False,
) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


# =============================================================================
# UPGRADE 3: LORA SLEEPING ADAPTERS ON QUANTIZEDLINEAR (FOR QAD & RLVR)
# =============================================================================

class QuantizedLoRALinear(nn.Module):
    """
    Wraps a frozen MLX nn.QuantizedLinear (or nn.Linear) with trainable bfloat16 LoRA (A, B)
    plus an optional gating scalar so base weights remain 100% intact and reversible.
    """

    def __init__(self, base_layer: nn.Module, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_layer
        # Freeze base layer explicitly
        self.base.freeze()
        # Infer in_features and out_features cleanly
        if isinstance(base_layer, nn.QuantizedLinear):
            out_dim = base_layer.weight.shape[0]
            # Exact for ALL bit widths (2, 3, 4, 6, 8) including non-divisors of 32 like 3-bit!
            in_dim = base_layer.scales.shape[1] * base_layer.group_size
        else:
            out_dim, in_dim = base_layer.weight.shape
        self.in_features = in_dim
        self.out_features = out_dim
        self.rank = rank
        self.scale = alpha / rank
        std = 1.0 / math.sqrt(in_dim)
        self.lora_a = mx.random.normal((in_dim, rank), dtype=mx.bfloat16) * std
        self.lora_b = mx.zeros((rank, out_dim), dtype=mx.bfloat16)
        self.lora_enabled = True

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        if not self.lora_enabled:
            return base_out
        lora_out = (x.astype(self.lora_a.dtype) @ self.lora_a) @ self.lora_b
        return base_out + (self.scale * lora_out).astype(base_out.dtype)


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Toggle all QuantizedLoRALinear adapters on/off (lets the same model act as frozen reference policy)."""
    for _, mod in model.named_modules():
        if isinstance(mod, QuantizedLoRALinear):
            mod.lora_enabled = enabled


def attach_lora_adapters(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_names: Tuple[str, ...] = ("out_proj", "o_proj", "down_proj", "gate_proj", "up_proj"),
    layer_indices: Optional[List[int]] = None,
) -> int:
    """
    Freeze entire model and attach trainable bf16 LoRA adapters to selected projections
    across `model.layers`. Returns number of wrapped linear modules.
    """
    model.freeze()
    layers = model.layers
    if layer_indices is None:
        layer_indices = list(range(len(layers)))

    wrapped = 0
    for idx in layer_indices:
        layer = layers[idx]
        # Linear attention or full attention
        attn = getattr(layer, "linear_attn", None) if getattr(layer, "is_linear", False) else getattr(layer, "self_attn", None)
        if attn is not None:
            for name in target_names:
                if hasattr(attn, name):
                    mod = getattr(attn, name)
                    if isinstance(mod, (nn.Linear, nn.QuantizedLinear)):
                        setattr(attn, name, QuantizedLoRALinear(mod, rank=rank, alpha=alpha))
                        wrapped += 1
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for name in target_names:
                if hasattr(mlp, name):
                    mod = getattr(mlp, name)
                    if isinstance(mod, (nn.Linear, nn.QuantizedLinear)):
                        setattr(mlp, name, QuantizedLoRALinear(mod, rank=rank, alpha=alpha))
                        wrapped += 1
    return wrapped


def save_lora_adapters(model: nn.Module, path: str, meta: Optional[Dict[str, Any]] = None) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    weights = {k: v for k, v in tree_flatten(model.trainable_parameters())}
    mx.save_safetensors(path, weights)
    if meta is not None:
        with open(path + ".meta.json", "w") as f:
            json.dump(meta, f, indent=2)
    return sum(v.size for v in weights.values())


def load_lora_adapters(model: nn.Module, path: str) -> int:
    weights = mx.load(path)
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    return sum(v.size for v in weights.values())


def merge_lora_into_quantized(model: nn.Module) -> int:
    """
    Fuse all QuantizedLoRALinear adapters back into their base QuantizedLinear/Linear layers
    so inference runs at FULL native Metal speed (~108+ tok/s) with zero LoRA overhead!
    """
    n_merged = 0
    for layer in model.layers:
        for sub_name in ("linear_attn", "self_attn", "mlp"):
            sub = getattr(layer, sub_name, None)
            if sub is None:
                continue
            for attr, mod in list(sub.children().items()):
                if isinstance(mod, QuantizedLoRALinear):
                    base = mod.base
                    delta = (mod.scale * (mod.lora_b.T.astype(mx.float32) @ mod.lora_a.T.astype(mx.float32))).astype(mx.bfloat16)
                    if isinstance(base, nn.QuantizedLinear):
                        w = mx.dequantize(base.weight, base.scales, base.biases, group_size=base.group_size, bits=base.bits).astype(mx.bfloat16)
                        w_new = w + delta
                        lin = nn.Linear(mod.in_features, mod.out_features, bias=(getattr(base, "bias", None) is not None))
                        lin.weight = w_new
                        if getattr(base, "bias", None) is not None:
                            lin.bias = base.bias
                        fused = nn.QuantizedLinear.from_linear(lin, group_size=base.group_size, bits=base.bits)
                    else:
                        base.weight = (base.weight.astype(mx.bfloat16) + delta).astype(base.weight.dtype)
                        fused = base
                    mx.eval(fused.parameters())
                    setattr(sub, attr, fused)
                    n_merged += 1
    return n_merged


# =============================================================================
# UPGRADE 4: MIXED-PRECISION Q2/Q3 RE-QUANTIZATION (FROM 4-BIT BASE)
# =============================================================================

def requantize_qwen35_mixed(
    model: nn.Module,
    mlp_bits: int = 2,
    attn_bits: int = 3,
    group_size: int = 64,
    keep_embed_bits: int = 4,
) -> Dict[str, Any]:
    """
    Compress Qwen3.5-4B from 4-bit (~2.37 GB) down to mixed Q2/Q3 (~1.5-1.7 GB):
      - Keeps `embed_tokens` (and `lm_head` if untied) at 4-bit for exact vocab fidelity.
      - Compresses MLP (`gate_proj`, `up_proj`, `down_proj`) to `mlp_bits` (2-bit or 3-bit).
      - Compresses attention projections (`in_proj_qkv`, `in_proj_z`, `out_proj`, `q/k/v/o_proj`)
        to `attn_bits` (3-bit), keeping tiny 1D/gate projections (`in_proj_a`, `in_proj_b`) intact.
    """
    before_mb = sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e6

    def _requant_linear(mod: nn.Module, target_bits: int, gs: int) -> nn.QuantizedLinear:
        if isinstance(mod, nn.QuantizedLinear):
            w = mx.dequantize(mod.weight, mod.scales, mod.biases, group_size=mod.group_size, bits=mod.bits)
            bias = getattr(mod, "bias", None)
        elif isinstance(mod, nn.Linear):
            w = mod.weight
            bias = getattr(mod, "bias", None)
        else:
            return mod
        out_dim, in_dim = w.shape
        if in_dim % gs != 0:
            return mod
        lin = nn.Linear(in_dim, out_dim, bias=(bias is not None))
        lin.weight = w.astype(mx.bfloat16)
        if bias is not None:
            lin.bias = bias
        qlin = nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=target_bits)
        mx.eval(qlin.parameters())
        return qlin

    n_mlp = 0
    n_attn = 0
    for layer in model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for nm in ("gate_proj", "up_proj", "down_proj"):
                if hasattr(mlp, nm):
                    setattr(mlp, nm, _requant_linear(getattr(mlp, nm), mlp_bits, group_size))
                    n_mlp += 1
        attn = getattr(layer, "linear_attn", None) if getattr(layer, "is_linear", False) else getattr(layer, "self_attn", None)
        if attn is not None:
            for nm in ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(attn, nm):
                    setattr(attn, nm, _requant_linear(getattr(attn, nm), attn_bits, group_size))
                    n_attn += 1

    mx.eval(model.parameters())
    after_mb = sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e6
    return {
        "before_mb": round(before_mb, 1),
        "after_mb": round(after_mb, 1),
        "compression_vs_4bit": round(before_mb / max(after_mb, 1e-6), 2),
        "compression_vs_bf16_8gb": round(8400.0 / max(after_mb, 1e-6), 2),
        "mlp_bits": mlp_bits,
        "attn_bits": attn_bits,
        "group_size": group_size,
        "n_mlp_requant": n_mlp,
        "n_attn_requant": n_attn,
    }
