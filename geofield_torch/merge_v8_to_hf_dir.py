"""
Surgical Lossless BF16 Merger: merges `qwen4_v8_rlvr_lora.pt` (160 LoRA pairs) directly into a
Qwen/Qwen4-35B-A3B HF directory for upstream `llama.cpp` GGUF conversion (`convert_hf_to_gguf.py`).

Unmodified shards (20B PLE N-gram tables, Vision Tower, MTP head, etc.) are symlinked with zero copy;
only shards containing the 160 merged attention/shared_expert weights are rewritten cleanly!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Dict, List

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="/workspace/hf_cache")
    ap.add_argument("--lora-path", default="/workspace/geofield_qwen4_v8/qwen4_v8_rlvr_lora.pt")
    ap.add_argument("--out-dir", default="/tmp/qwen4_v8_merged_hf")
    args = ap.parse_args()

    t0 = time.time()
    snap_root = os.path.join(args.cache_dir, "models--Qwen--Qwen4-35B-A3B", "snapshots")
    snap_dir = os.path.join(snap_root, sorted(os.listdir(snap_root))[-1])
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load index & LoRA state dict
    idx_path = os.path.join(snap_dir, "model.safetensors.index.json")
    idx = json.load(open(idx_path))
    wm: Dict[str, str] = idx["weight_map"]

    ckpt = torch.load(args.lora_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    meta = ckpt.get("meta", {"r": 32, "alpha": 64.0})
    scale = float(meta.get("alpha", 64.0)) / float(meta.get("r", 32))

    # 2. Map every LoRA prefix -> exact HF safetensors weight key
    prefixes = sorted({k[: -len(".lora_a")] for k in sd if k.endswith(".lora_a")})
    shard_to_merges: Dict[str, List[tuple]] = defaultdict(list)
    for pref in prefixes:
        wkey = pref.replace("model.layers.", "model.language_model.layers.", 1) + ".weight"
        if wkey not in wm:
            alt = pref + ".weight"
            if alt in wm:
                wkey = alt
            else:
                raise KeyError(f"Weight key not found for LoRA prefix {pref!r} (tried {wkey!r})")
        shard_to_merges[wm[wkey]].append((wkey, pref))

    total_targets = sum(len(v) for v in shard_to_merges.values())
    print(f"Mapped {total_targets} LoRA targets across {len(shard_to_merges)}/{len(set(wm.values()))} safetensors shards (scale={scale})", flush=True)
    assert total_targets == 160, f"Expected 160 LoRA targets, got {total_targets}"

    # 3. Symlink all non-safetensors metadata/config/tokenizer files & unmodified shards; rewrite ONLY modified shards!
    all_shards = sorted(set(wm.values()))
    for fn in sorted(os.listdir(snap_dir)):
        src = os.path.join(snap_dir, fn)
        dst = os.path.join(args.out_dir, fn)
        if os.path.lexists(dst):
            os.unlink(dst)
        if fn in shard_to_merges:
            continue
        os.symlink(os.path.realpath(src), dst)

    merged_count = 0
    max_delta = 0.0
    for sf in sorted(shard_to_merges.keys()):
        src_p = os.path.realpath(os.path.join(snap_dir, sf))
        dst_p = os.path.join(args.out_dir, sf)
        tensors = load_file(src_p, device="cpu")
        for wkey, pref in shard_to_merges[sf]:
            w = tensors[wkey]
            la = sd[f"{pref}.lora_a"].float()
            lb = sd[f"{pref}.lora_b"].float()
            delta = (lb @ la) * scale
            max_delta = max(max_delta, float(delta.abs().max().item()))
            tensors[wkey] = (w.float() + delta).to(w.dtype).contiguous()
            merged_count += 1
        save_file(tensors, dst_p)
        del tensors
        print(f"  Merged shard {sf} ({len(shard_to_merges[sf])} tensors updated)", flush=True)

    assert merged_count == 160, f"Merged {merged_count} != 160"
    print(f"SUCCESS: Merged {merged_count}/160 GeoField-v8 RLVR tensors into {args.out_dir} in {time.time()-t0:.1f}s (max|delta|={max_delta:.5f})", flush=True)


if __name__ == "__main__":
    main()
