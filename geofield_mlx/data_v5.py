"""Multi-Field + Coding + Tool-Use Curriculum Builder for GeoField v5.

Creates a compact, high-density, execution-verified multi-domain training mix on local SSD
(`data/geofield_v5/`):
  - Pretraining shards (already tokenized with GeoField 32k SentencePiece):
      * FineWeb-Edu (broad STEM/world knowledge)
      * Cosmopedia-v2 (textbooks across science, medicine, economics, history, law)
      * Python-Edu (clean educational Python code)
      * NEW `train_code_tools.bin` (high-density verified coding solutions, multi-turn
        `<tool_call>`/`<tool_response>` agent trajectories, error-recovery traces,
        arithmetic/algebra/logic derivations, and real Python stdlib patterns!)
  - Multi-Field Coding & Tool-Use SFT (`sft_v5_code_tools.jsonl`):
      * Blends SmolTalk multi-turn conversations + verified Python coding problems +
        verified multi-step tool-calling trajectories + STEM/math reasoning!
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import sentencepiece as sp

from .rlvr_sandbox import (
    TOOL_SCHEMAS,
    build_coding_benchmark,
    build_procedural_coding_tasks,
    execute_mock_tool,
    generate_tool_tasks,
)

ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = Path(__file__).resolve().parent / "tokenizer.model"
OUT_DIR = ROOT / "data" / "geofield_v5"


def _make_verified_code_variants(rng: random.Random, n: int = 2400) -> list[dict]:
    """Generate diverse verified pure-Python coding conversations (seed=42 train split only)."""
    items = []
    # 1. Procedural Python coding tasks (seed=42; held-out eval uses seed=999!)
    proc_tasks = build_procedural_coding_tasks(n=n, seed=42)
    for p in proc_tasks:
        items.append({
            "domain": "code",
            "messages": [
                {"role": "user", "content": p.prompt},
                {"role": "assistant", "content": f"```python\n{p.reference_solution}\n```"},
            ],
        })

    # 2. First 8 core algorithmic problems (leaving problems 8..15 unseen for RLVR & eval!)
    train_algos = build_coding_benchmark()[:8]
    for _ in range(40):
        for p in train_algos:
            items.append({
                "domain": "code",
                "messages": [
                    {"role": "user", "content": p.prompt},
                    {"role": "assistant", "content": f"```python\n{p.reference_solution}\n```"},
                ],
            })
    return items


def _make_live_tool_convos(rng: random.Random, n: int = 2500) -> list[dict]:
    """Generate authentic 2-turn tool-use trajectories with explicit masked `tool` role."""
    tool_tasks = generate_tool_tasks(n=n, seed=42)  # held-out eval uses seed=999!
    items = []
    for t in tool_tasks:
        # Split gold_trace into: assistant tool_call -> masked tool_response -> assistant final answer
        parts = t.gold_trace.split("\n<tool_response>", 1)
        call_str = parts[0].strip()
        rest = parts[1].split("</tool_response>\n", 1)
        resp_str = rest[0].strip()
        final_str = rest[1].strip()
        items.append({
            "domain": "tool",
            "messages": [
                {"role": "user", "content": t.user_prompt},
                {"role": "assistant", "content": call_str},
                {"role": "tool", "content": resp_str},
                {"role": "assistant", "content": final_str},
            ],
        })

    # Add 300 multi-turn tool error-recovery traces (bad path -> error -> retry src/path -> answer)
    for _ in range(300):
        bad_p = rng.choice(["config.py", "auth.py", "pricing.py"])
        good_p = f"src/{bad_p}"
        _, err_out = execute_mock_tool("read_file", {"path": bad_p})
        _, ok_out = execute_mock_tool("read_file", {"path": good_p})
        tc1 = json.dumps({"name": "read_file", "arguments": {"path": bad_p}})
        tc2 = json.dumps({"name": "read_file", "arguments": {"path": good_p}})
        items.append({
            "domain": "tool",
            "messages": [
                {"role": "user", "content": f"Read the file `{bad_p}` (check `src/` if missing) and show its contents."},
                {"role": "assistant", "content": f"<tool_call>{tc1}</tool_call>"},
                {"role": "tool", "content": err_out},
                {"role": "assistant", "content": f"Trying `src/{bad_p}`:\n<tool_call>{tc2}</tool_call>"},
                {"role": "tool", "content": ok_out},
                {"role": "assistant", "content": f"Contents of `{good_p}`:\n{ok_out}"},
            ],
        })
    return items


def _make_stem_math_convos(rng: random.Random, n: int = 800) -> list[dict]:
    """Compact step-by-step physics & algebra derivations for multi-field general pool."""
    items = []
    for i in range(n):
        if i % 2 == 0:
            spd = rng.randint(20, 120)
            hrs = rng.choice([1.5, 2.0, 2.5, 3.0, 3.5, 4.5])
            dist = spd * hrs
            d_str = str(int(dist)) if dist == int(dist) else f"{dist:.1f}"
            items.append({
                "domain": "general",
                "messages": [
                    {"role": "user", "content": f"A vehicle travels at {spd} mph for {hrs} hours. How far does it travel?"},
                    {"role": "assistant", "content": f"Distance = speed * time = {spd} * {hrs} = {d_str} miles."},
                ],
            })
        else:
            x = rng.randint(4, 40)
            d = rng.randint(3, 25)
            m = rng.randint(2, 8)
            y = x + d
            z = y * m
            items.append({
                "domain": "general",
                "messages": [
                    {"role": "user", "content": f"Solve step by step: x = {x}, y = x + {d}, z = y * {m}. What is z?"},
                    {"role": "assistant", "content": f"Step 1: y = {x} + {d} = {y}.\nStep 2: z = {y} * {m} = {z}.\nAnswer: {z}"},
                ],
            })
    return items


def build_v5_datasets(seed: int = 42) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = sp.SentencePieceProcessor(model_file=str(TOK_PATH))
    rng = random.Random(seed)

    # 1. Generate clean domain-tagged verified coding, live 2-turn tool, & STEM conversations
    code_convos = _make_verified_code_variants(rng, n=2400)
    tool_convos = _make_live_tool_convos(rng, n=2500)
    stem_convos = _make_stem_math_convos(rng, n=800)

    # 2. Blend with existing SmolTalk general multi-field conversations
    smol_path = ROOT / "data" / "geofield_mlx_v3" / "sft_smoltalk.jsonl"
    smol_convos = []
    if smol_path.exists():
        with smol_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if obj.get("messages") and len(obj["messages"]) >= 2:
                        obj["domain"] = "general"
                        smol_convos.append(obj)
                except Exception:
                    continue
        rng.shuffle(smol_convos)
        smol_convos = smol_convos[:14000]

    all_sft = smol_convos + stem_convos + code_convos + tool_convos
    rng.shuffle(all_sft)

    sft_out = OUT_DIR / "sft_v5_code_tools.jsonl"
    with sft_out.open("w", encoding="utf-8") as f:
        for obj in all_sft:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # 3. Tokenize code + tool + STEM trajectories into a pretraining shard (`train_code_tools.bin`)
    bos, eos = tok.bos_id(), tok.eos_id()
    tok_buf = []
    for obj in (code_convos + tool_convos + stem_convos):
        ids = [bos]
        for m in obj["messages"]:
            role = m["role"]
            txt = (m.get("content") or "").strip()
            if role == "user":
                ids.extend(tok.encode(f"User: {txt}\nAssistant:"))
            elif role == "tool":
                ids.extend(tok.encode(f"\n<tool_response>{txt}</tool_response>\n"))
            else:
                ids.extend(tok.encode(txt))
        ids.append(eos)
        tok_buf.extend(ids)
    arr = np.array(tok_buf, dtype=np.uint16)
    bin_out = OUT_DIR / "train_code_tools.bin"
    arr.tofile(bin_out)

    meta = {
        "sft_total": len(all_sft),
        "sft_general": len(smol_convos) + len(stem_convos),
        "sft_code": len(code_convos),
        "sft_tool_use": len(tool_convos),
        "code_tools_tokens": int(len(arr)),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Built GeoField v5 Multi-Field + Coding + Tool-Use dataset: {meta}")
    return meta


if __name__ == "__main__":
    build_v5_datasets()
