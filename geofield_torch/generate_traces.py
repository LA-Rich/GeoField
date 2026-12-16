"""Cloud API & Open-Dataset Reasoning-Trace Collector for GeoField-Torch Distillation.

Supports TWO clean modes (combinable into the same JSONL file!):

1. Cloud Frontier Teacher Mode (Kimi K3.1 Pro / Qwen4-35B-A3B / DeepSeek-R1 / OpenRouter):
   Calls any OpenAI-compatible Chat Completions endpoint concurrently with automatic retries,
   extracts `reasoning_content` (or `<think>...</think>` tags), verifies math answers & Python
   syntax (ast.parse) so only clean, verified traces enter your dataset, and resumes safely!

   Examples:
     # Moonshot Kimi K3.1 Pro API:
     export OPENAI_API_KEY="sk-..."
     python3 -m geofield_torch.generate_traces \
       --base-url https://api.moonshot.ai/v1 --model kimi-k3.1-pro \
       --source gsm8k,mbpp,smoltalk --max-prompts 25000 --concurrency 24 \
       --out data/geofield_torch/traces_kimi.jsonl

     # OpenRouter (Kimi K3.1 Pro or Qwen4):
     python3 -m geofield_torch.generate_traces \
       --base-url https://openrouter.ai/api/v1 --model moonshotai/kimi-k3.1-pro \
       --source gsm8k,mbpp,smoltalk --max-prompts 25000 --concurrency 24 \
       --out data/geofield_torch/traces_kimi.jsonl

2. Zero-Cost Open-Dataset Bootstrap Mode (--bootstrap-hf):
   Pulls open-licensed verified reasoning & chat/coding traces directly from HuggingFace
   (`open-thoughts/OpenThoughts-114k` + `HuggingFaceTB/smoltalk`) into the exact same JSONL
   schema so you can run a $0 reasoning distill or mix it with cloud API traces!
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


def _extract_python_blocks(text: str) -> list[str]:
    return re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)


def _python_blocks_valid(text: str) -> bool:
    blocks = _extract_python_blocks(text)
    if not blocks:
        return True
    for code in blocks:
        try:
            ast.parse(code)
        except SyntaxError:
            return False
    return True


def _extract_last_number(text: str) -> str | None:
    # Prefer \boxed{...} if present, else last numeric token
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", boxed[-1])
        if nums:
            return nums[-1].replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _verify_math(answer: str, gold: str) -> bool:
    pred = _extract_last_number(answer)
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold.replace(",", ""))) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def _split_think_tags(content: str, reasoning_field: str = "") -> tuple[str, str]:
    """Return (thinking, final_answer) cleanly from either API reasoning_content or <think> tags."""
    if reasoning_field and reasoning_field.strip():
        ans = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return reasoning_field.strip(), ans
    m = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", content.strip()


def load_prompt_pool(sources: list[str], max_prompts: int, custom_jsonl: str = "") -> list[dict]:
    from datasets import load_dataset

    prompts: list[dict] = []
    per_src = max(1, max_prompts // max(1, len(sources)))

    if custom_jsonl:
        with Path(custom_jsonl).open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if len(prompts) >= max_prompts:
                    break
                obj = json.loads(line)
                p_txt = obj.get("prompt") or obj.get("question") or ""
                if p_txt:
                    prompts.append({"id": f"custom_{i}", "source": "custom", "prompt": p_txt, "gold": obj.get("gold", "")})
        return prompts

    for src in sources:
        src = src.strip().lower()
        if src == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main", split="train")
            for i, r in enumerate(ds):
                if i >= per_src:
                    break
                gold = r["answer"].split("####")[-1].strip()
                prompts.append({
                    "id": f"gsm8k_{i}",
                    "source": "gsm8k",
                    "prompt": r["question"].strip() + "\nSolve step by step and put your final numerical answer at the end.",
                    "gold": gold,
                })
        elif src == "mbpp":
            ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
            for i, r in enumerate(ds):
                if i >= per_src:
                    break
                prompts.append({
                    "id": f"mbpp_{i}",
                    "source": "mbpp",
                    "prompt": f"Write a clean, well-tested Python solution for the following task:\n{r['prompt'].strip()}",
                    "gold": "",
                })
        elif src == "smoltalk":
            ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
            cnt = 0
            for i, r in enumerate(ds):
                if cnt >= per_src:
                    break
                msgs = r.get("messages") or []
                u = next((m["content"] for m in msgs if m.get("role") == "user" and len(m.get("content", "")) > 20), "")
                if u:
                    prompts.append({"id": f"smol_{i}", "source": "smoltalk", "prompt": u.strip(), "gold": ""})
                    cnt += 1
        else:
            raise ValueError(f"Unknown prompt source: {src} (supported: gsm8k, mbpp, smoltalk)")

    return prompts[:max_prompts]


def call_openai_compat(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int, temp: float) -> tuple[str, str, int, int]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert reasoning assistant. Think carefully step-by-step before giving a clear, concise final answer."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temp,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(4):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]["message"]
            content = choice.get("content") or ""
            reasoning = choice.get("reasoning_content") or choice.get("reasoning") or ""
            thinking, answer = _split_think_tags(content, reasoning)
            usage = body.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))
            return thinking, answer, in_tok, out_tok
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError) as e:
            if attempt == 3:
                raise RuntimeError(f"API call failed after 4 tries: {e}") from e
            time.sleep(2.0 * (2 ** attempt))
    raise RuntimeError("unreachable")


def bootstrap_from_hf(out_path: Path, max_reasoning: int = 40_000, max_chat: int = 40_000):
    """Zero-cost open-dataset trace builder (OpenThoughts + SmolTalk) in identical JSONL schema."""
    from datasets import load_dataset

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        if max_reasoning > 0:
            print(f"Pulling up to {max_reasoning:,} verified reasoning traces from open-thoughts/OpenThoughts-114k...", flush=True)
            try:
                ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
                cnt = 0
                for i, row in enumerate(ds):
                    if cnt >= max_reasoning:
                        break
                    convs = row.get("conversations") or []
                    if len(convs) < 2:
                        continue
                    user_msg = (convs[0].get("value") or "").strip()
                    asst_raw = (convs[1].get("value") or "").strip()
                    # OpenThoughts uses <|begin_of_thought|>...<|end_of_thought|> or <think>...</think>
                    asst_raw = asst_raw.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
                    asst_raw = asst_raw.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
                    thinking, answer = _split_think_tags(asst_raw)
                    if not user_msg or not answer or not _python_blocks_valid(answer):
                        continue
                    rec = {"id": f"ot_{i}", "source": "openthoughts", "prompt": user_msg, "thinking": thinking, "answer": answer}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cnt += 1
                    written += 1
                print(f"  Added {cnt:,} OpenThoughts reasoning traces ({time.time() - t0:.1f}s)", flush=True)
            except Exception as e:
                print(f"  Warning: OpenThoughts unavailable ({e}); continuing with SmolTalk...", flush=True)

        if max_chat > 0:
            print(f"Pulling up to {max_chat:,} chat/coding examples from HuggingFaceTB/smoltalk...", flush=True)
            ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
            cnt = 0
            for i, row in enumerate(ds):
                if cnt >= max_chat:
                    break
                msgs = row.get("messages") or []
                if len(msgs) < 2:
                    continue
                u = next((m["content"].strip() for m in msgs if m.get("role") == "user"), "")
                a = next((m["content"].strip() for m in msgs if m.get("role") == "assistant"), "")
                if not u or not a or not _python_blocks_valid(a):
                    continue
                rec = {"id": f"smoltalk_{i}", "source": "smoltalk", "prompt": u, "thinking": "", "answer": a}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt += 1
                written += 1
            print(f"  Added {cnt:,} SmolTalk examples ({time.time() - t0:.1f}s)", flush=True)

    print(f"Bootstrap complete! Wrote {written:,} verified traces to {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Output JSONL file (resumable)")
    p.add_argument("--bootstrap-hf", action="store_true", help="Zero-cost mode: pull open HuggingFace reasoning + chat traces")
    p.add_argument("--max-reasoning", type=int, default=40000)
    p.add_argument("--max-chat", type=int, default=40000)
    p.add_argument("--base-url", default="https://api.moonshot.ai/v1")
    p.add_argument("--model", default="kimi-k3.1-pro")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--source", default="gsm8k,mbpp,smoltalk")
    p.add_argument("--custom-jsonl", default="")
    p.add_argument("--max-prompts", type=int, default=10000)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--concurrency", type=int, default=16)
    args = p.parse_args()

    out_path = Path(args.out)
    if args.bootstrap_hf:
        bootstrap_from_hf(out_path, max_reasoning=args.max_reasoning, max_chat=args.max_chat)
        os._exit(0)

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Set environment variable {args.api_key_env} before running cloud API trace generation (or pass --bootstrap-hf for $0 open traces).")

    done_ids: set[str] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass
    print(f"Loaded {len(done_ids):,} already-collected trace IDs from {out_path}", flush=True)

    prompts = load_prompt_pool(args.source.split(","), args.max_prompts, args.custom_jsonl)
    todo = [item for item in prompts if item["id"] not in done_ids]
    print(f"Collecting {len(todo):,} traces from {args.model} ({args.base_url}, concurrency={args.concurrency})...", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = rejected = failed = 0
    tot_in = tot_out = 0
    t0 = time.time()

    def _worker(item: dict):
        thinking, answer, in_t, out_t = call_openai_compat(args.base_url, api_key, args.model, item["prompt"], args.max_tokens, args.temp)
        ok = bool(answer) and _python_blocks_valid(answer)
        if ok and item.get("gold"):
            ok = _verify_math(answer, item["gold"])
        return item, thinking, answer, in_t, out_t, ok

    with out_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(_worker, item) for item in todo]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                item, thinking, answer, in_t, out_t, ok = fut.result()
                tot_in += in_t
                tot_out += out_t
                if ok:
                    rec = {
                        "id": item["id"],
                        "source": item["source"],
                        "teacher": args.model,
                        "prompt": item["prompt"],
                        "thinking": thinking,
                        "answer": answer,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    kept += 1
                else:
                    rejected += 1
            except Exception as e:
                failed += 1
                if failed <= 5:
                    print(f"  [warn] request failed: {e}", flush=True)
            if idx % 100 == 0 or idx == len(todo):
                dt = time.time() - t0
                print(
                    f"  [{idx}/{len(todo)}] kept={kept} rejected={rejected} failed={failed} | "
                    f"in={tot_in / 1e6:.2f}M out={tot_out / 1e6:.2f}M toks ({dt:.0f}s)",
                    flush=True,
                )

    os._exit(0)


if __name__ == "__main__":
    main()
