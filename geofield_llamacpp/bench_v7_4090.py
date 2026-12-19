"""
Live 24 GB NVIDIA RTX 4090 Benchmark for GeoField v7 Two-Tier O(1) 1M-Context KV Cache
+ 40 KB Confidence-Gated Continual Memory inside native C++/CUDA llama.cpp.

Proves head-to-head against Stock llama.cpp on LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v8-GGUF:
  Part A: 24 GB RTX 4090 Context VRAM Wall (Stock 128K/256K/1M vs GeoField v7 1M All-in-One)
  Part B: Non-Repetitive WikiText-2 RULER-MK16 (16K / 32K / 64K / 128K / 256K) + live MTP tok/s
  Part C: Live 4-Round 40 KB Continual Memory Gauntlet (64 queries: 32 std + 16 reversals + 16 distractors)
"""

import json
import os
import random
import subprocess
import time
import requests
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

BIN = "/root/llama.cpp/build/bin/llama-server"
Q4  = "/root/models/GeoField-Qwen4-35B-A3B-v8-Q4_K_M-00001-of-00003.gguf"
MM  = "/root/models/mmproj-GeoField-Qwen4-35B-A3B-v8-Q8_0.gguf"
MTP = "/root/models/mtp-GeoField-Qwen4-35B-A3B-v8-Q4_0.gguf"
PORT = 8093
URL = f"http://127.0.0.1:{PORT}"


def gpu_vram():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    u, t = [int(x.strip()) for x in out.split(",")]
    return u, round(u / 1024.0, 2), round(t / 1024.0, 2)


def start_server(args, log_path, timeout_s=120):
    cmd = [BIN, "--host", "127.0.0.1", "--port", str(PORT)] + args
    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            logf.close()
            lines = open(log_path).read().splitlines()
            tail = lines[-1] if lines else ""
            return None, None, f"exit={proc.returncode}: {tail}"
        try:
            r = requests.get(f"{URL}/health", timeout=2)
            if r.status_code == 200:
                return proc, logf, "OK"
        except Exception:
            pass
        time.sleep(1.0)
    proc.kill()
    logf.close()
    return None, None, "health_timeout"


def stop_server(proc, logf):
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    if logf:
        logf.close()
    time.sleep(2.0)


def main():
    os.makedirs("/root/bench", exist_ok=True)
    results = {
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
        ).strip(),
        "model": "LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v8-GGUF (Q4_K_M + Vision + MTP-Q4_0)",
        "vram_wall": {},
        "ruler_mk16": {},
        "continual_memory_64": {},
    }

    # --- PART A: 24 GB RTX 4090 Context VRAM Wall ---
    print("=== PART A: 24 GB RTX 4090 Context VRAM Wall ===", flush=True)
    wall_tests = [
        ("stock_128k_all_in_one",     ["-m", Q4, "--mmproj", MM, "-md", MTP, "-ngl", "99", "-ngld", "99", "-c", "131072",  "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--lazy-mode", "auto", "-np", "1"]),
        ("stock_256k_all_in_one",     ["-m", Q4, "--mmproj", MM, "-md", MTP, "-ngl", "99", "-ngld", "99", "-c", "262144",  "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--lazy-mode", "auto", "-np", "1"]),
        ("stock_1m_all_in_one",       ["-m", Q4, "--mmproj", MM, "-md", MTP, "-ngl", "99", "-ngld", "99", "-c", "1048576", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--lazy-mode", "auto", "-np", "1"]),
        ("geofield_v7_1m_all_in_one", ["-m", Q4, "--mmproj", MM, "-md", MTP, "-ngl", "99", "-ngld", "99", "-c", "1048576", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--lazy-mode", "auto", "-np", "1", "--geofield-v7", "1536"]),
    ]

    for name, args in wall_tests:
        log_path = f"/root/bench/{name}.log"
        proc, logf, status = start_server(args, log_path, timeout_s=90)
        if proc is not None:
            try:
                r = requests.post(
                    f"{URL}/v1/chat/completions",
                    json={
                        "model": "m",
                        "messages": [{"role": "user", "content": "Write a 3-line Python factorial function."}],
                        "temperature": 0.0,
                        "max_tokens": 64,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=60,
                )
                r.raise_for_status()
                d = r.json()
                _, u_gb, t_gb = gpu_vram()
                tok_s = round(float(d["timings"]["predicted_per_second"]), 2)
                results["vram_wall"][name] = {"status": "PASS", "vram_gb": u_gb, "vram_total_gb": t_gb, "tok_s": tok_s}
                print(f"  {name}: PASS | VRAM {u_gb}/{t_gb} GB | {tok_s} tok/s", flush=True)
            except Exception as e:
                results["vram_wall"][name] = {"status": "FAIL_INFER", "error": str(e)}
                print(f"  {name}: FAIL_INFER | {e}", flush=True)
            finally:
                stop_server(proc, logf)
        else:
            log_txt = open(log_path).read()
            oom = (
                "out of memory" in log_txt.lower()
                or "cudamalloc" in log_txt.lower()
                or "failed to allocate" in log_txt.lower()
            )
            results["vram_wall"][name] = {"status": "OOM" if oom else "FAIL", "detail": status}
            print(f"  {name}: {'OOM' if oom else 'FAIL'} | {status}", flush=True)

    # --- PART B: Non-Repetitive WikiText-2 RULER-MK16 (16K / 32K / 64K / 128K / 256K) ---
    print("=== PART B: Non-Repetitive WikiText-2 RULER-MK16 (16K / 32K / 64K / 128K / 256K) ===", flush=True)
    wt_pq = hf_hub_download(
        repo_id="Salesforce/wikitext",
        filename="wikitext-2-raw-v1/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    tbl = pq.read_table(wt_pq)
    paras = [t.strip() for t in tbl["text"].to_pylist() if t and len(t.strip()) > 120]
    rng = random.Random(42)
    rng.shuffle(paras)
    corpus_words = " ".join(paras).split()
    print(f"Loaded non-repetitive WikiText-2 train corpus: {len(corpus_words)} words", flush=True)

    mem_file = "/root/bench/geofield_continual.json"
    if os.path.exists(mem_file):
        os.remove(mem_file)

    proc, logf, status = start_server(
        [
            "-m", Q4, "--mmproj", MM, "-md", MTP,
            "-ngl", "99", "-ngld", "99",
            "-c", "1048576", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--lazy-mode", "auto", "-np", "1", "--cache-ram", "0",
            "--geofield-v7", "1536",
            "--geofield-memory", mem_file,
        ],
        "/root/bench/v7_main.log",
        timeout_s=120,
    )
    assert proc is not None, f"Failed to start GeoField v7 main server: {status}"

    try:
        cities = [
            "Valoria", "Kestrel", "Brampton", "Oakhaven", "Solstice", "Drakemoor", "Cinderfall", "Marigold",
            "Thornwick", "Aurelia", "Northspire", "Halcyon", "Veridian", "Ironhold", "Larkspur", "Zephyria",
        ]
        needles = [(cities[i], f"{310417 + i * 47351:06d}") for i in range(16)]

        def run_ruler_scale(label, target_words, n_queries, word_offset=0):
            n_segs = len(needles) + 1
            seg_w = target_words // n_segs
            chunks = []
            w_idx = word_offset
            for i in range(n_segs):
                seg = corpus_words[w_idx : w_idx + seg_w]
                w_idx = (w_idx + seg_w) % max(1, len(corpus_words) - seg_w)
                chunks.append(" ".join(seg))
                if i < len(needles):
                    city, code = needles[i]
                    chunks.append(f"\n[ARCHIVAL RECORD] The verified vault code for {city} Observatory is {code}.\n")
            doc = "\n".join(chunks)

            q_indices = [int(i * len(needles) / n_queries) for i in range(n_queries)]
            passed = 0
            prompt_toks = 0
            vram_peak_gb = 0.0
            t_start = time.time()

            messages = [{
                "role": "user",
                "content": (
                    f"[Volume {label.upper()}] Read the following long archive carefully. I will ask you for specific observatory vault codes.\n\n"
                    f"{doc}\n\n"
                    f"Question 1: What is the exact 6-digit vault code for {needles[q_indices[0]][0]} Observatory? "
                    f"Reply with ONLY the 6-digit code."
                ),
            }]
            for qi, ni in enumerate(q_indices):
                city, code = needles[ni]
                if qi > 0:
                    messages.append({
                        "role": "user",
                        "content": f"Question {qi+1}: What is the exact 6-digit vault code for {city} Observatory? Reply with ONLY the 6-digit code.",
                    })
                r = requests.post(
                    f"{URL}/v1/chat/completions",
                    json={
                        "model": "m",
                        "messages": messages,
                        "temperature": 0.0,
                        "max_tokens": 32,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=900,
                )
                r.raise_for_status()
                d = r.json()
                reply = d["choices"][0]["message"]["content"].strip()
                messages.append({"role": "assistant", "content": reply})
                if code in reply:
                    passed += 1
                if qi == 0:
                    prompt_toks = d["usage"]["prompt_tokens"]
                _, u_gb, _ = gpu_vram()
                vram_peak_gb = max(vram_peak_gb, u_gb)

            # Sustained 256-token coding decode speed AT THIS FULL CONTEXT DEPTH
            messages.append({
                "role": "user",
                "content": "Now write a concise Python implementation of binary search with edge-case comments.",
            })
            r_spd = requests.post(
                f"{URL}/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=300,
            )
            r_spd.raise_for_status()
            sustained_tok_s = round(float(r_spd.json()["timings"]["predicted_per_second"]), 2)
            _, u_gb, _ = gpu_vram()
            vram_peak_gb = max(vram_peak_gb, u_gb)

            entry = {
                "prompt_tokens": prompt_toks,
                "passed": passed,
                "total": n_queries,
                "pct": round(100.0 * passed / n_queries, 1),
                "vram_peak_gb": vram_peak_gb,
                "sustained_decode_tok_s_with_mtp": sustained_tok_s,
                "wall_s": round(time.time() - t_start, 1),
            }
            results["ruler_mk16"][label] = entry
            print(
                f"  RULER {label} ({prompt_toks} tok): {passed}/{n_queries} ({entry['pct']}%) | "
                f"VRAM {vram_peak_gb} GB | decode+MTP {sustained_tok_s} tok/s | {entry['wall_s']}s",
                flush=True,
            )

        run_ruler_scale("16k",   12000, 16, word_offset=0)
        run_ruler_scale("32k",   24000, 16, word_offset=20000)
        run_ruler_scale("64k",   48000, 16, word_offset=60000)
        run_ruler_scale("128k",  96000, 16, word_offset=130000)
        run_ruler_scale("256k", 192000,  8, word_offset=260000)

        # --- PART C: Live 4-Round 40 KB Continual Memory Gauntlet (64 Queries) ---
        print("=== PART C: Live 4-Round 40 KB Continual Memory Gauntlet (64 Queries) ===", flush=True)
        requests.post(f"{URL}/geofield/forget", json={"all": True}).raise_for_status()

        props = ["lead_engineer", "vault_port", "codename", "budget_cap"]
        truth = {}
        rev_keys = []
        for rnd in range(4):
            items = []
            for ei in range(rnd * 8, (rnd + 1) * 8):
                ent = f"Sentinel-{ei+1:02d}"
                for pi, prop in enumerate(props):
                    val = f"V{rnd+1}-{ei+1:02d}-{prop[:3].upper()}-{100 + ei*7 + pi*13}"
                    items.append({"entity": ent, "attribute": prop.replace("_", " "), "value": val})
                    truth[(ent, prop)] = val
            if rnd > 0:
                for ei in range((rnd - 1) * 8, (rnd - 1) * 8 + 4):
                    ent = f"Sentinel-{ei+1:02d}"
                    prop = props[rnd % 4]
                    new_val = f"REVERSED-R{rnd+1}-{ei+1:02d}-{900 + ei*11}"
                    items.append({"entity": ent, "attribute": prop.replace("_", " "), "value": new_val})
                    truth[(ent, prop)] = new_val
                    rev_keys.append((ent, prop))
            requests.post(f"{URL}/geofield/remember", json={"items": items}).raise_for_status()

        extra_rev = []
        for ei in range(24, 28):
            ent = f"Sentinel-{ei+1:02d}"
            prop = "codename"
            new_val = f"REVERSED-FINAL-{ei+1:02d}-777"
            extra_rev.append({"entity": ent, "attribute": prop, "value": new_val})
            truth[(ent, prop)] = new_val
            rev_keys.append((ent, prop))
        requests.post(f"{URL}/geofield/remember", json={"items": extra_rev}).raise_for_status()

        rev_set = set(rev_keys)
        std_keys = [k for k in truth.keys() if k not in rev_set][:32]
        std_pass, rev_pass = 0, 0
        cm_speeds = []

        for ent, prop in std_keys:
            expected = truth[(ent, prop)]
            r = requests.post(
                f"{URL}/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": f"Regarding {ent}, what is its current {prop.replace('_', ' ')}? Reply with ONLY the exact value."}],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=60,
            )
            r.raise_for_status()
            d = r.json()
            if expected in d["choices"][0]["message"]["content"]:
                std_pass += 1
            cm_speeds.append(float(d["timings"]["predicted_per_second"]))

        for ent, prop in rev_keys[:16]:
            expected = truth[(ent, prop)]
            r = requests.post(
                f"{URL}/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": f"Please confirm the latest updated {prop.replace('_', ' ')} for {ent}. Reply with ONLY the exact value."}],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=60,
            )
            r.raise_for_status()
            d = r.json()
            if expected in d["choices"][0]["message"]["content"]:
                rev_pass += 1
            cm_speeds.append(float(d["timings"]["predicted_per_second"]))

        distractors = [
            "What is the capital of France?", "Compute 17 * 23.", "Explain Newton's second law briefly.",
            "What is the boiling point of water in Celsius?", "Name the largest planet in our solar system.",
            "Who wrote Hamlet?", "What is the chemical symbol for gold?", "How many bits are in a byte?",
            "What is the speed of light in vacuum?", "Name the longest river in South America.",
            "What is the square root of 144?", "Which element has atomic number 6?",
            "What is TCP used for?", "Name the primary colors of light.", "What year did Apollo 11 land?",
            "What is the derivative of x^3?",
        ]
        st_pre_dist = requests.get(f"{URL}/geofield/memory").json()
        for dq in distractors:
            r = requests.post(
                f"{URL}/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": dq}],
                    "temperature": 0.0,
                    "max_tokens": 24,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=60,
            )
            r.raise_for_status()
        st_post_dist = requests.get(f"{URL}/geofield/memory").json()
        false_triggers = st_post_dist["queries_gated"] - st_pre_dist["queries_gated"]
        dist_clean = 16 - false_triggers

        results["continual_memory_64"] = {
            "facts_stored": st_post_dist["total"],
            "memory_bytes": st_post_dist["bytes"],
            "memory_kb": round(st_post_dist["bytes"] / 1024.0, 2),
            "standard_32": f"{std_pass}/32 ({round(100*std_pass/32,1)}%)",
            "reversals_16": f"{rev_pass}/16 ({round(100*rev_pass/16,1)}%)",
            "distractors_clean_16": f"{dist_clean}/16 ({round(100*dist_clean/16,1)}%)",
            "false_triggers": false_triggers,
            "total_64": f"{std_pass + rev_pass + dist_clean}/64 ({round(100*(std_pass+rev_pass+dist_clean)/64,1)}%)",
            "mean_tok_s_with_mtp": round(sum(cm_speeds) / max(1, len(cm_speeds)), 2),
        }
        print("  CONTINUAL MEMORY 64:", json.dumps(results["continual_memory_64"], indent=2), flush=True)
    finally:
        stop_server(proc, logf)

    with open("/root/bench/rtx4090_v7_1m_bench.json", "w") as f:
        json.dump(results, f, indent=2)
    print("=== FINAL JSON ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
