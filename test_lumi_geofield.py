"""End-to-end tests for Lumi × GeoField (Phase 1 MLX Server, Continual Memory, Capability Pack, Phase 2 Flywheel)."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

from lumi_geofield.cli import PACK_SOURCE_DIR, install_capability_pack, main, run_doctor
from lumi_geofield.flywheel import (
    _is_tool_error,
    collect_flywheel_stats,
    compute_trajectory_metrics,
    export_flywheel_datasets,
    format_flywheel_report,
    prepare_v12_training_mix,
    reconstruct_messages_from_events,
    scan_headless_runs,
    scan_headless_trajectories,
    scan_trace_sessions,
)
from lumi_geofield.memory_gate import GeoFieldMemoryGate
from lumi_geofield.mlx_server import MlxVlmSupervisor, ServerConfig, create_server
from lumi_geofield.scrub import ScrubReport, scrub_text, scrub_value
from lumi_geofield.tool_parser import ThinkStreamSplitter, format_qwen4_tool_call, parse_assistant_output


def _http_json(method: str, url: str, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))


class TestGeoFieldMemoryGate(unittest.TestCase):
    def test_one_shot_write_reversal_separation_and_zero_false_triggers(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "mem.json"
            gate = GeoFieldMemoryGate(persist_path=mem_path)

            res1 = gate.remember(
                {
                    "items": [
                        {
                            "entity": "Project Orion",
                            "attribute": "deploy_region",
                            "value": "us-west-2",
                            "aliases": ["Orion"],
                        },
                        {
                            "entity": "Project Orion",
                            "attribute": "oncall_owner",
                            "value": "Alice",
                            "aliases": ["Orion"],
                        },
                    ]
                }
            )
            self.assertEqual(res1["added"], 2)
            self.assertEqual(res1["total"], 2)

            # Atomic versioned reversal
            res2 = gate.remember(
                {"entity": "Project Orion", "attribute": "deploy_region", "value": "eu-central-1"}
            )
            self.assertEqual(res2["updated"], 1)
            self.assertEqual(res2["total"], 2)

            # Reload from disk and verify exact persistence + multi-property separation
            gate2 = GeoFieldMemoryGate(persist_path=mem_path)
            rec = gate2.recall("What is the deploy_region for Orion?")
            self.assertTrue(rec["gated"])
            self.assertEqual(len(rec["hits"]), 1)
            self.assertEqual(rec["hits"][0]["value"], "eu-central-1")
            self.assertEqual(rec["hits"][0]["version"], 2)

            # Off-topic query -> 0% false triggers
            off = gate2.recall("What is the boiling point of water in Celsius?")
            self.assertFalse(off["gated"])
            self.assertEqual(off["hits"], [])
            self.assertEqual(off["injection"], "")

            # Forget single attribute leaves other attribute intact
            fgt = gate2.forget({"entity": "Project Orion", "attribute": "deploy_region"})
            self.assertEqual(fgt["removed"], 1)
            self.assertEqual(fgt["total"], 1)

    def test_short_entity_id_separation(self):
        """Short numeric/alphanumeric tokens (00, 01, v1, v2, s3) must not collide."""
        gate = GeoFieldMemoryGate()
        gate.remember(
            {
                "items": [
                    {"entity": "service_00", "attribute": "port", "value": "8100"},
                    {"entity": "service_01", "attribute": "port", "value": "8101"},
                    {"entity": "api_v1", "attribute": "status", "value": "deprecated"},
                    {"entity": "api_v2", "attribute": "status", "value": "active"},
                ]
            }
        )
        r0 = gate.recall("What is service_00 port?")
        r1 = gate.recall("What is service_01 port?")
        rv1 = gate.recall("What is api_v1 status?")
        rv2 = gate.recall("What is api_v2 status?")
        self.assertEqual([h["value"] for h in r0["hits"]], ["8100"])
        self.assertEqual([h["value"] for h in r1["hits"]], ["8101"])
        self.assertEqual([h["value"] for h in rv1["hits"]], ["deprecated"])
        self.assertEqual([h["value"] for h in rv2["hits"]], ["active"])

    def test_gear_transactional_probation_and_source_doubt_veto(self):
        """GEAR_TRANSACTION + GEAR_PROBATION + GEAR_CALIBRATION 2-bit doubt veto protects committed facts."""
        gate = GeoFieldMemoryGate()
        # Verified bootstrap write commits directly
        r0 = gate.remember({"entity": "alpha_gateway", "attribute": "port", "value": "8100", "source": "user_verified"})
        self.assertEqual(r0["added"], 1)

        # Untrusted auto_extractor write stages into probation; committed value stays intact
        r1 = gate.remember(
            {"entity": "alpha_gateway", "attribute": "port", "value": "9999", "source": "auto_extractor", "high_stakes": True}
        )
        self.assertEqual(r1["staged"], 1)
        self.assertEqual(r1["updated"], 0)
        self.assertEqual(gate.recall("What is alpha_gateway port?")["hits"][0]["value"], "8100")

        # Confirmed task-outcome contradiction -> doubt jumps to 3, pending rolled back, further writes blocked!
        o1 = gate.record_outcome({"source": "auto_extractor", "was_correct": False})
        self.assertEqual(o1["doubt"], 3)
        self.assertTrue(o1["suspended"])
        self.assertEqual(o1["rolled_back"], 1)

        r2 = gate.remember(
            {"entity": "alpha_gateway", "attribute": "port", "value": "7777", "source": "auto_extractor", "high_stakes": False}
        )
        self.assertEqual(r2["blocked_by_doubt"], 1)
        self.assertEqual(gate.recall("What is alpha_gateway port?")["hits"][0]["value"], "8100")

        # Three clean outcomes restore trust (3->2->1->0); two matching writes then promote cleanly
        for _ in range(3):
            gate.record_outcome({"source": "auto_extractor", "was_correct": True})
        self.assertEqual(gate.get_source_doubt("auto_extractor"), 0)
        r3 = gate.remember({"entity": "alpha_gateway", "attribute": "port", "value": "8200", "source": "auto_extractor"})
        self.assertEqual(r3["staged"], 1)
        r4 = gate.remember({"entity": "alpha_gateway", "attribute": "port", "value": "8200", "source": "auto_extractor"})
        self.assertEqual(r4["promoted"], 1)
        self.assertEqual(r4["updated"], 1)
        self.assertEqual(gate.recall("What is alpha_gateway port?")["hits"][0]["value"], "8200")


class TestToolAndThinkParser(unittest.TestCase):
    def test_parse_think_and_qwen4_xml_tool_call(self):
        raw = (
            "<think>Need to read config first.</think>\n"
            "Reading config now.\n"
            "<tool_call>\n"
            "<function=file_read>\n"
            "<parameter=path>\nlumi/config.py\n</parameter>\n"
            "<parameter=limit>\n50\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        parsed = parse_assistant_output(raw)
        self.assertEqual(parsed.reasoning_content, "Need to read config first.")
        self.assertEqual(parsed.content, "Reading config now.")
        self.assertEqual(len(parsed.tool_calls), 1)
        fn = parsed.tool_calls[0]["function"]
        self.assertEqual(fn["name"], "file_read")
        self.assertEqual(json.loads(fn["arguments"]), {"path": "lumi/config.py", "limit": 50})

        # Round-trip formatting check
        rendered = format_qwen4_tool_call("file_read", {"path": "README.md"})
        self.assertIn("<function=file_read>", rendered)
        self.assertIn("<parameter=path>", rendered)

    def test_streaming_splitter_chunk_boundaries(self):
        raw = "<think>step 1</think>Hello <tool_call>{\"name\":\"ping\",\"arguments\":{\"n\":3}}</tool_call>"
        splitter = ThinkStreamSplitter()
        reasoning = []
        content = []
        for i in range(0, len(raw), 3):
            for chan, txt in splitter.feed(raw[i : i + 3]):
                (reasoning if chan == "reasoning" else content).append(txt)
        tail, calls = splitter.flush()
        for chan, txt in tail:
            (reasoning if chan == "reasoning" else content).append(txt)

        self.assertEqual("".join(reasoning), "step 1")
        self.assertEqual("".join(content).strip(), "Hello")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "ping")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"n": 3})


class TestMLXServerAndProxy(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.mem_path = Path(self._tmp.name) / "server_mem.json"
        self.server = create_server(
            ServerConfig(
                backend="mock",
                model_id="geofield-qwen4-test",
                host="127.0.0.1",
                port=0,
                memory_path=str(self.mem_path),
            )
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def test_health_models_memory_and_chat_completions(self):
        code, _, health = _http_json("GET", f"{self.base_url}/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["model"], "geofield-qwen4-test")

        code, _, models = _http_json("GET", f"{self.base_url}/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(models["data"][0]["id"], "geofield-qwen4-test")

        # Write a continual memory fact and confirm automatic chat injection
        code, _, rem = _http_json(
            "POST",
            f"{self.base_url}/geofield/remember",
            {"entity": "Mac2", "attribute": "runtime", "value": "local MLX"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(rem["added"], 1)

        code, hdrs, resp = _http_json(
            "POST",
            f"{self.base_url}/v1/chat/completions",
            {
                "model": "geofield-qwen4-test",
                "messages": [{"role": "user", "content": "What runtime does Mac2 use?"}],
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(hdrs.get("X-GeoField-Memory-Hits"), "1")
        msg = resp["choices"][0]["message"]
        self.assertIn("local MLX", msg["content"])
        self.assertEqual(msg["reasoning_content"], "Analyzing user prompt.")

        # Streaming SSE + tool call test
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "geofield-qwen4-test",
                    "stream": True,
                    "messages": [{"role": "user", "content": "[MOCK_TOOL] read readme"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as stream_resp:
            body = stream_resp.read().decode("utf-8")
        self.assertIn("reasoning_content", body)
        self.assertIn("file_read", body)
        self.assertIn("data: [DONE]", body)

    def test_proxy_mode_injects_memory_upstream(self):
        proxy = create_server(
            ServerConfig(
                backend="proxy",
                upstream=f"{self.base_url}/v1",
                host="127.0.0.1",
                port=0,
            )
        )
        proxy_port = proxy.server_address[1]
        proxy_url = f"http://127.0.0.1:{proxy_port}"
        t = threading.Thread(target=proxy.serve_forever, daemon=True)
        t.start()
        try:
            _http_json(
                "POST",
                f"{proxy_url}/geofield/remember",
                {"entity": "GeoField", "attribute": "target", "value": "Apple Silicon MLX"},
            )
            code, hdrs, resp = _http_json(
                "POST",
                f"{proxy_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "What is the GeoField target?"}]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("X-GeoField-Memory-Hits"), "1")
            self.assertIn("Apple Silicon MLX", resp["choices"][0]["message"]["content"])
        finally:
            proxy.shutdown()
            proxy.server_close()

    def test_capability_pack_tools_and_hook_end_to_end(self):
        with tempfile.TemporaryDirectory() as ext_tmp:
            env = dict(os.environ)
            env["GEOFIELD_SERVER_URL"] = self.base_url
            env["LUMI_EXTENSION_DATA"] = ext_tmp
            tool_script = str(PACK_SOURCE_DIR / "tools" / "memory_tool.py")
            hook_script = str(PACK_SOURCE_DIR / "hooks" / "memory_hook.py")

            # 1. Tool: remember
            p1 = subprocess.run(
                [sys.executable, tool_script, "remember"],
                input=json.dumps(
                    {
                        "protocol": 1,
                        "input": {
                            "entity": "LumiPack",
                            "attribute": "status",
                            "value": "verified_e2e",
                        },
                        "context": {"project": "/tmp/demo"},
                    }
                ),
                text=True,
                capture_output=True,
                env=env,
                check=True,
            )
            out1 = json.loads(p1.stdout)
            self.assertIsNone(out1["error"])
            self.assertEqual(out1["result"]["added"], 1)

            # 2. Hook: user_prompt_submit injects fact via additional_context
            p2 = subprocess.run(
                [sys.executable, hook_script],
                input=json.dumps({"prompt": "What is the LumiPack status?", "project": "/tmp/demo"}),
                text=True,
                capture_output=True,
                env=env,
                check=True,
            )
            out2 = json.loads(p2.stdout)
            self.assertEqual(out2["decision"], "allow")
            self.assertIn("verified_e2e", out2["additional_context"])

            # 3. Tool: recall & status
            p3 = subprocess.run(
                [sys.executable, tool_script, "recall"],
                input=json.dumps({"protocol": 1, "input": {"query": "LumiPack status"}, "context": {}}),
                text=True,
                capture_output=True,
                env=env,
                check=True,
            )
            out3 = json.loads(p3.stdout)
            self.assertTrue(out3["result"]["gated"])
            self.assertEqual(out3["result"]["hits"][0]["value"], "verified_e2e")


class TestScrubberAndFlywheel(unittest.TestCase):
    def test_scrubber_redacts_secrets_and_home_paths(self):
        report = ScrubReport()
        sample = (
            "OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz123456 "
            "hf_abcdefghijklmnopqrstuvwxyz123456 "
            "ghp_abcdefghijklmnopqrstuvwxyz123456 "
            "Contact dev@example.com at /Users/richbellantoni/Repos/GeometricReasoning"
        )
        cleaned = scrub_text(sample, report)
        self.assertNotIn("sk-proj-", cleaned)
        self.assertNotIn("hf_abcd", cleaned)
        self.assertNotIn("ghp_abcd", cleaned)
        self.assertNotIn("dev@example.com", cleaned)
        self.assertNotIn("richbellantoni", cleaned)
        self.assertIn("/Users/[REDACTED_USER]/Repos/GeometricReasoning", cleaned)
        self.assertGreaterEqual(report.total, 4)

    def test_flywheel_exports_all_four_datasets_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_home = Path(tmp) / "lumi_state"
            proj_dir = state_home / "projects" / "abc1234567890def"
            sess_dir = proj_dir / "sessions"
            sess_dir.mkdir(parents=True)

            # Session 1: Gold verified with an error -> recovery cycle and an accidental secret
            (sess_dir / "sess_gold.json").write_text(
                json.dumps(
                    {
                        "id": "sess_gold",
                        "title": "Fix parser bug",
                        "backend_type": "openai-compatible",
                        "model": "geofield-qwen4-v11",
                        "project_path": "/Users/richbellantoni/Repos/DemoApp",
                        "created_at": 1700000000.0,
                        "updated_at": 1700000100.0,
                    }
                ),
                encoding="utf-8",
            )
            ledger_rows = [
                {
                    "v": 1,
                    "seq": 1,
                    "ts": 1700000001.0,
                    "kind": "conversation.message",
                    "data": {
                        "message": {
                            "role": "user",
                            "content": "Fix parser bug; ignore key sk-ant-api03-secretvalue1234567890123456",
                        }
                    },
                },
                {
                    "v": 1,
                    "seq": 2,
                    "ts": 1700000002.0,
                    "kind": "conversation.message",
                    "data": {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Try editing parser.py first.",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "check_run", "arguments": "{\"command\":\"pytest\"}"},
                                }
                            ],
                        }
                    },
                },
                {
                    "v": 1,
                    "seq": 3,
                    "ts": 1700000003.0,
                    "kind": "conversation.message",
                    "data": {
                        "message": {
                            "role": "tool",
                            "tool_call_id": "c1",
                            "content": "AssertionError: expected 42, got 41 (exit code: 1)",
                        }
                    },
                },
                {
                    "v": 1,
                    "seq": 4,
                    "ts": 1700000004.0,
                    "kind": "conversation.message",
                    "data": {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Found off-by-one in parser.py.",
                            "content": "Fixed off-by-one and verified pytest passes.",
                        }
                    },
                },
                {
                    "v": 1,
                    "seq": 5,
                    "ts": 1700000005.0,
                    "kind": "display.event",
                    "data": {
                        "event": {
                            "event": "session.end",
                            "outcome": "changed_verified",
                            "evidence": {
                                "changed_files": ["parser.py"],
                                "checks": [{"command": "pytest", "status": "passed"}],
                            },
                        }
                    },
                },
            ]
            (sess_dir / "sess_gold.events.jsonl").write_text(
                "\n".join(json.dumps(r) for r in ledger_rows) + "\n",
                encoding="utf-8",
            )

            # Session 2: Rewound session producing a checkpoint_rewind preference pair
            (sess_dir / "sess_rewind.json").write_text(
                json.dumps(
                    {
                        "id": "sess_rewind",
                        "title": "Refactor helper",
                        "backend_type": "anthropic",
                        "model": "claude-sonnet",
                        "project_path": "/Users/richbellantoni/Repos/DemoApp",
                        "conversation_history": [
                            {"role": "user", "content": "Refactor helper cleanly"},
                            {"role": "assistant", "content": "Clean refactored implementation."},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cp_dir = proj_dir / "checkpoints" / "sess_rewind"
            cp_dir.mkdir(parents=True)
            (cp_dir / "cp_00001_aaaa1111.conversation.json").write_text(
                json.dumps(
                    {
                        "conversation_history": [
                            {"role": "user", "content": "Refactor helper cleanly"},
                            {"role": "assistant", "content": "Broken overly complex rewrite."},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (cp_dir / "timeline.jsonl").write_text(
                json.dumps(
                    {
                        "id": "cp_00001_aaaa1111",
                        "session_id": "sess_rewind",
                        "sequence": 1,
                        "reason": "checkpoint_restored",
                        "conversation_path": str(cp_dir / "cp_00001_aaaa1111.conversation.json"),
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            # Model eval comparison producing a deterministic model_evals preference pair
            evals_dir = state_home / "model_evals"
            (evals_dir / "abcdef1234").mkdir(parents=True)
            win_diff = evals_dir / "abcdef1234" / "win.diff"
            lose_diff = evals_dir / "abcdef1234" / "lose.diff"
            win_diff.write_text("+ return x + 1\n", encoding="utf-8")
            lose_diff.write_text("+ return x - 1\n", encoding="utf-8")
            (evals_dir / "abcdef1234.json").write_text(
                json.dumps(
                    {
                        "id": "abcdef1234",
                        "name": "GeoField vs Baseline",
                        "project": "/Users/richbellantoni/Repos/DemoApp",
                        "tasks": [{"prompt": "Fix increment bug", "check": "pytest -q"}],
                        "results": [
                            {
                                "task_index": 0,
                                "model": "geofield:v11",
                                "passed": True,
                                "diff": str(win_diff),
                                "check_output": "1 passed",
                            },
                            {
                                "task_index": 0,
                                "model": "baseline:stock",
                                "passed": False,
                                "diff": str(lose_diff),
                                "check_output": "1 failed",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            stats = collect_flywheel_stats(state_home)
            self.assertEqual(stats["total_sessions"], 2)
            self.assertEqual(stats["by_tier"]["gold_verified"], 1)
            self.assertEqual(stats["by_tier"]["rewound"], 1)
            self.assertEqual(stats["recovery_pairs"], 1)
            self.assertEqual(stats["preference_pairs"], 2)

            out_dir = Path(tmp) / "export"
            mf = export_flywheel_datasets(out_dir, state_home=state_home, verified_only=True)
            self.assertEqual(mf["counts"]["sft_verified"], 1)
            self.assertEqual(mf["counts"]["recovery_pairs"], 1)
            self.assertEqual(mf["counts"]["preference_pairs"], 2)
            self.assertEqual(mf["counts"]["eval_tasks"], 2)
            self.assertGreater(mf["scrub_redactions_total"], 0)

            sft_text = (out_dir / "sft_verified.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("sk-ant-api03", sft_text)
            self.assertIn("[REDACTED_ANTHROPIC_KEY]", sft_text)
            self.assertIn("<think>", sft_text)
            self.assertIn("<function=check_run>", sft_text)

            # Verify pack installation into a clean temp target
            pack_target = Path(tmp) / "installed_pack"
            install_capability_pack(target_dir=pack_target)
            self.assertTrue((pack_target / "lumi-pack.json").is_file())
            self.assertFalse((pack_target / "tools" / "__pycache__").exists())

    def test_proxy_pin_model_and_mlxvlm_supervisor_command(self):
        # 1. Verify --pin-model rewrites stale client model IDs before forwarding upstream
        upstream = create_server(
            ServerConfig(backend="mock", model_id="pinned-v11-model", host="127.0.0.1", port=0)
        )
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()

        proxy = create_server(
            ServerConfig(
                backend="proxy",
                upstream=f"http://127.0.0.1:{up_port}/v1",
                pin_model="pinned-v11-model",
                host="127.0.0.1",
                port=0,
            )
        )
        p_port = proxy.server_address[1]
        p_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        p_thread.start()
        try:
            code, _, health = _http_json("GET", f"http://127.0.0.1:{p_port}/health")
            self.assertEqual(code, 200)
            self.assertEqual(health["pin_model"], "pinned-v11-model")

            # Send a stale v10 model name; proxy must rewrite it to pinned-v11-model
            code, _, resp = _http_json(
                "POST",
                f"http://127.0.0.1:{p_port}/v1/chat/completions",
                {
                    "model": "stale-v10-model",
                    "messages": [{"role": "user", "content": "ping"}],
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(resp["model"], "pinned-v11-model")
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

        # 2. Verify MlxVlmSupervisor builds APC + MTP + effort command cleanly
        sup = MlxVlmSupervisor(
            ServerConfig(
                backend="mlx-vlm",
                model="/models/GeoField-v11",
                port=8899,
                default_max_tokens=16384,
                thinking_budget=1536,
                reasoning_effort="low",
                draft_kind="mtp",
                apc=True,
                apc_disk=True,
                apc_memory_max_gb=32.0,
            )
        )
        cmd, env = sup.build_command()
        self.assertEqual(sup.upstream_port, 8898)
        self.assertIn("lumi_geofield.mlxvlm_qwen4_launcher", cmd)
        self.assertIn("--draft-kind", cmd)
        self.assertIn("mtp", cmd)
        self.assertIn("--max-tokens", cmd)
        self.assertIn("16384", cmd)
        self.assertIn("--trust-remote-code", cmd)
        self.assertEqual(env["APC_ENABLED"], "1")
        self.assertEqual(env["APC_DISK_ENABLED"], "1")
        self.assertEqual(env["APC_MEMORY_MAX_GB"], "32.0")
        self.assertEqual(env["GEOFIELD_DEFAULT_REASONING_EFFORT"], "low")

    def test_jsonl_headless_and_flight_recorder_trace_trajectories(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_home = Path(tmp) / "lumi_state"
            runs_dir = Path(tmp) / "runs"
            runs_dir.mkdir(parents=True)

            # 1. Full `lumi run --output jsonl` stream with error -> recovery + secret
            jsonl_events = [
                {
                    "event": "session.start",
                    "backend": "conn-geofield-mlx-local",
                    "model": "GeoField-Qwen4-35B-A3B-v11",
                },
                {"event": "step.start", "step": 1},
                {"event": "thinking.delta", "delta": "Let me run pytest first."},
                {
                    "event": "tool.call",
                    "name": "bash",
                    "arguments": {"command": "pytest -q"},
                    "arguments_str": "{\"command\": \"pytest -q\"}",
                },
                {
                    "event": "tool.result",
                    "name": "bash",
                    "call_id": "call-abc",
                    "output": "AssertionError: expected 10 got 9 (exit code: 1)",
                    "is_error": True,
                },
                {"event": "step.end", "step": 1},
                {"event": "step.start", "step": 2},
                {"event": "thinking.delta", "delta": "Fixing off-by-one in calc.py."},
                {"event": "text.delta", "delta": "Fixed calc.py (token ghp_abcdefghijklmnopqrstuvwxyz123456)."},
                {
                    "event": "text.done",
                    "text": "Fixed calc.py (token ghp_abcdefghijklmnopqrstuvwxyz123456).",
                },
                {
                    "event": "session.end",
                    "outcome": "changed_verified",
                    "evidence": {
                        "changed_files": ["calc.py"],
                        "checks": [{"command": "pytest -q", "status": "passed"}],
                    },
                },
                {
                    "event": "lumi.result",
                    "run_id": "run_jsonl_01",
                    "status": "completed",
                    "outcome": "changed_verified",
                    "provider": "conn-geofield-mlx-local",
                    "model": "GeoField-Qwen4-35B-A3B-v11",
                    "project": "/Users/richbellantoni/Repos/CalcApp",
                    "changed_files": ["calc.py"],
                    "checks": [{"command": "pytest -q", "status": "passed"}],
                    "text": "Fixed calc.py (token ghp_abcdefghijklmnopqrstuvwxyz123456).",
                    "elapsed": 4.2,
                },
            ]
            jsonl_path = runs_dir / "fix_calc.jsonl"
            jsonl_path.write_text("\n".join(json.dumps(e) for e in jsonl_events) + "\n", encoding="utf-8")
            (runs_dir / "fix_calc.prompt.txt").write_text("Fix the off-by-one in calc.py", encoding="utf-8")

            # Verify direct event reconstruction
            msgs, meta = reconstruct_messages_from_events(jsonl_events, prompt="Fix the off-by-one in calc.py")
            self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "assistant"])
            self.assertEqual(msgs[1]["reasoning_content"], "Let me run pytest first.")
            self.assertEqual(msgs[1]["tool_calls"][0]["id"], "call-abc")
            self.assertEqual(msgs[2]["tool_call_id"], "call-abc")
            self.assertEqual(meta["changed_files"], ["calc.py"])

            # 2. FlightRecorder trace under projects/<hash>/traces/run_trace_99/
            trace_dir = state_home / "projects" / "deadbeef01234567" / "traces" / "run_trace_99"
            trace_dir.mkdir(parents=True)
            (trace_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": "run_trace_99",
                        "project_path": "/Users/richbellantoni/Repos/Blender",
                        "status": "completed",
                        "backend": "conn-geofield-mlx-local",
                        "model": "GeoField-Qwen4-35B-A3B-v11",
                        "metadata": {"prompt": "Check Blender Glare node"},
                    }
                ),
                encoding="utf-8",
            )
            trace_events = [
                {"event": "step.start", "step": 1},
                {
                    "event": "tool.call",
                    "name": "file_read",
                    "arguments": {"path": "build.py"},
                },
                {
                    "event": "tool.result",
                    "name": "file_read",
                    "call_id": "t1",
                    "output": "glare.inputs['Threshold'].default_value = 0.7",
                },
                {"event": "text.done", "text": "Confirmed Blender 5.1 Glare node uses sockets."},
                {
                    "event": "session.end",
                    "outcome": "changed_verified",
                    "evidence": {
                        "changed_files": ["build.py"],
                        "checks": [{"command": "blender -b -P build.py", "status": "passed"}],
                    },
                },
            ]
            (trace_dir / "events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in trace_events) + "\n", encoding="utf-8"
            )

            stats = collect_flywheel_stats(state_home, runs_dir=runs_dir)
            self.assertEqual(stats["trace_sessions"], 1)
            self.assertEqual(stats["headless_jsonl_trajectories"], 1)
            self.assertEqual(stats["recovery_pairs"], 1)
            self.assertEqual(stats["headless_runs"], 1)

            out_dir = Path(tmp) / "export"
            mf = export_flywheel_datasets(out_dir, state_home=state_home, runs_dir=runs_dir, verified_only=True)
            self.assertEqual(mf["counts"]["sft_verified"], 2)
            self.assertEqual(mf["counts"]["recovery_pairs"], 1)
            self.assertEqual(mf["counts"]["headless_runs"], 1)
            self.assertEqual(mf["counts"]["eval_tasks"], 2)

            sft_text = (out_dir / "sft_verified.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("ghp_abcd", sft_text)
            self.assertIn("[REDACTED_GITHUB_TOKEN]", sft_text)
            self.assertIn("<function=bash>", sft_text)
            self.assertIn("<function=file_read>", sft_text)


class TestHeadlessRunIngestion(unittest.TestCase):
    def _make_state(self, tmp: str) -> tuple[Path, Path]:
        state_home = Path(tmp) / "lumi_state"
        sched_dir = state_home / "schedules" / "sched_nightly"
        sched_dir.mkdir(parents=True)
        (sched_dir / "run.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "outcome": "success",
                    "provider": "mlx",
                    "model": "LumiGeoField-Qwen4-35B-A3B-v10",
                    "project": "/Users/richbellantoni/Repos/DemoApp",
                    "changed_files": ["parser.py"],
                    "checks": [{"command": "pytest -q", "status": "passed"}],
                    "text": "Fixed the off-by-one; verify with sk-proj-abcdefghijklmnopqrstuvwxyz123456",
                    "usage": {"prompt_tokens": 120, "completion_tokens": 48},
                    "elapsed": 3.25,
                }
            ),
            encoding="utf-8",
        )
        # Non-run JSON (schedule config) must be ignored
        (sched_dir / "schedule.json").write_text(
            json.dumps({"schedule_id": "sched_nightly", "cron": "0 3 * * *"}),
            encoding="utf-8",
        )

        runs_dir = Path(tmp) / "extra_runs"
        runs_dir.mkdir()
        (runs_dir / "run_failed.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "outcome": "error",
                    "provider": "anthropic",
                    "model": "claude-sonnet",
                    "project": "/Users/richbellantoni/Repos/DemoApp",
                    "text": "Traceback: ModuleNotFoundError (see ghp_abcdefghijklmnopqrstuvwxyz123456)",
                    "elapsed": 1.5,
                }
            ),
            encoding="utf-8",
        )
        return state_home, runs_dir

    def test_scan_headless_runs_from_schedules_and_runs_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_home, runs_dir = self._make_state(tmp)

            runs = scan_headless_runs(state_home, runs_dir=runs_dir)
            self.assertEqual(len(runs), 2)

            by_status = {r["status"] for r in runs}
            self.assertEqual(by_status, {"completed", "failed"})

            completed = next(r for r in runs if r["status"] == "completed")
            self.assertEqual(completed["schedule_id"], "sched_nightly")
            self.assertEqual(completed["model"], "LumiGeoField-Qwen4-35B-A3B-v10")
            self.assertEqual(completed["provider"], "mlx")
            self.assertEqual(completed["project"], "/Users/richbellantoni/Repos/DemoApp")
            self.assertEqual(completed["changed_files"], ["parser.py"])
            self.assertEqual(completed["checks"][0]["command"], "pytest -q")
            self.assertEqual(completed["usage"]["prompt_tokens"], 120)
            self.assertEqual(completed["elapsed"], 3.25)
            self.assertTrue(completed["source_file"].endswith("sched_nightly/run.json"))

            failed = next(r for r in runs if r["status"] == "failed")
            self.assertEqual(failed["schedule_id"], "")
            self.assertTrue(failed["source_file"].endswith("run_failed.json"))

            # model_filter narrows to matching model/provider only
            filtered = scan_headless_runs(state_home, runs_dir=runs_dir, model_filter="qwen4")
            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0]["status"], "completed")

            # Backward compat: no runs_dir still scans schedules only
            stats = collect_flywheel_stats(state_home)
            self.assertEqual(stats["headless_runs"], 1)
            self.assertEqual(stats["headless_by_status"], {"completed": 1})

            stats_with = collect_flywheel_stats(state_home, runs_dir=runs_dir)
            self.assertEqual(stats_with["headless_runs"], 2)
            self.assertEqual(
                stats_with["headless_by_status"], {"completed": 1, "failed": 1}
            )

    def test_export_scrubs_headless_secrets_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_home, runs_dir = self._make_state(tmp)
            out_dir = Path(tmp) / "export"

            mf = export_flywheel_datasets(out_dir, state_home=state_home, runs_dir=runs_dir)
            self.assertEqual(mf["counts"]["headless_runs"], 2)

            text = (out_dir / "headless_runs.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("sk-proj-", text)
            self.assertIn("[REDACTED_OPENAI_KEY]", text)
            self.assertNotIn("ghp_abcd", text)
            self.assertNotIn("ghp_abcdefghij", text)
            self.assertIn("[REDACTED_GITHUB_TOKEN]", text)
            self.assertNotIn("richbellantoni", text)
            self.assertIn("/Users/[REDACTED_USER]/Repos/DemoApp", text)

    def test_manifest_counts_and_dedup_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_home, runs_dir = self._make_state(tmp)
            # Exact duplicate of the schedule run lands in runs_dir -> must dedup on export
            dup_src = state_home / "schedules" / "sched_nightly" / "run.json"
            (runs_dir / "run_dup.json").write_text(dup_src.read_text(encoding="utf-8"), encoding="utf-8")

            out_dir = Path(tmp) / "export"
            mf = export_flywheel_datasets(out_dir, state_home=state_home, runs_dir=runs_dir)

            self.assertEqual(
                mf["counts"],
                {
                    "sft_verified": 0,
                    "recovery_pairs": 0,
                    "preference_pairs": 0,
                    "eval_tasks": 0,
                    "headless_runs": 2,
                },
            )
            self.assertIn("headless_runs", mf["files"])
            self.assertEqual(Path(mf["files"]["headless_runs"]).name, "headless_runs.jsonl")

            rows = [
                json.loads(line)
                for line in (out_dir / "headless_runs.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 2)
            statuses = sorted(r["status"] for r in rows)
            self.assertEqual(statuses, ["completed", "failed"])
            for row in rows:
                self.assertEqual(len(row["record_sha256"]), 64)
                self.assertIn("source_file", row)
                self.assertIn("schedule_id", row)
            completed = next(r for r in rows if r["status"] == "completed")
            self.assertEqual(completed["schedule_id"], "sched_nightly")
            failed = next(r for r in rows if r["status"] == "failed")
            self.assertEqual(failed["schedule_id"], "")

            # Scanned stats see 3 records; export dedups the exact duplicate down to 2
            stats = collect_flywheel_stats(state_home, runs_dir=runs_dir)
            self.assertEqual(stats["headless_runs"], 3)


class TestDoctorCommand(unittest.TestCase):
    """run_doctor must produce a clean structured report and never raise."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.server = create_server(
            ServerConfig(
                backend="mock",
                model_id="geofield-doctor-test",
                host="127.0.0.1",
                port=0,
                memory_path=str(Path(self._tmp.name) / "mem.json"),
            )
        )
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def test_doctor_ok_with_live_server_and_installed_approved_pack(self):
        _http_json(
            "POST",
            f"{self.base_url}/geofield/remember",
            {"entity": "Doctor", "attribute": "check", "value": "healthy"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            state_home = Path(tmp) / "lumi_state"
            pack_dir = state_home / "packs" / "geofield"
            pack_dir.mkdir(parents=True)
            (pack_dir / "lumi-pack.json").write_text(
                (PACK_SOURCE_DIR / "lumi-pack.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (state_home / "settings.json").write_text(
                json.dumps(
                    {
                        "plugins": {
                            "geofield": {
                                "approvals": {
                                    str(pack_dir): {"enabled": True, "name": "GeoField Memory & Flywheel"},
                                }
                            }
                        },
                        "connections": [
                            {"id": "geofield-mlx-local", "base_url": f"{self.base_url}/v1"},
                            {"id": "unrelated", "base_url": "http://127.0.0.1:9999/v1"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = run_doctor(server_url=self.base_url, state_home=state_home, timeout=5.0)
            self.assertTrue(report["ok"])
            self.assertTrue(report["server_reachable"])
            self.assertEqual(report["server"]["backend"], "mock")
            self.assertEqual(report["server"]["model"], "geofield-doctor-test")
            self.assertEqual(report["server"]["memory_facts"], 1)
            self.assertTrue(report["pack_installed"])
            self.assertTrue(report["pack_approved"])
            self.assertEqual(report["lumi_connections"], ["geofield-mlx-local"])

    def test_doctor_reports_cleanly_when_server_down_and_state_missing(self):
        # Bind a port then release it so nothing is listening
        probe = create_server(ServerConfig(backend="mock", host="127.0.0.1", port=0))
        dead_url = f"http://127.0.0.1:{probe.server_address[1]}"
        probe.server_close()

        with tempfile.TemporaryDirectory() as tmp:
            report = run_doctor(server_url=dead_url, state_home=Path(tmp) / "missing", timeout=1.0)
            self.assertFalse(report["ok"])
            self.assertFalse(report["server_reachable"])
            self.assertTrue(report["server"]["error"])
            self.assertFalse(report["pack_installed"])
            self.assertFalse(report["pack_approved"])
            self.assertEqual(report["lumi_connections"], [])
            self.assertTrue(report["settings_error"])

            # Empty (but existing) state home: still structured, still not ok
            empty_home = Path(tmp) / "empty"
            empty_home.mkdir()
            report2 = run_doctor(server_url=self.base_url, state_home=empty_home, timeout=5.0)
            self.assertTrue(report2["server_reachable"])
            self.assertFalse(report2["ok"])
            self.assertFalse(report2["pack_installed"])
            self.assertFalse(report2["pack_approved"])
            self.assertEqual(report2["lumi_connections"], [])


class TestFlywheelHygieneAndMultiHome(unittest.TestCase):
    def test_is_tool_error_skips_readonly_and_null_error_json(self):
        # Clean file_read mentioning 'error' or 'Exception' must NOT be flagged
        self.assertFalse(
            _is_tool_error(
                {"role": "tool", "name": "file_read", "content": "raise ValueError('bad input') # error handling"}
            )
        )
        # Clean JSON report with "error": null must NOT be flagged
        self.assertFalse(
            _is_tool_error(
                {
                    "role": "tool",
                    "name": "bash",
                    "content": json.dumps({"ok": True, "error": None, "settings_error": None, "errors": []}),
                }
            )
        )
        # Explicit [tool error], AssertionError, TAP 'not ok', and non-zero exit code MUST be flagged
        self.assertTrue(_is_tool_error({"role": "tool", "name": "file_read", "content": "[tool error] missing file"}))
        self.assertTrue(_is_tool_error({"role": "tool", "name": "bash", "content": "not ok 4 - taunt range"}))
        self.assertTrue(_is_tool_error({"role": "tool", "name": "bash", "content": "exit code: 1"}))
        self.assertTrue(_is_tool_error({"role": "tool", "name": "bash", "content": "ERR_ASSERTION: 1 !== 0"}))

    def test_multi_state_home_merge_and_bloat_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            h1 = Path(tmp) / "mac1"
            h2 = Path(tmp) / "mac2"
            s1 = h1 / "projects" / "p1" / "sessions"
            s2 = h2 / "projects" / "p2" / "sessions"
            s1.mkdir(parents=True)
            s2.mkdir(parents=True)

            # Concise gold session on Mac 1
            (s1 / "sess_concise.json").write_text(
                json.dumps(
                    {
                        "id": "sess_concise",
                        "model": "geofield-v11",
                        "conversation_history": [
                            {"role": "user", "content": "Check health"},
                            {"role": "assistant", "content": "Healthy."},
                        ],
                        "display_events": [
                            {
                                "event": "session.end",
                                "outcome": "changed_verified",
                                "evidence": {"changed_files": ["a.py"], "checks": [{"command": "pytest", "status": "passed"}]},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Bloated gold session on Mac 2 (single turn > 2,000 est tokens = > 8,000 chars)
            (s2 / "sess_bloated.json").write_text(
                json.dumps(
                    {
                        "id": "sess_bloated",
                        "model": "geofield-v11",
                        "conversation_history": [
                            {"role": "user", "content": "Edit file"},
                            {"role": "assistant", "reasoning_content": "x" * 10000, "content": "Done."},
                        ],
                        "display_events": [
                            {
                                "event": "session.end",
                                "outcome": "changed_verified",
                                "evidence": {"changed_files": ["b.py"], "checks": [{"command": "pytest", "status": "passed"}]},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Duplicate of Mac 1's session inside Mac 2 -> must deduplicate cleanly
            s2_dup = h2 / "projects" / "p1" / "sessions"
            s2_dup.mkdir(parents=True)
            (s2_dup / "sess_concise.json").write_text((s1 / "sess_concise.json").read_text(encoding="utf-8"), encoding="utf-8")

            stats = collect_flywheel_stats([h1, h2])
            self.assertEqual(len(stats["state_homes"]), 2)
            self.assertEqual(stats["total_sessions"], 2)
            self.assertEqual(stats["bloated_sessions"], 1)

            # Export with max_turn_tokens=1500 filters out the bloated session while keeping concise one
            out_dir = Path(tmp) / "out"
            mf = export_flywheel_datasets(out_dir, state_home=[h1, h2], verified_only=True, max_turn_tokens=1500)
            self.assertEqual(mf["counts"]["sft_verified"], 1)
            self.assertEqual(mf["sft_filtered_bloated"], 1)
            row = json.loads((out_dir / "sft_verified.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(row["session_id"], "sess_concise")
            self.assertTrue(row["metrics"]["concise"])
            self.assertEqual(compute_trajectory_metrics(row["messages"])["bloated_turns"], 0)


class TestFlywheelReport(unittest.TestCase):
    def _stats(self, **overrides):
        base = {
            "state_home": "/tmp/state1",
            "state_homes": ["/tmp/state1", "/tmp/state2"],
            "state_home_exists": True,
            "total_sessions": 20,
            "ledger_sessions": 12,
            "trace_sessions": 5,
            "headless_jsonl_trajectories": 3,
            "bloated_sessions": 2,
            "by_tier": {"gold_verified": 15, "rewound": 5},
            "by_model": {"qwen4": 14, "gpt5": 6},
            "recovery_pairs": 30,
            "preference_pairs": 20,
            "model_eval_preferences": 10,
            "rewind_preferences": 10,
            "eval_tasks": 18,
            "headless_runs": 7,
            "headless_by_status": {"ok": 7},
        }
        base.update(overrides)
        return base

    def test_below_target_report_lists_gaps(self):
        stats = self._stats(
            by_tier={"gold_verified": 3},
            recovery_pairs=5,
            preference_pairs=2,
        )
        report = format_flywheel_report(stats)
        self.assertIn("NOT READY for v12", report)
        self.assertIn("gold_verified SFT (3/15)", report)
        self.assertIn("recovery pairs (5/30)", report)
        self.assertIn("preference pairs (2/20)", report)
        self.assertIn("Sessions    : 20 total (12 ledger / 5 trace / 3 jsonl)", report)
        self.assertIn("qwen4: 14", report)
        self.assertIn("Bloated sessions: 2", report)
        self.assertNotIn("READY for v12\n", report + "\n")

    def test_ready_report_when_all_targets_met(self):
        report = format_flywheel_report(self._stats())
        self.assertIn("READY for v12", report)
        self.assertNotIn("NOT READY", report)
        self.assertIn("gold_verified SFT : 15 / 15", report)
        self.assertIn("recovery pairs    : 30 / 30", report)
        self.assertIn("preference pairs  : 20 / 20", report)

    def test_custom_targets_respected(self):
        stats = self._stats(by_tier={"gold_verified": 2}, recovery_pairs=1, preference_pairs=1)
        report = format_flywheel_report(stats, target_gold_sft=2, target_recovery=1, target_preferences=1)
        self.assertIn("READY for v12", report)

    def test_cli_flywheel_report_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_home = Path(tmp) / "lumi_state"
            state_home.mkdir(parents=True)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["flywheel", "--state-home", str(state_home), "report"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("GeoField v12 dataset readiness", out)
            self.assertIn(str(state_home), out)
            self.assertIn("NOT READY for v12", out)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["flywheel", "--state-home", str(state_home), "report", "--json"])
            self.assertEqual(rc2, 0)
            payload = json.loads(buf2.getvalue())
            self.assertEqual(payload["total_sessions"], 0)


class TestPrepareV12Mix(unittest.TestCase):
    def test_model_paths_shortened_and_aggregated(self):
        stats = {
            "total_sessions": 5,
            "ledger_sessions": 5,
            "by_tier": {"gold_verified": 5},
            "by_model": {
                "/Users/rb/.cache/hf/models/Qwen4-30B-MLX-4bit": 4,
                "/Users/rb2/models/Qwen4-30B-MLX-4bit": 2,
                "/opt/mlx/Qwen3-Coder": 3,
                "qwen4": 10,
            },
            "recovery_pairs": 0,
            "preference_pairs": 0,
            "bloated_sessions": 0,
        }
        report = format_flywheel_report(stats)
        self.assertIn("Qwen4-30B-MLX-4bit: 6", report)
        self.assertIn("Qwen3-Coder: 3", report)
        self.assertIn("qwen4: 10", report)
        self.assertNotIn("/Users/rb/.cache", report)
        self.assertNotIn("/opt/mlx/", report)

    def _make_export(self, tmp: str, *, sft=None, recovery=None, prefs=None) -> Path:
        export_dir = Path(tmp) / "export"
        export_dir.mkdir(parents=True)
        for name, rows in (
            ("sft_verified.jsonl", sft or []),
            ("recovery_pairs.jsonl", recovery or []),
            ("preference_pairs.jsonl", prefs or []),
        ):
            (export_dir / name).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                encoding="utf-8",
            )
        return export_dir

    def _sft_rows(self):
        return [
            {
                "session_id": "s-good",
                "metrics": {"est_max_assistant_tokens": 500},
                "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                "qwen4_text": "abcd" * 10,
            },
            {
                "session_id": "s-bloated",
                "metrics": {"est_max_assistant_tokens": 9000},
                "messages": [{"role": "user", "content": "hi"}],
                "qwen4_text": "x" * 40000,
            },
        ]

    def _recovery_rows(self):
        return [
            {
                "source": "tool_error_recovery",
                "session_id": "s-rec",
                "context_messages": [{"role": "user", "content": "build the thing"}],
                "failed_assistant_turn": {"role": "assistant", "content": "bad tool call"},
                "error_observation": {"role": "tool", "content": "[tool error] boom"},
                "recovered_assistant_turn": {"role": "assistant", "content": "recovered cleanly"},
            }
        ]

    def _pref_rows(self):
        return [
            {
                "source": "model_evals",
                "prompt": "fix the parser",
                "chosen_model": "qwen4",
                "rejected_model": "llama",
                "chosen": {"diff": "+fixed parser", "check_output": "pass"},
                "rejected": {"diff": "-broken parser", "check_output": "fail"},
            },
            {
                "source": "checkpoint_rewind",
                "model": "mlx-qwen",
                "prompt": "write a test",
                "chosen": {"role": "assistant", "content": "clean final answer"},
                "rejected": {"role": "assistant", "content": ""},
            },
            {
                "source": "model_evals",
                "prompt": "empty chosen should be skipped",
                "chosen_model": "a",
                "rejected_model": "b",
                "chosen": {"diff": "", "check_output": ""},
                "rejected": {"diff": "-x", "check_output": "fail"},
            },
        ]

    def test_bloat_filtering_and_recovery_sft_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = self._make_export(
                tmp, sft=self._sft_rows(), recovery=self._recovery_rows(), prefs=self._pref_rows()
            )
            out_dir = Path(tmp) / "mix"
            manifest = prepare_v12_training_mix(export_dir, out_dir, max_turn_tokens=2000)

            self.assertEqual(manifest["sft_from_verified"], 1)
            self.assertEqual(manifest["skipped_bloated"], 1)
            self.assertEqual(manifest["sft_from_recovery"], 1)
            self.assertEqual(manifest["sft_total"], 2)

            sft_rows = [
                json.loads(line)
                for line in (out_dir / "v12_sft.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([r["source"] for r in sft_rows], ["sft_verified", "recovery_sft"])
            verified = sft_rows[0]
            self.assertEqual(verified["session_id"], "s-good")
            self.assertEqual(verified["est_tokens"], len(verified["qwen4_text"]) // 4)
            recovery = sft_rows[1]
            self.assertEqual(recovery["session_id"], "s-rec")
            self.assertEqual(len(recovery["messages"]), 4)
            self.assertEqual(recovery["messages"][-1]["content"], "recovered cleanly")
            self.assertIn("recovered cleanly", recovery["qwen4_text"])
            self.assertIn("[tool error] boom", recovery["qwen4_text"])
            self.assertEqual(manifest["est_total_sft_tokens"], sum(r["est_tokens"] for r in sft_rows))

            manifest_on_disk = json.loads((out_dir / "v12_mix_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_on_disk, manifest)

    def test_recovery_sft_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = self._make_export(
                tmp, sft=self._sft_rows(), recovery=self._recovery_rows(), prefs=self._pref_rows()
            )
            out_dir = Path(tmp) / "mix2"
            manifest = prepare_v12_training_mix(export_dir, out_dir, include_recovery_as_sft=False)
            self.assertEqual(manifest["sft_from_recovery"], 0)
            self.assertEqual(manifest["sft_total"], 1)

    def test_dpo_shard_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = self._make_export(
                tmp, sft=self._sft_rows(), recovery=self._recovery_rows(), prefs=self._pref_rows()
            )
            out_dir = Path(tmp) / "mix3"
            manifest = prepare_v12_training_mix(export_dir, out_dir)
            self.assertEqual(manifest["dpo_total"], 2)
            self.assertEqual(manifest["dpo_both_non_empty"], 1)

            dpo_rows = [
                json.loads(line)
                for line in (out_dir / "v12_dpo.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            eval_row, rewind_row = dpo_rows
            self.assertEqual(eval_row["source"], "model_evals")
            self.assertEqual(eval_row["chosen_model"], "qwen4")
            self.assertEqual(eval_row["rejected_model"], "llama")
            self.assertTrue(eval_row["has_non_empty_rejected"])
            self.assertEqual(rewind_row["chosen_model"], "mlx-qwen")
            self.assertFalse(rewind_row["has_non_empty_rejected"])

    def test_cli_prepare_v12_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = self._make_export(
                tmp, sft=self._sft_rows(), recovery=self._recovery_rows(), prefs=self._pref_rows()
            )
            out_dir = Path(tmp) / "cli_mix"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["flywheel", "prepare-v12", "--from-dir", str(export_dir), "--out", str(out_dir)])
            self.assertEqual(rc, 0)
            manifest = json.loads(buf.getvalue())
            self.assertEqual(manifest["sft_total"], 2)
            self.assertEqual(manifest["skipped_bloated"], 1)
            self.assertEqual(manifest["dpo_total"], 2)
            self.assertTrue((out_dir / "v12_sft.jsonl").is_file())
            self.assertTrue((out_dir / "v12_dpo.jsonl").is_file())
            self.assertTrue((out_dir / "v12_mix_manifest.json").is_file())

            out_dir2 = Path(tmp) / "cli_mix2"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(
                    [
                        "flywheel",
                        "prepare-v12",
                        "--from-dir",
                        str(export_dir),
                        "--out",
                        str(out_dir2),
                        "--max-turn-tokens",
                        "10",
                        "--no-recovery-sft",
                    ]
                )
            self.assertEqual(rc2, 0)
            manifest2 = json.loads(buf2.getvalue())
            self.assertEqual(manifest2["sft_from_verified"], 0)
            self.assertEqual(manifest2["skipped_bloated"], 2)
            self.assertEqual(manifest2["sft_total"], 0)


class TestMemoryExportImport(unittest.TestCase):
    """Round-trip export -> import of Continual Memory facts across local stores and live servers."""

    @staticmethod
    def _remember_all(path, facts):
        for fact in facts:
            argv = ["memory", "--memory-path", str(path)]
            if fact.get("project"):
                argv += ["--project", fact["project"]]
            argv += ["remember", "--entity", fact["entity"], "--attribute", fact["attribute"], "--value", fact["value"]]
            rc = main(argv)
            assert rc == 0

    @staticmethod
    def _facts_of(store_items):
        return sorted(
            (i["entity"], i["attribute"], i["value"], tuple(sorted(i.get("aliases") or [])), i.get("project", ""))
            for i in store_items
        )

    FACTS = [
        {"entity": "Mac1", "attribute": "runtime", "value": "MLX M3 Ultra"},
        {"entity": "GeoFieldLM", "attribute": "checkpoint", "value": "v2",
         "aliases": ["gflm"], "project": "geofield"},
        {"entity": "Mac2", "attribute": "runtime", "value": "local MLX"},
    ]

    def test_local_memory_path_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src_mem.json"
            dst = Path(tmp) / "dst_mem.json"
            backup = Path(tmp) / "backup.json"

            self._remember_all(src, self.FACTS)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["memory", "--memory-path", str(src), "export", "--out", str(backup)])
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["exported"], 3)
            self.assertTrue(backup.is_file())

            payload = json.loads(backup.read_text(encoding="utf-8"))
            self.assertEqual(sorted(payload.keys()), ["facts"])
            self.assertEqual(len(payload["facts"]), 3)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["memory", "--memory-path", str(dst), "import", "--in", str(backup)])
            self.assertEqual(rc2, 0)
            summary2 = json.loads(buf2.getvalue())
            self.assertEqual(summary2["imported"], 3)
            self.assertEqual(summary2["added"], 3)
            self.assertEqual(summary2["total"], 3)

            src_facts = self._facts_of(json.loads(src.read_text(encoding="utf-8")))
            dst_facts = self._facts_of(json.loads(dst.read_text(encoding="utf-8")))
            self.assertEqual(src_facts, dst_facts)
            self.assertEqual(len(dst_facts), 3)

    def test_live_server_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_mem = Path(tmp) / "server_a_mem.json"
            dst_mem = Path(tmp) / "server_b_mem.json"
            backup = Path(tmp) / "sync.json"

            server_a = create_server(ServerConfig(backend="mock", model_id="mem-a", host="127.0.0.1", port=0, memory_path=str(src_mem)))
            server_b = create_server(ServerConfig(backend="mock", model_id="mem-b", host="127.0.0.1", port=0, memory_path=str(dst_mem)))
            threads = []
            try:
                for srv in (server_a, server_b):
                    t = threading.Thread(target=srv.serve_forever, daemon=True)
                    t.start()
                    threads.append(t)
                url_a = f"http://127.0.0.1:{server_a.server_address[1]}"
                url_b = f"http://127.0.0.1:{server_b.server_address[1]}"

                for fact in self.FACTS:
                    code, _, res = _http_json("POST", f"{url_a}/geofield/remember", fact)
                    self.assertEqual(code, 200)
                    self.assertEqual(res["added"], 1)

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = main(["memory", "--server-url", url_a, "export", "--out", str(backup)])
                self.assertEqual(rc, 0)
                self.assertEqual(json.loads(buf.getvalue())["exported"], 3)

                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = main(["memory", "--server-url", url_b, "import", "--in", str(backup)])
                self.assertEqual(rc2, 0)
                summary2 = json.loads(buf2.getvalue())
                self.assertEqual(summary2["imported"], 3)
                self.assertEqual(summary2["added"], 3)
                self.assertEqual(summary2["total"], 3)

                _, _, status_a = _http_json("GET", f"{url_a}/geofield/memory")
                _, _, status_b = _http_json("GET", f"{url_b}/geofield/memory")
                self.assertEqual(status_b["total"], 3)
                self.assertEqual(self._facts_of(status_a["items"]), self._facts_of(status_b["items"]))
            finally:
                server_a.shutdown()
                server_a.server_close()
                server_b.shutdown()
                server_b.server_close()


class TestTwoTierCascadeAndVoteEndpoint(unittest.TestCase):
    def test_detect_repeat_tool_failures_and_reset(self):
        from lumi_geofield.mlx_server import detect_repeat_tool_failures

        msgs_fail2 = [
            {"role": "user", "content": "Fix bug"},
            {"role": "tool", "content": "AssertionError: expected 3 got 2 (exit code: 1)"},
            {"role": "assistant", "content": "Trying again"},
            {"role": "tool", "content": "FAILED tests/test_x.py::test_a - exit code: 1"},
        ]
        self.assertEqual(detect_repeat_tool_failures(msgs_fail2), 2)

        msgs_recovered = [
            *msgs_fail2,
            {"role": "tool", "content": "5 passed in 0.42s (exit code: 0)"},
        ]
        self.assertEqual(detect_repeat_tool_failures(msgs_recovered), 0)

    def test_two_tier_cascade_explicit_auto_escalate_fallback_and_vote(self):
        fast_up = create_server(ServerConfig(backend="mock", model_id="geofield-qwen4-v15-fast", host="127.0.0.1", port=0))
        front_up = create_server(ServerConfig(backend="mock", model_id="geofield-kimi-v1-336e", host="127.0.0.1", port=0))
        f_port = fast_up.server_address[1]
        k_port = front_up.server_address[1]
        for srv in (fast_up, front_up):
            threading.Thread(target=srv.serve_forever, daemon=True).start()

        proxy = create_server(
            ServerConfig(
                backend="proxy",
                upstream=f"http://127.0.0.1:{f_port}/v1",
                pin_model="geofield-qwen4-v15-fast",
                frontier_upstream=f"http://127.0.0.1:{k_port}/v1",
                frontier_model="geofield-kimi-v1-336e",
                escalate_after_failures=2,
                host="127.0.0.1",
                port=0,
            )
        )
        p_port = proxy.server_address[1]
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{p_port}"

            # 1. Normal turn -> Fast tier
            code, hdrs, resp = _http_json(
                "POST",
                f"{base}/v1/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(resp["model"], "geofield-qwen4-v15-fast")
            self.assertEqual(hdrs.get("X-GeoField-Routed-Tier"), "fast")

            # 2. Explicit Frontier via model name -> Frontier tier
            code, hdrs, resp = _http_json(
                "POST",
                f"{base}/v1/chat/completions",
                {"model": "geofield-kimi-v1-336e", "messages": [{"role": "user", "content": "design architecture"}]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(resp["model"], "geofield-kimi-v1-336e")
            self.assertEqual(hdrs.get("X-GeoField-Routed-Tier"), "frontier")
            self.assertEqual(hdrs.get("X-GeoField-Escalation-Reason"), "explicit")

            # 3. 2 consecutive failing tool observations -> GEAR_STRATEGY auto-escalation!
            code, hdrs, resp = _http_json(
                "POST",
                f"{base}/v1/chat/completions",
                {
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": "fix rust build"},
                        {"role": "tool", "content": "error[E0382]: borrow of moved value"},
                        {"role": "assistant", "content": "retrying"},
                        {"role": "tool", "content": "error[E0505]: cannot move out of borrowed"},
                    ],
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(resp["model"], "geofield-kimi-v1-336e")
            self.assertEqual(hdrs.get("X-GeoField-Routed-Tier"), "frontier")
            self.assertEqual(hdrs.get("X-GeoField-Escalation-Reason"), "repeat_failure_2")

            # 4. POST /geofield/vote uses GEAR_STRATEGY repeat-fault adaptive voting
            _http_json("POST", f"{base}/geofield/outcome", {"source": "flaky_tool", "ok": False})
            _http_json("POST", f"{base}/geofield/outcome", {"source": "flaky_tool", "ok": False})
            _http_json("POST", f"{base}/geofield/outcome", {"source": "verified_test", "ok": True})
            code, _, vres = _http_json(
                "POST",
                f"{base}/geofield/vote",
                {
                    "votes": [
                        {"source": "flaky_tool", "value": "bad_patch"},
                        {"source": "verified_test", "value": "good_patch"},
                    ],
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(vres["winner"], "good_patch")

            # 5. Frontier offline -> graceful fallback to Fast tier (zero crash!)
            front_up.shutdown()
            front_up.server_close()
            code, hdrs, resp = _http_json(
                "POST",
                f"{base}/v1/chat/completions",
                {"model": "geofield-kimi-v1-336e", "messages": [{"role": "user", "content": "fallback check"}]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(resp["model"], "geofield-qwen4-v15-fast")
            self.assertEqual(hdrs.get("X-GeoField-Routed-Tier"), "fast")
            self.assertEqual(hdrs.get("X-GeoField-Escalation-Reason"), "frontier_fallback")

            # 6. /health reports cascade counters
            code, _, h = _http_json("GET", f"{base}/health")
            self.assertEqual(code, 200)
            self.assertTrue(h["geofield_cascade"]["frontier_configured"])
            self.assertEqual(h["geofield_cascade"]["auto_escalations"], 1)
            self.assertEqual(h["geofield_cascade"]["frontier_fallbacks"], 1)
        finally:
            proxy.shutdown()
            proxy.server_close()
            fast_up.shutdown()
            fast_up.server_close()


if __name__ == "__main__":
    unittest.main()
