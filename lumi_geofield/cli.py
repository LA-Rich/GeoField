"""Unified CLI for Lumi × GeoField (serving, continual memory, flywheel, and pack install)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import urllib.request
from typing import Any

from .flywheel import (
    collect_flywheel_stats,
    export_flywheel_datasets,
    format_flywheel_report,
    prepare_v12_training_mix,
    resolve_state_home,
)
from .memory_gate import GeoFieldMemoryGate
from .mlx_server import ServerConfig, create_server


PACK_SOURCE_DIR = Path(__file__).resolve().parent / "pack"


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def _cmd_serve(args: argparse.Namespace) -> int:
    default_max_tokens = args.max_tokens
    if default_max_tokens is None:
        default_max_tokens = 16384 if args.backend == "mlx-vlm" else 4096

    cfg = ServerConfig(
        backend=args.backend,
        model=args.model or "",
        model_id=args.model_id or "",
        upstream=args.upstream or "",
        upstream_api_key=args.upstream_api_key or os.environ.get("GEOFIELD_UPSTREAM_API_KEY", ""),
        pin_model=args.pin_model or "",
        host=args.host,
        port=args.port,
        memory_path=args.memory_path or "",
        geofield_v7=bool(args.geofield_v7),
        context_window=args.context_window,
        default_max_tokens=default_max_tokens,
        auto_inject_memory=not args.no_auto_memory,
        api_key=args.api_key or os.environ.get("GEOFIELD_API_KEY", ""),
        upstream_port=args.upstream_port,
        python_bin=args.python_bin or "",
        draft_model=args.draft_model or "",
        draft_kind=args.draft_kind,
        thinking_budget=args.thinking_budget if args.thinking_budget > 0 else None,
        reasoning_effort=args.reasoning_effort,
        apc=not args.no_apc,
        apc_disk=not args.no_apc_disk,
        apc_memory_max_gb=args.apc_memory_max_gb,
        upstream_log=args.upstream_log or "",
        frontier_upstream=args.frontier_upstream or os.environ.get("GEOFIELD_FRONTIER_UPSTREAM", ""),
        frontier_api_key=args.frontier_api_key or os.environ.get("GEOFIELD_FRONTIER_API_KEY", ""),
        frontier_model=args.frontier_model or os.environ.get("GEOFIELD_FRONTIER_MODEL", ""),
        escalate_after_failures=args.escalate_after_failures,
    )
    server = create_server(cfg)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except (ValueError, OSError):
        pass

    model_label = server.backend.model_id if server.backend else (cfg.pin_model or cfg.model_id or cfg.upstream)
    extra_lines = ""
    if cfg.pin_model:
        extra_lines += f"  Pinned Model:     {cfg.pin_model}\n"
    if server.supervisor is not None:
        up_h = server.supervisor.fetch_health()
        extra_lines += (
            f"  Upstream Worker:  {server.supervisor.upstream_base} (PID {server.supervisor.proc.pid if server.supervisor.proc else '?'})\n"
            f"  APC Prefix Cache: {'ON' if up_h.get('apc_enabled') else 'OFF'} (disk={'ON' if cfg.apc_disk else 'OFF'})\n"
            f"  Default Effort:   {cfg.reasoning_effort} (max_tokens={cfg.default_max_tokens}, draft={cfg.draft_kind})\n"
        )
    print(
        f"GeoField MLX Server listening on http://{cfg.host}:{cfg.port}\n"
        f"  Backend:          {cfg.backend}\n"
        f"  Model / Upstream: {model_label}\n"
        f"{extra_lines}"
        f"  GeoField v7 KV:   {'ON' if cfg.geofield_v7 else 'OFF'}\n"
        f"  Continual Memory: {cfg.memory_path or '(in-memory)'} "
        f"({server.memory_gate.status()['total']} facts loaded)\n"
        f"  OpenAI Base URL:  http://{cfg.host}:{cfg.port}/v1",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down GeoField MLX Server...", flush=True)
    finally:
        server.server_close()
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    use_server = bool(args.server_url and not args.memory_path)
    base = (args.server_url or "").rstrip("/")

    if args.mem_action == "remember":
        payload: dict[str, Any] = {
            "entity": args.entity,
            "attribute": args.attribute,
            "value": args.value,
        }
        if args.alias:
            payload["aliases"] = list(args.alias)
        if args.project:
            payload["project"] = args.project
        if use_server:
            res = _http_json("POST", f"{base}/geofield/remember", payload)
        else:
            gate = GeoFieldMemoryGate(persist_path=args.memory_path)
            res = gate.remember(payload)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mem_action == "recall":
        if use_server:
            payload = {"query": args.query}
            if args.project:
                payload["project"] = args.project
            res = _http_json("POST", f"{base}/geofield/recall", payload)
        else:
            gate = GeoFieldMemoryGate(persist_path=args.memory_path)
            res = gate.recall(args.query, project=args.project or "")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mem_action == "forget":
        payload = {"all": True} if args.all else {"entity": args.entity or "", "attribute": args.attribute or ""}
        if use_server:
            res = _http_json("POST", f"{base}/geofield/forget", payload)
        else:
            gate = GeoFieldMemoryGate(persist_path=args.memory_path)
            res = gate.forget(payload)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mem_action == "status":
        if use_server:
            res = _http_json("GET", f"{base}/geofield/memory")
        else:
            gate = GeoFieldMemoryGate(persist_path=args.memory_path)
            res = gate.status(project=args.project or "")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mem_action == "export":
        if use_server:
            res = _http_json("GET", f"{base}/geofield/memory")
            facts = res.get("items") or []
        else:
            gate = GeoFieldMemoryGate(persist_path=args.memory_path)
            facts = gate.status().get("items") or []
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        tmp_path.write_text(json.dumps({"facts": facts}, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, out_path)
        print(json.dumps({"ok": True, "exported": len(facts), "out": str(out_path)}, indent=2, ensure_ascii=False))
        return 0

    if args.mem_action == "import":
        in_path = Path(args.inp).expanduser()
        facts = json.loads(in_path.read_text(encoding="utf-8")).get("facts") or []
        added = updated = total = 0
        for fact in facts:
            if use_server:
                res = _http_json("POST", f"{base}/geofield/remember", fact)
            else:
                gate = GeoFieldMemoryGate(persist_path=args.memory_path)
                res = gate.remember(fact)
            added += int(res.get("added") or 0)
            updated += int(res.get("updated") or 0)
            total = int(res.get("total") or total)
        print(
            json.dumps(
                {"ok": True, "imported": len(facts), "added": added, "updated": updated, "total": total},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    return 1


def _cmd_flywheel(args: argparse.Namespace) -> int:
    homes = args.state_home if args.state_home else None
    if args.fw_action == "stats":
        stats = collect_flywheel_stats(
            state_home=homes,
            model_filter=args.model_filter or "",
            project_filter=args.project_filter or "",
            runs_dir=args.runs_dir,
        )
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    if args.fw_action == "report":
        stats = collect_flywheel_stats(
            state_home=homes,
            model_filter=args.model_filter or "",
            project_filter=args.project_filter or "",
            runs_dir=args.runs_dir,
        )
        if args.json:
            print(json.dumps(stats, indent=2, ensure_ascii=False))
        else:
            print(
                format_flywheel_report(
                    stats,
                    target_gold_sft=args.target_gold_sft,
                    target_recovery=args.target_recovery,
                    target_preferences=args.target_preferences,
                )
            )
        return 0

    if args.fw_action == "export":
        mf = export_flywheel_datasets(
            out_dir=args.out,
            state_home=homes,
            verified_only=not args.include_silver,
            model_filter=args.model_filter or "",
            project_filter=args.project_filter or "",
            runs_dir=args.runs_dir,
            max_turn_tokens=args.max_turn_tokens,
        )
        print(json.dumps(mf, indent=2, ensure_ascii=False))
        return 0

    if args.fw_action == "prepare-v12":
        manifest = prepare_v12_training_mix(
            export_dir=args.from_dir,
            out_dir=args.out,
            max_turn_tokens=args.max_turn_tokens,
            include_recovery_as_sft=not args.no_recovery_sft,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0

    return 1


def install_capability_pack(
    *,
    target_dir: str | Path | None = None,
    remote_host: str = "",
) -> Path | str:
    """Copy ``lumi_geofield/pack`` cleanly (no caches) to local ``~/.lumi/packs/geofield`` or a remote Mac."""
    if not PACK_SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"Pack source directory missing: {PACK_SOURCE_DIR}")

    if remote_host:
        remote_target = f"{remote_host}:~/.lumi/packs/geofield/"
        subprocess.run(["ssh", remote_host, "mkdir -p ~/.lumi/packs/geofield"], check=True)
        subprocess.run(
            [
                "rsync",
                "-av",
                "--delete",
                "--exclude=__pycache__",
                "--exclude=*.pyc",
                "--exclude=.DS_Store",
                f"{PACK_SOURCE_DIR}/",
                remote_target,
            ],
            check=True,
        )
        return remote_target

    dest = Path(target_dir).expanduser().resolve() if target_dir else (Path.home() / ".lumi" / "packs" / "geofield")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        PACK_SOURCE_DIR,
        dest,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
    )
    return dest


def _cmd_install_pack(args: argparse.Namespace) -> int:
    installed = install_capability_pack(target_dir=args.target, remote_host=args.remote_host or "")
    print(
        f"Installed GeoField Lumi Capability Pack to: {installed}\n"
        "Next step in Lumi:\n"
        "  1. Open Settings -> Extensions -> Capability packs -> Approve 'GeoField Memory & Flywheel'\n"
        "  2. Open Settings -> Extensions -> Extension settings -> set GeoField Server URL\n"
        "  3. Open Settings -> Models -> Add a model -> point to http://<server>:8899/v1 (keep_reasoning=on)"
    )
    return 0


def run_doctor(
    *,
    server_url: str = "http://127.0.0.1:8899",
    state_home: str | Path | None = None,
    timeout: float = 3.0,
) -> dict[str, Any]:
    """Fast, read-only local health diagnostic. Never raises on missing server or files."""
    root = resolve_state_home(state_home)
    base = server_url.rstrip("/")

    # 1. Server reachability + capability telemetry from /health
    server: dict[str, Any] = {
        "reachable": False,
        "error": None,
        "backend": None,
        "model": None,
        "pin_model": None,
        "apc_enabled": None,
        "memory_facts": None,
    }
    try:
        req = urllib.request.Request(f"{base}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            payload = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
        if status == 200 and payload.get("status") == "ok":
            server.update(
                reachable=True,
                backend=payload.get("backend"),
                model=payload.get("model"),
                pin_model=payload.get("pin_model"),
                apc_enabled=(payload.get("upstream") or {}).get("apc_enabled"),
                memory_facts=(payload.get("geofield_memory") or {}).get("total"),
            )
        else:
            server["error"] = f"unexpected health response (HTTP {status}, status={payload.get('status')!r})"
    except Exception as exc:  # unreachable, refused, timeout, bad JSON -> report, never crash
        server["error"] = f"{type(exc).__name__}: {exc}"

    # 2. Capability pack installed under <state_home>/packs/geofield
    pack_manifest = root / "packs" / "geofield" / "lumi-pack.json"
    pack_installed = pack_manifest.is_file()

    # 3+4. settings.json: pack approvals and GeoField connections
    settings: dict[str, Any] = {}
    settings_error: str | None = None
    settings_path = root / "settings.json"
    if settings_path.is_file():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except Exception as exc:
            settings_error = f"{type(exc).__name__}: {exc}"
    else:
        settings_error = f"settings file missing: {settings_path}"

    approvals = (settings.get("plugins") or {}).get("geofield", {}).get("approvals")
    entries = approvals.values() if isinstance(approvals, dict) else (approvals if isinstance(approvals, list) else [])
    approvals_enabled = sum(1 for e in entries if isinstance(e, dict) and e.get("enabled") is True)
    pack_approved = approvals_enabled > 0

    connections: list[str] = []
    for conn in settings.get("connections") or []:
        if not isinstance(conn, dict):
            continue
        conn_base = str(conn.get("base_url") or "").rstrip("/")
        if conn_base and (conn_base == base or conn_base.startswith(base + "/") or ":8899" in conn_base):
            conn_id = conn.get("id")
            if conn_id:
                connections.append(str(conn_id))

    return {
        "ok": bool(server["reachable"] and pack_installed and pack_approved),
        "server_url": server_url,
        "server_reachable": server["reachable"],
        "server": server,
        "pack_installed": pack_installed,
        "pack_manifest": str(pack_manifest),
        "pack_approved": pack_approved,
        "approvals_enabled": approvals_enabled,
        "lumi_connections": connections,
        "state_home": str(root),
        "settings_error": settings_error,
    }


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(server_url=args.server_url, state_home=args.state_home, timeout=args.timeout)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="lumi_geofield", description="Lumi × GeoField MLX Server, Memory Gate & Flywheel")
    sub = ap.add_subparsers(dest="command", required=True)

    # serve
    p_srv = sub.add_parser("serve", help="Start the local MLX / Proxy GeoField server with Continual Memory Gate")
    p_srv.add_argument("--backend", choices=["mlx-lm", "mlx-vlm", "geofield-mlx", "proxy", "mock"], default="mlx-lm")
    p_srv.add_argument("--model", default="", help="MLX model ID or local checkpoint directory")
    p_srv.add_argument("--model-id", default="", help="Display model ID advertised on /v1/models")
    p_srv.add_argument("--upstream", default="", help="Upstream OpenAI base URL for --backend proxy (e.g. http://127.0.0.1:8898/v1)")
    p_srv.add_argument("--upstream-api-key", default="", help="Optional bearer key for upstream proxy server")
    p_srv.add_argument("--pin-model", default="", help="Rewrite forwarded 'model' to this pinned ID/path in proxy/mlx-vlm mode to prevent accidental model swaps")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8899)
    p_srv.add_argument("--memory-path", default="data/geofield_memory.json")
    p_srv.add_argument("--geofield-v7", action="store_true", help="Enable GeoField v7 Two-Tier O(1) GPU KV cache on mlx-lm")
    p_srv.add_argument("--context-window", type=int, default=131072)
    p_srv.add_argument("--max-tokens", type=int, default=None, help="Default max output tokens (defaults to 16384 for mlx-vlm, 4096 otherwise)")
    p_srv.add_argument("--no-auto-memory", action="store_true", help="Disable automatic memory injection on /v1/chat/completions")
    p_srv.add_argument("--api-key", default="", help="Optional bearer key required by clients")
    # Unified --backend mlx-vlm options
    p_srv.add_argument("--upstream-port", type=int, default=0, help="Internal port for supervised mlx_vlm worker (default: port - 1)")
    p_srv.add_argument("--python-bin", default="", help="Python binary with mlx-vlm installed (defaults to ~/.venvs/geofield-mlx/bin/python)")
    p_srv.add_argument("--draft-model", default="", help="Speculative drafter path for mlx-vlm (defaults to --model when --draft-kind mtp)")
    p_srv.add_argument("--draft-kind", choices=["mtp", "dflash", "eagle3", "none"], default="mtp", help="Speculative drafter family for mlx-vlm")
    p_srv.add_argument("--thinking-budget", type=int, default=1536, help="Thinking token budget for mlx-vlm (0 disables)")
    p_srv.add_argument("--reasoning-effort", choices=["xhigh", "high", "low", "off"], default="low", help="Default Qwen4 reasoning_effort when request omits one")
    p_srv.add_argument("--no-apc", action="store_true", help="Disable Automatic Prefix Caching (APC) on mlx-vlm")
    p_srv.add_argument("--no-apc-disk", action="store_true", help="Disable APC disk persistence tier (keep RAM-only APC)")
    p_srv.add_argument("--apc-memory-max-gb", type=float, default=None, help="Optional RAM cap (GiB) for APC prefix cache")
    p_srv.add_argument("--upstream-log", default="", help="Optional log file path for supervised mlx-vlm stdout/stderr")
    p_srv.add_argument("--frontier-upstream", default="", help="Optional Frontier Tier OpenAI base URL (e.g. http://127.0.0.1:8080/v1 for GeoField-Kimi-v1)")
    p_srv.add_argument("--frontier-model", default="", help="Optional model ID to forward to the Frontier Tier server")
    p_srv.add_argument("--frontier-api-key", default="", help="Optional API key for the Frontier Tier server")
    p_srv.add_argument("--escalate-after-failures", type=int, default=2, help="Auto-escalate to Frontier Tier after N consecutive failing tool/test turns (0 disables)")
    p_srv.set_defaults(func=_cmd_serve)

    # memory
    p_mem = sub.add_parser("memory", help="Read/write the GeoField 40 KB Continual Memory Gate")
    p_mem.add_argument("--server-url", default="http://127.0.0.1:8899", help="Running GeoField server URL")
    p_mem.add_argument("--memory-path", default="", help="Operate directly on a local JSON store file instead of HTTP")
    p_mem.add_argument("--project", default="", help="Optional project scope")
    m_sub = p_mem.add_subparsers(dest="mem_action", required=True)

    m_rem = m_sub.add_parser("remember", help="Store or atomically update a fact")
    m_rem.add_argument("--entity", required=True)
    m_rem.add_argument("--attribute", required=True)
    m_rem.add_argument("--value", required=True)
    m_rem.add_argument("--alias", action="append", default=[])
    m_rem.set_defaults(func=_cmd_memory)

    m_rec = m_sub.add_parser("recall", help="Query memory with confidence gating")
    m_rec.add_argument("query")
    m_rec.set_defaults(func=_cmd_memory)

    m_fgt = m_sub.add_parser("forget", help="Remove an entity/attribute or clear all")
    m_fgt.add_argument("--entity", default="")
    m_fgt.add_argument("--attribute", default="")
    m_fgt.add_argument("--all", action="store_true")
    m_fgt.set_defaults(func=_cmd_memory)

    m_st = m_sub.add_parser("status", help="Inspect stored facts and telemetry")
    m_st.set_defaults(func=_cmd_memory)

    m_exp = m_sub.add_parser("export", help="Export memory facts to a JSON backup file (atomic write)")
    m_exp.add_argument("--out", required=True, help="Destination JSON file path")
    m_exp.set_defaults(func=_cmd_memory)

    m_imp = m_sub.add_parser("import", help="Import memory facts from a JSON backup file via remember")
    m_imp.add_argument("--in", dest="inp", required=True, help="Source JSON backup file path")
    m_imp.set_defaults(func=_cmd_memory)

    # flywheel
    p_fw = sub.add_parser("flywheel", help="Inspect and export scrubbed training datasets from Lumi sessions")
    p_fw.add_argument(
        "--state-home",
        action="append",
        default=None,
        help="Path to Lumi state dir (repeatable to merge e.g. Mac 1 + Mac 2; defaults to ~/.lumi or ~/.resonant)",
    )
    p_fw.add_argument("--model-filter", default="", help="Substring filter on model/backend name")
    p_fw.add_argument("--project-filter", default="", help="Substring filter on project path/hash")
    fw_sub = p_fw.add_subparsers(dest="fw_action", required=True)

    fw_st = fw_sub.add_parser("stats", help="Summarize available sessions, recoveries, and preferences")
    fw_st.add_argument("--runs-dir", default=None, help="Optional directory of headless 'lumi run' JSON/JSONL outputs to ingest")
    fw_st.set_defaults(func=_cmd_flywheel)

    fw_rp = fw_sub.add_parser("report", help="Human-readable dataset readiness summary for v12 training")
    fw_rp.add_argument("--runs-dir", default=None, help="Optional directory of headless 'lumi run' JSON/JSONL outputs to ingest")
    fw_rp.add_argument("--json", action="store_true", help="Emit raw stats JSON instead of the formatted report")
    fw_rp.add_argument("--target-gold-sft", type=int, default=15, help="Target count of gold_verified SFT sessions (default 15)")
    fw_rp.add_argument("--target-recovery", type=int, default=30, help="Target count of recovery pairs (default 30)")
    fw_rp.add_argument("--target-preferences", type=int, default=20, help="Target count of preference pairs (default 20)")
    fw_rp.set_defaults(func=_cmd_flywheel)

    fw_ex = fw_sub.add_parser("export", help="Export scrubbed, deduplicated JSONL datasets")
    fw_ex.add_argument("--out", default="data/lumi_flywheel", help="Output directory for JSONL files + manifest.json")
    fw_ex.add_argument("--include-silver", action="store_true", help="Include clean non-test-verified sessions in sft_verified.jsonl")
    fw_ex.add_argument("--runs-dir", default=None, help="Optional directory of headless 'lumi run' JSON/JSONL outputs to ingest")
    fw_ex.add_argument("--max-turn-tokens", type=int, default=None, help="Optional cap on estimated tokens per assistant turn (filters bloated SFT trajectories)")
    fw_ex.set_defaults(func=_cmd_flywheel)

    fw_pv = fw_sub.add_parser("prepare-v12", help="Build the v12 SFT + DPO training mix from an export directory")
    fw_pv.add_argument("--from-dir", dest="from_dir", required=True, help="Directory containing sft_verified.jsonl / recovery_pairs.jsonl / preference_pairs.jsonl")
    fw_pv.add_argument("--out", required=True, help="Output directory for v12_sft.jsonl, v12_dpo.jsonl, and v12_mix_manifest.json")
    fw_pv.add_argument("--max-turn-tokens", type=int, default=2000, help="Cap on estimated tokens per assistant turn for SFT rows (default 2000)")
    fw_pv.add_argument("--no-recovery-sft", action="store_true", help="Skip converting recovery pairs into focused recovery SFT examples")
    fw_pv.set_defaults(func=_cmd_flywheel)

    # install-pack
    p_inst = sub.add_parser("install-pack", help="Install the GeoField Lumi Capability Pack v2 locally or to Mac 2")
    p_inst.add_argument("--target", default=None, help="Override local target directory (default ~/.lumi/packs/geofield)")
    p_inst.add_argument("--remote-host", default="", help="Optional SSH host (e.g. mac2) to rsync pack to ~/.lumi/packs/geofield")
    p_inst.set_defaults(func=_cmd_install_pack)

    # doctor
    p_doc = sub.add_parser("doctor", help="Fast read-only local health diagnostic (JSON report, exit 0 if all critical checks pass)")
    p_doc.add_argument("--server-url", default="http://127.0.0.1:8899", help="Running GeoField server URL")
    p_doc.add_argument("--state-home", default=None, help="Path to Lumi state dir (defaults to ~/.lumi or ~/.resonant)")
    p_doc.add_argument("--timeout", type=float, default=3.0, help="Per-request timeout in seconds for the health probe")
    p_doc.set_defaults(func=_cmd_doctor)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
