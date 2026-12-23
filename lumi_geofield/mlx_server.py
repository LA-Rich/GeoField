"""Local Apple Silicon MLX & Proxy Server for Lumi × GeoField.

Exposes:
  - OpenAI-compatible ``GET /v1/models`` and ``POST /v1/chat/completions`` (SSE streaming + non-streaming)
  - ``GET /health`` with GeoField capability & memory telemetry
  - GeoField 40 KB Continual Memory Gate (wire-compatible with ``geofield_llamacpp/server-geofield-memory.h``):
      - ``POST /geofield/remember``
      - ``POST /geofield/forget``
      - ``POST /geofield/recall``
      - ``GET  /geofield/memory``

Backends:
  - ``mlx-lm``:       Native Apple Silicon MLX inference (Qwen4-GeoField / Qwen3.5 / any MLX LM),
                      with optional ``--geofield-v7`` Two-Tier O(1) GPU KV cache.
  - ``geofield-mlx``: Native from-scratch GeoField-H / v4 / v5 MLX checkpoints (O(1) GPU state).
  - ``proxy``:        Zero-reload Continual Memory & reasoning middleware in front of an existing
                      local server (oMLX, mlx-vlm, llama-server).
  - ``mock``:         Deterministic zero-weight backend for automated tests and smoke checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Iterator

from .memory_gate import GeoFieldMemoryGate
from .tool_parser import ThinkStreamSplitter, parse_assistant_output

SERVER_VERSION = "geofield-mlx/0.1.0"
MAX_REQUEST_BYTES = 32 * 1024 * 1024


@dataclass
class ServerConfig:
    backend: str = "mlx-lm"  # mlx-lm | mlx-vlm | geofield-mlx | proxy | mock
    model: str = ""
    model_id: str = ""
    upstream: str = ""
    upstream_api_key: str = ""
    pin_model: str = ""
    host: str = "127.0.0.1"
    port: int = 8899
    memory_path: str = ""
    geofield_v7: bool = False
    context_window: int = 131072
    default_max_tokens: int = 4096
    auto_inject_memory: bool = True
    api_key: str = ""
    # Unified --backend mlx-vlm supervisor options
    upstream_port: int = 0
    python_bin: str = ""
    draft_model: str = ""
    draft_kind: str = "mtp"  # mtp | dflash | eagle3 | none
    thinking_budget: int | None = 1536
    reasoning_effort: str = "low"  # xhigh | high | low | off
    apc: bool = True
    apc_disk: bool = True
    apc_memory_max_gb: float | None = None
    trust_remote_code: bool = True
    upstream_log: str = ""
    ready_timeout_s: float = 300.0
    # Two-Tier Fast (Qwen4) + Frontier (GeoField-Kimi-v1) Smart Cascade
    frontier_upstream: str = ""
    frontier_api_key: str = ""
    frontier_model: str = ""
    escalate_after_failures: int = 2


_FAIL_MARKERS = (
    "traceback (most recent call last)",
    "assertionerror",
    "syntaxerror",
    "typeerror:",
    "referenceerror:",
    "error[e",
    "failed",
    "fail ",
    "exit code: 1",
    "exit code: 2",
    "returncode=1",
    "returncode=2",
    "test result: failed",
)
_PASS_MARKERS = (
    "test result: ok",
    "exit code: 0",
    "returncode=0",
    "all tests passed",
    " passed in ",
    "\nok\n",
)


def detect_repeat_tool_failures(messages: list[dict[str, Any]]) -> int:
    """Count consecutive trailing failing tool/test observations in a chat trajectory.

    Returns the streak of failing tool outputs since the last passing tool output,
    enabling GEAR_STRATEGY-style repeat-fault escalation from Fast (Qwen4) to
    Frontier (GeoField-Kimi-v1) only when the fast tier is genuinely stuck.
    """
    streak = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").lower()
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            text = "\n".join(
                str(part.get("text") or "") for part in raw_content if isinstance(part, dict)
            )
        else:
            text = str(raw_content or "")
        is_tool_obs = role == "tool" or (role == "user" and "<tool_response>" in text)
        if not is_tool_obs or not text.strip():
            continue
        low = text.lower()
        has_fail = any(m in low for m in _FAIL_MARKERS) or bool(msg.get("is_error"))
        has_pass = any(m in low for m in _PASS_MARKERS)
        if has_fail and not (has_pass and "0 failed" in low):
            streak += 1
        elif has_pass:
            streak = 0
    return streak


class BaseInferenceBackend:
    """Uniform streaming backend interface for the GeoField MLX server."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.model_id = cfg.model_id or cfg.model or f"geofield-{cfg.backend}"

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": self.model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "geofield-mlx",
                "context_window": self.cfg.context_window,
            }
        ]

    def generate_deltas(
        self,
        body: dict[str, Any],
        stop_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        """Yield normalized chunks: ``{"type": "text"|"reasoning"|"tool_call"|"done", ...}``."""
        raise NotImplementedError


class MockBackend(BaseInferenceBackend):
    """Deterministic backend for tests and offline verification."""

    def generate_deltas(
        self,
        body: dict[str, Any],
        stop_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        messages = body.get("messages") or []
        sys_text = ""
        user_text = ""
        for m in messages:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "system" and isinstance(m.get("content"), str):
                sys_text += m["content"] + "\n"
            elif m.get("role") == "user" and isinstance(m.get("content"), str):
                user_text = m["content"]

        if "[MOCK_TOOL]" in user_text:
            raw = (
                "<think>Checking requested tool call.</think>\n"
                "<tool_call>\n<function=file_read>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>"
            )
        else:
            mem_note = ""
            if "[GeoField Verified Continual Memory" in sys_text:
                lines = [ln.strip() for ln in sys_text.splitlines() if ln.strip().startswith("- ")]
                if lines:
                    mem_note = " Memory: " + "; ".join(lines)
            raw = f"<think>Analyzing user prompt.</think>Echo: {user_text}{mem_note}"

        splitter = ThinkStreamSplitter()
        for idx in range(0, len(raw), 16):
            if stop_event.is_set():
                break
            for chan, text in splitter.feed(raw[idx : idx + 16]):
                yield {"type": chan, "text": text}
        tail, calls = splitter.flush()
        for chan, text in tail:
            yield {"type": chan, "text": text}
        for call in calls:
            yield {"type": "tool_call", "tool_call": call}
        yield {
            "type": "done",
            "usage": {
                "prompt_tokens": max(1, (len(sys_text) + len(user_text)) // 4),
                "completion_tokens": max(1, len(raw) // 4),
                "total_tokens": max(2, (len(sys_text) + len(user_text) + len(raw)) // 4),
            },
        }


class _DedicatedGpuWorker:
    """Runs all MLX load + generation ops on one dedicated thread so MLX's default GPU stream stays bound."""

    def __init__(self, init_fn):
        self._jobs: queue.Queue[Any] = queue.Queue()
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._state: Any = None
        self._thread = threading.Thread(target=self._loop, args=(init_fn,), daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error

    def _loop(self, init_fn) -> None:
        try:
            self._state = init_fn()
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()
            return
        self._ready.set()

        while True:
            item = self._jobs.get()
            if item is None:
                return
            fn, out_q, stop_event = item
            try:
                for ev in fn(self._state, stop_event):
                    out_q.put(("ev", ev))
                    if stop_event.is_set():
                        break
            except BaseException as exc:
                out_q.put(("err", exc))
            finally:
                out_q.put(("eof", None))

    def stream(self, fn, stop_event: threading.Event) -> Iterator[dict[str, Any]]:
        out_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=256)
        self._jobs.put((fn, out_q, stop_event))
        while True:
            kind, payload = out_q.get()
            if kind == "ev":
                yield payload
            elif kind == "err":
                raise payload
            else:
                break


class MlxLmBackend(BaseInferenceBackend):
    """Native Apple Silicon MLX backend via ``mlx_lm`` with optional GeoField v7 cache."""

    def __init__(self, cfg: ServerConfig):
        super().__init__(cfg)
        if not cfg.model:
            raise ValueError("--model is required for --backend mlx-lm")

        def _init_gpu():
            import mlx.core as mx  # noqa: F401
            from mlx_lm import load, stream_generate
            from mlx_lm.sample_utils import make_sampler

            model, tokenizer = load(cfg.model)
            return {
                "model": model,
                "tokenizer": tokenizer,
                "stream_generate": stream_generate,
                "make_sampler": make_sampler,
            }

        self._worker = _DedicatedGpuWorker(_init_gpu)
        self.model = self._worker._state["model"]
        self.tokenizer = self._worker._state["tokenizer"]
        self.model_id = cfg.model_id or Path(cfg.model).name or cfg.model

    def _build_prompt(self, body: dict[str, Any], tokenizer: Any) -> str:
        messages = body.get("messages") or []
        tools = body.get("tools")
        reasoning_effort = str(body.get("reasoning_effort") or "").strip().lower()
        enable_thinking = reasoning_effort not in ("none", "off", "false", "0")

        if hasattr(tokenizer, "apply_chat_template"):
            sig = inspect.signature(tokenizer.apply_chat_template)
            kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if tools and "tools" in sig.parameters:
                kwargs["tools"] = tools
            if "enable_thinking" in sig.parameters:
                kwargs["enable_thinking"] = enable_thinking
            try:
                return tokenizer.apply_chat_template(messages, **kwargs)
            except Exception:
                kwargs.pop("enable_thinking", None)
                kwargs.pop("tools", None)
                return tokenizer.apply_chat_template(messages, **kwargs)

        lines: list[str] = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").capitalize()
            content = m.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                )
            lines.append(f"{role}: {content or ''}")
        lines.append("Assistant:")
        return "\n".join(lines)

    def _make_v7_prompt_cache(self, model: Any, tokenizer: Any) -> Any:
        if not self.cfg.geofield_v7:
            return None
        try:
            from geofield_distill.v7_twotier_cache import SharedLexicalBlockIndex, TwoTierNoPEBlockCache
            from mlx_lm.models.cache import ArraysCache

            lex = SharedLexicalBlockIndex(tokenizer)
            cache = []
            layers = getattr(getattr(model, "model", model), "layers", [])
            for layer in layers:
                if getattr(layer, "is_linear", False) or hasattr(layer, "linear_attn"):
                    cache.append(ArraysCache(size=2))
                else:
                    cache.append(TwoTierNoPEBlockCache(lexical_index=lex))
            return cache if cache else None
        except Exception:
            return None

    def generate_deltas(
        self,
        body: dict[str, Any],
        stop_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        def _run(st: dict[str, Any], stop: threading.Event):
            model = st["model"]
            tokenizer = st["tokenizer"]
            stream_generate = st["stream_generate"]
            make_sampler = st["make_sampler"]

            prompt = self._build_prompt(body, tokenizer)
            max_tokens = int(
                body.get("max_completion_tokens")
                or body.get("max_tokens")
                or self.cfg.default_max_tokens
            )
            temp = float(body.get("temperature", 0.6))
            top_p = float(body.get("top_p", 0.95))
            sampler = make_sampler(temp=temp, top_p=top_p)

            splitter = ThinkStreamSplitter()
            prompt_tokens = 0
            completion_tokens = 0

            gen_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "sampler": sampler,
            }
            v7_cache = self._make_v7_prompt_cache(model, tokenizer)
            if v7_cache is not None:
                sig = inspect.signature(stream_generate)
                if "prompt_cache" in sig.parameters:
                    gen_kwargs["prompt_cache"] = v7_cache

            for resp in stream_generate(model, tokenizer, **gen_kwargs):
                if stop.is_set():
                    break
                piece = getattr(resp, "text", "") or ""
                prompt_tokens = int(getattr(resp, "prompt_tokens", prompt_tokens) or prompt_tokens)
                completion_tokens = int(
                    getattr(resp, "generation_tokens", completion_tokens + 1) or (completion_tokens + 1)
                )
                for chan, text in splitter.feed(piece):
                    yield {"type": chan, "text": text}

            tail, calls = splitter.flush()
            for chan, text in tail:
                yield {"type": chan, "text": text}
            for call in calls:
                yield {"type": "tool_call", "tool_call": call}
            yield {
                "type": "done",
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

        yield from self._worker.stream(_run, stop_event)


class GeoFieldMlxNativeBackend(BaseInferenceBackend):
    """Native from-scratch GeoField-MLX Turbo GPU backend (O(1) constant GPU state)."""

    def __init__(self, cfg: ServerConfig):
        super().__init__(cfg)
        if not cfg.model:
            raise ValueError("--model is required for --backend geofield-mlx")

        def _init_gpu():
            import mlx.core as mx
            from geofield_mlx.chat import load_tokenizer, sample_next
            from geofield_mlx.fast_infer import GeoFieldTurboEngine, load_geofield_any

            model, kind, _, meta, qcfg = load_geofield_any(cfg.model)
            engine = GeoFieldTurboEngine(model, fuse=True)
            tok = load_tokenizer()
            return {
                "mx": mx,
                "sample_next": sample_next,
                "model": model,
                "kind": kind,
                "meta": meta,
                "qcfg": qcfg,
                "engine": engine,
                "tok": tok,
            }

        self._worker = _DedicatedGpuWorker(_init_gpu)
        self.model_id = cfg.model_id or Path(cfg.model).name

    def generate_deltas(
        self,
        body: dict[str, Any],
        stop_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        def _run(st: dict[str, Any], stop: threading.Event):
            mx = st["mx"]
            sample_next = st["sample_next"]
            engine = st["engine"]
            tok = st["tok"]

            messages = body.get("messages") or []
            parts: list[str] = []
            for m in messages:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "user").capitalize()
                content = m.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(f"{role}: {content.strip()}")
            prompt_text = "\n".join(parts) + "\nAssistant:"
            prompt_ids = [tok.bos_id()] + tok.encode(prompt_text)

            max_tokens = int(
                body.get("max_completion_tokens")
                or body.get("max_tokens")
                or min(1024, self.cfg.default_max_tokens)
            )
            temp = float(body.get("temperature", 0.6))
            top_p = float(body.get("top_p", 0.9))
            top_k = int(body.get("top_k", 40))

            splitter = ThinkStreamSplitter()
            gen_ids: list[int] = []
            prev_text = ""

            cache = engine.init_cache(batch_size=1)
            logits, _, cache = engine.prefill(prompt_ids, cache=cache)
            eos = tok.eos_id()
            for _ in range(max_tokens):
                if stop.is_set():
                    break
                nxt = sample_next(logits[0], temp=temp, top_p=top_p, top_k=top_k)
                if nxt == eos:
                    break
                gen_ids.append(nxt)
                full_text = tok.decode(gen_ids)
                if "\nUser:" in full_text:
                    break
                delta = full_text[len(prev_text) :]
                prev_text = full_text
                for chan, text in splitter.feed(delta):
                    yield {"type": chan, "text": text}
                logits, cache = engine.step(nxt, cache)
                mx.async_eval(logits, cache)
            mx.eval(cache)

            tail, calls = splitter.flush()
            for chan, text in tail:
                yield {"type": chan, "text": text}
            for call in calls:
                yield {"type": "tool_call", "tool_call": call}
            yield {
                "type": "done",
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(gen_ids),
                    "total_tokens": len(prompt_ids) + len(gen_ids),
                },
            }

        yield from self._worker.stream(_run, stop_event)


class MlxVlmSupervisor:
    """Supervises ``lumi_geofield.mlxvlm_qwen4_launcher`` on an internal port for ``--backend mlx-vlm``."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        if not cfg.model:
            raise ValueError("--model is required for --backend mlx-vlm")
        self.upstream_port = cfg.upstream_port or (cfg.port - 1 if cfg.port > 1024 else cfg.port + 1)
        self.upstream_base = f"http://{cfg.host}:{self.upstream_port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._last_health: dict[str, Any] = {}

    def _resolve_python(self) -> str:
        if self.cfg.python_bin:
            return str(Path(self.cfg.python_bin).expanduser())
        default_venv = Path.home() / ".venvs" / "geofield-mlx" / "bin" / "python"
        if default_venv.is_file():
            return str(default_venv)
        return sys.executable

    def build_command(self) -> tuple[list[str], dict[str, str]]:
        py = self._resolve_python()
        cmd = [
            py,
            "-m",
            "lumi_geofield.mlxvlm_qwen4_launcher",
            "--host",
            self.cfg.host,
            "--port",
            str(self.upstream_port),
            "--model",
            self.cfg.model,
            "--max-tokens",
            str(self.cfg.default_max_tokens),
        ]
        if self.cfg.trust_remote_code:
            cmd.append("--trust-remote-code")
        kind = (self.cfg.draft_kind or "").strip().lower()
        if kind and kind != "none":
            draft_model = self.cfg.draft_model or (self.cfg.model if kind == "mtp" else "")
            if draft_model:
                cmd.extend(["--draft-model", draft_model, "--draft-kind", kind])
        if self.cfg.thinking_budget is not None and self.cfg.thinking_budget > 0:
            cmd.extend(["--thinking-budget", str(self.cfg.thinking_budget)])

        env = os.environ.copy()
        repo_root = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        if repo_root not in existing_pp.split(os.pathsep):
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
        env["APC_ENABLED"] = "1" if self.cfg.apc else "0"
        env["APC_DISK_ENABLED"] = "1" if (self.cfg.apc and self.cfg.apc_disk) else "0"
        if self.cfg.apc and self.cfg.apc_memory_max_gb is not None:
            env["APC_MEMORY_MAX_GB"] = str(self.cfg.apc_memory_max_gb)
        effort = (self.cfg.reasoning_effort or "").strip().lower()
        if effort in ("xhigh", "high", "low", "off"):
            env["GEOFIELD_DEFAULT_REASONING_EFFORT"] = effort
        return cmd, env

    def start(self) -> dict[str, Any]:
        cmd, env = self.build_command()
        stdout_target: Any = None
        stderr_target: Any = subprocess.STDOUT
        if self.cfg.upstream_log:
            log_path = Path(self.cfg.upstream_log).expanduser()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = log_path.open("ab")
            stdout_target = self._log_fh
        else:
            stdout_target = None
            stderr_target = None

        self.proc = subprocess.Popen(cmd, env=env, stdout=stdout_target, stderr=stderr_target)
        deadline = time.monotonic() + max(5.0, float(self.cfg.ready_timeout_s))
        health_url = f"{self.upstream_base}/health"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                code = self.proc.returncode
                self.stop()
                raise RuntimeError(
                    f"mlx_vlm upstream exited prematurely with code {code}"
                    + (f" (see {self.cfg.upstream_log})" if self.cfg.upstream_log else "")
                )
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        if isinstance(data, dict):
                            self._last_health = data
                            if data.get("model_ready") or data.get("loaded_model"):
                                return data
            except Exception:
                pass
            time.sleep(0.5)

        self.stop()
        raise TimeoutError(
            f"mlx_vlm upstream did not become ready within {self.cfg.ready_timeout_s}s at {health_url}"
        )

    def fetch_health(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.upstream_base}/health", timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(data, dict):
                        self._last_health = data
                        return data
        except Exception:
            pass
        return dict(self._last_health)

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=8.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


def build_backend(cfg: ServerConfig) -> BaseInferenceBackend | None:
    if cfg.backend in ("proxy", "mlx-vlm"):
        if cfg.backend == "proxy" and not cfg.upstream:
            raise ValueError("--upstream is required for --backend proxy")
        return None
    if cfg.backend == "mock":
        return MockBackend(cfg)
    if cfg.backend == "mlx-lm":
        return MlxLmBackend(cfg)
    if cfg.backend == "geofield-mlx":
        return GeoFieldMlxNativeBackend(cfg)
    raise ValueError(f"Unsupported backend: {cfg.backend!r}")


class GeoFieldHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        cfg: ServerConfig,
        backend: BaseInferenceBackend | None,
        memory_gate: GeoFieldMemoryGate,
        supervisor: MlxVlmSupervisor | None = None,
    ):
        self.cfg = cfg
        self.backend = backend
        self.memory_gate = memory_gate
        self.supervisor = supervisor
        self.started_at = time.time()
        self.cascade_lock = threading.Lock()
        self.cascade_stats: dict[str, int] = {
            "fast_requests": 0,
            "frontier_requests": 0,
            "auto_escalations": 0,
            "frontier_fallbacks": 0,
        }
        super().__init__((cfg.host, cfg.port), _GeoFieldHandler)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            if self.supervisor is not None:
                self.supervisor.stop()


class _GeoFieldHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GeoFieldHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Quiet by default unless LUMI_GEOFIELD_VERBOSE=1
        return

    def _authorized(self) -> bool:
        expected = self.server.cfg.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        api_hdr = self.headers.get("X-API-Key", "")
        return auth == f"Bearer {expected}" or api_hdr == expected

    def _send_json(self, code: int, payload: Any, extra_headers: dict[str, str] | None = None) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Server", SERVER_VERSION)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return None
        if length < 0 or length > MAX_REQUEST_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload too large"})
            return None
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return None
        if not isinstance(parsed, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
            return None
        return parsed

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/health":
            mem = self.server.memory_gate.status()
            payload: dict[str, Any] = {
                "status": "ok",
                "server": SERVER_VERSION,
                "backend": self.server.cfg.backend,
                "model": (
                    self.server.backend.model_id
                    if self.server.backend
                    else (self.server.cfg.pin_model or self.server.cfg.model_id or self.server.cfg.model)
                ),
                "pin_model": self.server.cfg.pin_model or None,
                "context_window": self.server.cfg.context_window,
                "geofield_v7": bool(self.server.cfg.geofield_v7),
                "geofield_memory": {
                    "total": mem["total"],
                    "bytes": mem["bytes"],
                    "queries_seen": mem["queries_seen"],
                    "queries_gated": mem["queries_gated"],
                },
                "geofield_cascade": {
                    "frontier_configured": bool(self.server.cfg.frontier_upstream),
                    "frontier_model": self.server.cfg.frontier_model or None,
                    "escalate_after_failures": int(self.server.cfg.escalate_after_failures),
                    **dict(self.server.cascade_stats),
                },
                "uptime_s": round(time.time() - self.server.started_at, 2),
            }
            if self.server.supervisor is not None:
                up_h = self.server.supervisor.fetch_health()
                payload["upstream"] = {
                    "url": self.server.supervisor.upstream_base,
                    "pid": self.server.supervisor.proc.pid if self.server.supervisor.proc else None,
                    "model_ready": bool(up_h.get("model_ready")),
                    "apc_enabled": bool(up_h.get("apc_enabled")),
                    "loaded_model": up_h.get("loaded_model"),
                    "loaded_tool_parser": up_h.get("loaded_tool_parser"),
                }
            self._send_json(HTTPStatus.OK, payload)
            return

        if not self._authorized():
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
            return

        if path == "/geofield/memory":
            project = (qs.get("project") or [""])[0]
            self._send_json(HTTPStatus.OK, self.server.memory_gate.status(project=project))
            return

        if path in ("/v1/models", "/models"):
            if self.server.cfg.backend in ("proxy", "mlx-vlm"):
                self._proxy_get_models()
                return
            assert self.server.backend is not None
            self._send_json(
                HTTPStatus.OK,
                {"object": "list", "data": self.server.backend.list_models()},
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
            return

        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        body = self._read_json_body()
        if body is None:
            return

        if path == "/geofield/remember":
            self._send_json(HTTPStatus.OK, self.server.memory_gate.remember(body))
            return

        if path == "/geofield/outcome":
            self._send_json(HTTPStatus.OK, self.server.memory_gate.record_outcome(body))
            return

        if path == "/geofield/vote":
            votes = body.get("votes") if isinstance(body.get("votes"), list) else []
            res = self.server.memory_gate.resolve_votes(votes)
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/geofield/forget":
            self._send_json(HTTPStatus.OK, self.server.memory_gate.forget(body))
            return

        if path == "/geofield/recall":
            query = str(body.get("query") or "")
            project = str(body.get("project") or "")
            res = self.server.memory_gate.recall(query, project=project, count_query=True)
            self._send_json(HTTPStatus.OK, res)
            return

        if path in ("/v1/chat/completions", "/chat/completions"):
            project = str(body.get("geofield_project") or self.headers.get("X-GeoField-Project") or "")
            hits: list[dict[str, Any]] = []
            if self.server.cfg.auto_inject_memory and body.get("geofield_memory", True) is not False:
                hits = self.server.memory_gate.maybe_inject_chat_memory(body, project=project)

            if self.server.cfg.backend in ("proxy", "mlx-vlm"):
                if body.get("seed") is None and float(body.get("temperature") or 0.0) > 0.0:
                    body = dict(body)
                    body["seed"] = (uuid.uuid4().int & 0x7FFFFFFF) or 1
                self._proxy_chat_completions(body, hits)
                return
            self._serve_local_chat_completions(body, hits)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    def _serve_local_chat_completions(self, body: dict[str, Any], hits: list[dict[str, Any]]) -> None:
        assert self.server.backend is not None
        req_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
        created = int(time.time())
        model_name = str(body.get("model") or self.server.backend.model_id)
        stream = bool(body.get("stream", False))
        stop_event = threading.Event()

        if not stream:
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            for ev in self.server.backend.generate_deltas(body, stop_event):
                etype = ev.get("type")
                if etype == "content":
                    content_parts.append(str(ev.get("text") or ""))
                elif etype == "reasoning":
                    reasoning_parts.append(str(ev.get("text") or ""))
                elif etype == "tool_call":
                    tool_calls.append(ev["tool_call"])
                elif etype == "done":
                    usage = ev.get("usage") or usage

            msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
            reasoning = "".join(reasoning_parts).strip()
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls

            finish_reason = "tool_calls" if tool_calls else "stop"
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": usage,
                },
                extra_headers={"X-GeoField-Memory-Hits": str(len(hits))},
            )
            return

        # SSE streaming response
        self.send_response(HTTPStatus.OK)
        self.send_header("Server", SERVER_VERSION)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-GeoField-Memory-Hits", str(len(hits)))
        self.end_headers()
        self.close_connection = True

        def _send_sse(payload: dict[str, Any]) -> bool:
            try:
                line = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                stop_event.set()
                return False

        # Opening role frame
        if not _send_sse(
            {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        ):
            return

        tool_idx = 0
        had_tools = False
        usage: dict[str, Any] | None = None

        for ev in self.server.backend.generate_deltas(body, stop_event):
            if stop_event.is_set():
                return
            etype = ev.get("type")
            if etype == "reasoning":
                if not _send_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {"index": 0, "delta": {"reasoning_content": ev["text"]}, "finish_reason": None}
                        ],
                    }
                ):
                    return
            elif etype == "content":
                if not _send_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                    }
                ):
                    return
            elif etype == "tool_call":
                had_tools = True
                tc = dict(ev["tool_call"])
                tc["index"] = tool_idx
                tool_idx += 1
                if not _send_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"tool_calls": [tc]}, "finish_reason": None}],
                    }
                ):
                    return
            elif etype == "done":
                usage = ev.get("usage")

        final_chunk: dict[str, Any] = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "tool_calls" if had_tools else "stop"}
            ],
        }
        if usage:
            final_chunk["usage"] = usage
        if _send_sse(final_chunk):
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

    def _upstream_url(self, suffix: str, base_override: str = "") -> str:
        base = (base_override or self.server.cfg.upstream).rstrip("/")
        if base.endswith("/v1") and suffix.startswith("/v1/"):
            suffix = suffix[3:]
        return base + suffix

    def _proxy_headers(self, api_key_override: str | None = None) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        key = self.server.cfg.upstream_api_key if api_key_override is None else api_key_override
        if key:
            hdrs["Authorization"] = f"Bearer {key}"
        return hdrs

    def _select_cascade_tier(self, body: dict[str, Any]) -> tuple[str, str]:
        """Decide whether to route to Fast (Qwen4) or Frontier (GeoField-Kimi-v1)."""
        cfg = self.server.cfg
        if not cfg.frontier_upstream:
            return "fast", "none"
        tier_hdr = str(self.headers.get("X-GeoField-Tier") or body.get("geofield_tier") or "").strip().lower()
        req_model = str(body.get("model") or "").strip().lower()
        if tier_hdr == "fast":
            return "fast", "explicit_fast"
        if tier_hdr == "frontier" or (
            cfg.frontier_model and req_model == cfg.frontier_model.strip().lower()
        ) or ("kimi" in req_model and "qwen" not in req_model):
            return "frontier", "explicit"
        thresh = int(cfg.escalate_after_failures or 0)
        if thresh > 0:
            streak = detect_repeat_tool_failures(body.get("messages") or [])
            if streak >= thresh:
                return "frontier", f"repeat_failure_{streak}"
        return "fast", "none"

    def _proxy_get_models(self) -> None:
        req = urllib.request.Request(self._upstream_url("/v1/models"), headers=self._proxy_headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
                self.send_response(resp.status)
                self.send_header("Server", SERVER_VERSION)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        except urllib.error.HTTPError as exc:
            self._send_json(exc.code, {"error": exc.read().decode("utf-8", errors="replace")})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"Upstream unreachable: {exc}"})

    def _proxy_chat_completions(self, body: dict[str, Any], hits: list[dict[str, Any]]) -> None:
        # Strip GeoField-only keys before forwarding to upstream OpenAI-compatible server
        forward = {k: v for k, v in body.items() if not k.startswith("geofield_")}
        tier, reason = self._select_cascade_tier(body)

        def _make_req(target_tier: str) -> urllib.request.Request:
            payload = dict(forward)
            if target_tier == "frontier":
                if self.server.cfg.frontier_model:
                    payload["model"] = self.server.cfg.frontier_model
                url = self._upstream_url("/v1/chat/completions", base_override=self.server.cfg.frontier_upstream)
                hdrs = self._proxy_headers(api_key_override=self.server.cfg.frontier_api_key)
            else:
                if self.server.cfg.pin_model:
                    payload["model"] = self.server.cfg.pin_model
                url = self._upstream_url("/v1/chat/completions")
                hdrs = self._proxy_headers()
            return urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )

        routed_tier = tier
        routed_reason = reason
        req = _make_req(routed_tier)
        try:
            try:
                resp_ctx = urllib.request.urlopen(req, timeout=None)
            except urllib.error.URLError:
                if routed_tier == "frontier":
                    # Graceful fallback to Fast Tier if Frontier server isn't running
                    with self.server.cascade_lock:
                        self.server.cascade_stats["frontier_fallbacks"] += 1
                    routed_tier = "fast"
                    routed_reason = "frontier_fallback"
                    resp_ctx = urllib.request.urlopen(_make_req("fast"), timeout=None)
                else:
                    raise

            with self.server.cascade_lock:
                if routed_tier == "frontier":
                    self.server.cascade_stats["frontier_requests"] += 1
                    if routed_reason.startswith("repeat_failure"):
                        self.server.cascade_stats["auto_escalations"] += 1
                else:
                    self.server.cascade_stats["fast_requests"] += 1

            with resp_ctx as resp:
                ctype = resp.headers.get("Content-Type", "application/json")
                is_stream = "text/event-stream" in ctype or bool(forward.get("stream"))
                if not is_stream:
                    raw = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Server", SERVER_VERSION)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("X-GeoField-Memory-Hits", str(len(hits)))
                    self.send_header("X-GeoField-Routed-Tier", routed_tier)
                    self.send_header("X-GeoField-Escalation-Reason", routed_reason)
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self.send_response(resp.status)
                self.send_header("Server", SERVER_VERSION)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-GeoField-Memory-Hits", str(len(hits)))
                self.send_header("X-GeoField-Routed-Tier", routed_tier)
                self.send_header("X-GeoField-Escalation-Reason", routed_reason)
                self.end_headers()
                self.close_connection = True

                while True:
                    chunk = resp.readline()
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break
        except urllib.error.HTTPError as exc:
            self._send_json(exc.code, {"error": exc.read().decode("utf-8", errors="replace")})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"Upstream error: {exc}"})


def create_server(cfg: ServerConfig) -> GeoFieldHTTPServer:
    memory_gate = GeoFieldMemoryGate(persist_path=cfg.memory_path or None)
    supervisor: MlxVlmSupervisor | None = None
    if cfg.backend == "mlx-vlm":
        supervisor = MlxVlmSupervisor(cfg)
        cfg.upstream = f"{supervisor.upstream_base}/v1"
        if not cfg.pin_model:
            cfg.pin_model = cfg.model
        supervisor.start()
    backend = build_backend(cfg)
    try:
        return GeoFieldHTTPServer(cfg, backend, memory_gate, supervisor=supervisor)
    except BaseException:
        if supervisor is not None:
            supervisor.stop()
        raise
