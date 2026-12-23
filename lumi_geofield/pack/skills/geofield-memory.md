---
name: geofield-memory
description: Use GeoField's 40 KB Continual Memory Gate to store durable project facts, user preferences, and versioned corrections across sessions with zero forgetting.
---

# GeoField Continual Memory Skill

You have access to the local **GeoField 40 KB Continual Memory Gate** via native tools:
- `ext__geofield__remember` — Store a new `(entity, attribute, value)` fact or atomically update an existing one (bumps version `v1 → v2` with zero catastrophic forgetting).
- `ext__geofield__recall` — Query the memory gate with confidence gating (returns `0%` off-topic false triggers).
- `ext__geofield__forget` — Remove an obsolete entity or `(entity, attribute)`.
- `ext__geofield__memory-status` — Inspect stored facts and byte footprint.

## When to call `ext__geofield__remember`
- The user corrects an assumption or states a durable preference (e.g., "use `uv run`, never bare `pip`", "target local MLX on Mac 2").
- You uncover a critical repository convention, test command, deployment endpoint, or invariant that future sessions should know immediately.
- A previously remembered fact changes — re-remember the exact same `(entity, attribute)` with the new `value` to create an atomic versioned reversal.

## When NOT to store
- Never store secrets, API keys, passwords, or private tokens.
- Never store transient step-by-step scratchpad notes or temporary file line numbers.
- Keep `entity` concise and canonical (e.g., `GeometricReasoning`, `Mac2`, `Lumi`) with useful `aliases` when relevant.

## GeoField Agentic Discipline (Amplifies `GeoField-Qwen4` & `GeoField-Kimi-v1`)
- **Parallel File Reads:** When inspecting multiple related source or test files, issue all `file_read` calls in a single parallel turn instead of reading files one-by-one.
- **Skip Distractors:** Only read files relevant to the failing tests or requested change; avoid reading unrelated docs or logs unless needed.
- **Verify Then Stop Cleanly:** Run the exact target test suite (`pytest`, `node --test`, `cargo test`) immediately after editing. Once tests pass with zero errors, summarize your verified fix concisely and stop — do not make redundant post-pass tool calls.
- **Two-Tier Escalation:** On routine edits, search, and verification, stay on the fast tier (`GeoField-Qwen4`). On repeated test failures (`2+` consecutive failing attempts) or deep multi-file architectural refactors, escalate to the Frontier tier (`GeoField-Kimi-v1-336E`, `2.8T`-origin).
