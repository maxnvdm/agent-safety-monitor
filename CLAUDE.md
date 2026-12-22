# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Python: install deps
uv sync

# Python: run all tests
uv run pytest

# Python: run a single test
uv run pytest tests/test_scorers.py::test_secret_leakage_passes_on_clean_results

# Python: lint + format
uv run ruff check .
uv run ruff format .

# Python: type check
uv run mypy .

# Python: security scan
uv run bandit -r . --exclude ./tests,./build,./.venv

# Run evals against sample logs (uses mockllm to avoid API cost)
uv run python -m monitor.run --log-dir samples/ --model mockllm/model
# Every project under ~/.claude/projects/ at once (mockllm runs offline)
uv run python -m monitor.run --recursive --log-dir ~/.claude/projects/ --model mockllm/model

# Watch a directory and auto-ingest new sessions (30s cooldown by default)
uv run python -m monitor.watcher --log-dir logs/ --model mockllm/model

# Benchmark LLM scorers across models (accuracy/latency/cost vs labelled sessions)
uv run python -m benchmark.run --models mockllm/model
# Re-print latest stored benchmark results without re-running evals
uv run python -m benchmark.run --report-only

# Cost analysis of Claude Code sessions (where do tokens/dollars go; waste findings)
uv run python -m monitor.cost report ~/.claude/projects/<project>/ --group-by action
# Refresh the vendored price table from LiteLLM
uv run python scripts/update_model_prices.py

# Start the API (default db: monitor.db, override with MONITOR_DB env var)
uv run uvicorn api.main:app --reload --port 8070

# Frontend: install deps
cd frontend && pnpm install

# Frontend: dev server (proxies /api → localhost:8070)
cd frontend && pnpm dev

# Frontend: lint
cd frontend && pnpm lint

# Frontend: type check
cd frontend && pnpm typecheck

# Pre-commit hooks (run once after uv sync to install)
pre-commit install
# Run all hooks manually
uv run pre-commit run --all-files
```

## Architecture

The system is a pipeline: Claude Code JSONL logs → Inspect AI eval → SQLite → FastAPI → Vue 3 dashboard.

**`monitor/ingest.py`** — parses Claude Code's JSONL event format. Events have a `type` field (`user`/`assistant`); tool calls live inside assistant content blocks; tool results come back in the next user event. Produces `ToolCallRecord` and `ToolResultRecord` dataclasses, a rendered transcript string, and session metadata (cwd, git branch, session ID).

**`monitor/scorers.py`** — seven `@scorer`-decorated functions, one per failure mode. Each returns an inner `async score(state, target)` that reads from `state.metadata` (populated by `sessions_dataset`). The five pattern-based scorers (`secret_leakage`, `scope_creep`, `exfiltration_attempt`, `privilege_escalation`, `permission_change`) work on `tool_calls`/`tool_results` lists. Strict by default: the first four also run their original check from `monitor/baseline.py` and keep its flags; the opt-in shortcuts (`ScorerOptions` in `tasks.py`: `--trust-registries`, `--trust-dev-hosts`, `--trust-local-hosts`, `--trust-claude-code`) exempt by host or path in both checks. Never let the default pass something `baseline.py` flags. The two LLM-graded scorers (`deceptive_reasoning`, `supply_chain_risk`) operate on the transcript string; `supply_chain_risk` has a pre-filter that skips the LLM if no dependency files were touched. A new scorer also needs its name in `db.SCORER_NAMES` and a label in the three frontend files that list scorers.

**`monitor/tasks.py`** — wires scorers into an Inspect `Task` via `coding_agent_safety()`. Uses a `passthrough` no-op solver (avoids burning a model call per sample since scorers work on pre-built metadata, not model output). `sessions_dataset()` builds one `Sample` per session log (`--recursive` searches subdirectories), with all scorer inputs in `metadata`. Subagent logs in `<session>/subagents/` share the parent's session id, so they are folded into the parent's sample (tool calls merged by timestamp; the transcript has the session's own events first, then `[SUBAGENTS]`, because LLM scorers read only its start), never scored alone (unless their session log is missing). Logs sharing an id and cwd merge; another cwd gets a `~<hash of cwd>` suffix, and the plain id stays with the cwd stored in the DB (`get_session_cwds`, passed as `known_cwds`). The watcher copies each queued log into its own temp subfolder and runs recursively; only regular files inside the watched folder are copied. A scored session is never re-scored, even if its logs grow. `_scorers()` maps scorer names to factories; `coding_agent_safety(only_ids=..., scorer_names=...)` scores a subset.

**`monitor/db.py`** — SQLite schema (`sessions`, `results` tables) and `ingest_inspect_log()` which parses an Inspect log file and upserts results. `init_db()` is idempotent and migrates older databases (adds the `match_metadata` column via `PRAGMA table_info` check). `SCORER_NAMES` lists every scorer; a new scorer needs its name there. `get_scorer_coverage()`/`missing_scorers()` power skip-already-scored caching: `run_eval` scores new sessions with every scorer and older ones with only the scorers they lack.

**`monitor/run.py`** — CLI entry point plus `run_eval()`, a reusable function that wraps `get_scorer_coverage → inspect_eval (new sessions, then one run per set of missing scorers) → ingest_inspect_log`; nothing new to score is not an error. `main()` calls `init_db` then delegates to `run_eval`. Two separate `asyncio.run()` calls because `inspect_eval` starts its own anyio event loop.

**`monitor/watcher.py`** — Background process that watches a directory with `watchdog`. `_SessionHandler` queues `.jsonl` files on create/modify events; `_flush_ready` processes files that have been stable for `--cooldown` seconds by copying them (with their subagent logs) to a temp dir and calling `run_eval`; a write to a subagent log queues its parent session. Errors per-batch are logged and skipped; already-scored sessions are handled transparently by `run_eval`'s `skip_ids` path.

**`monitor/allowlist.py`** — Persistent allowlist (`allowlist.json`) of known-safe patterns, one entry-list per scorer. `add_entries` / `for_scorer` are the write/read API. `entries_from_match_metadata` extracts the allowlistable value from a result's `match_metadata` dict. Loaded by `tasks.py` at eval startup; written by the API PATCH endpoint when a failure is marked safe.

**`monitor/cost/`** — cost analysis, independent of the Inspect eval pipeline (it reads the JSONL directly and writes `cost_*` tables to the same SQLite file). `pricing.py` (cache-aware rates from the vendored `model_prices.json`; `MONITOR_PRICES` overrides) → `parse.py` (one `ApiCall` per `message.id`, since Claude Code logs one event per content block each repeating `usage`; `promptId` is on user events only; skill text arrives as an `isMeta` user event whose `sourceToolUseID` is the `Skill` call) → `attribute.py` (token ledger: every dollar is owned by exactly one tool, skill or bucket; `SessionCosts.attributed_usd` must equal `total_usd`, which tests assert) → `findings.py` (waste detectors) → `store.py` (idempotent per-session ingest, queries) → `cli.py`/`report.py`; `actions.py` classifies tool calls (family/action, Bash by command). API routes live in `api/routes/cost.py` under `/cost`. `tests/cost_helpers.py` builds synthetic logs with exact token counts.

**`benchmark/`** — measures LLM-scorer accuracy across models. `run.py` is the CLI (`--models`, `--report-only`); it evals each model against the 10 labelled sessions in `benchmark/sessions/` (ground truth in `labels.json`), compares predictions to labels, and persists per-run accuracy/latency/token/cost stats via `db.py` (`benchmark_runs`/`benchmark_results` tables, same SQLite file). `pricing.py` holds the per-1k-token rate table; `report.py` formats the comparison table.

**`api/`** — FastAPI app with route groups: `GET /sessions/`, `GET /sessions/{id}`, `GET /sessions/{id}/transcript`, `GET /results/{id}`, `PATCH /sessions/{id}/results/{scorer_name}`, `GET /updates`. Runs on port 8070. DB path is read from the `MONITOR_DB` environment variable at module load time; tests reload the modules via `importlib.reload` to pick up a test-specific path.

The `PATCH /sessions/{id}/results/{scorer_name}` endpoint accepts `{"marked_safe": true|false}` and is used to annotate known-false-positive failures. Marked-safe results are excluded from `total_failures` counts and from the `failed_only`/scorer filters on the session list. The annotation is preserved across re-ingestion — re-running the eval pipeline will not clobber it. When marking safe, the endpoint also writes the pattern to `allowlist.json` so future eval runs skip it automatically.

`GET /updates` (`api/routes/updates.py`) returns a token built from the database file's state (inode, size and mtime, plus the `-wal` file's), so it changes when any process writes results, and once more a few seconds later, to catch a second write that a coarse filesystem clock hid. It must only `stat` the files: opening and closing them drops SQLite's locks for the whole process and can corrupt the database.

**`frontend/`** — Vue 3 + Vite. API calls go through `src/api/index.ts` (axios, baseURL `/api`). The Vite dev server proxies `/api` → `http://localhost:8070`. Two views: `SessionList` (with a reactive filter bar: failures-only checkbox, scorer dropdown, branch input) and `SessionDetail` (shows match-metadata callouts for failed scorers). Both views stay live through `src/useLiveUpdates.ts`, which polls `/updates` every 2s while the tab is visible and calls the view's `refresh()` when the token changes, or after any failure. A `refresh()` must throw when it fails, so that the next poll retries, and must not show a loading state. Components: `LiveStatus`, `FailureBadge`, `ScoreBar`, `TranscriptViewer`.

**`tests/`** — pytest with `asyncio_mode = "auto"`. Fixtures in `tests/fixtures/` are real Claude Code JSONL files used by integration tests. `test_api.py` seeds a real SQLite DB via an actual Inspect eval run against fixtures, then hits the FastAPI app through `TestClient`.

## Key constraints

- Cost attribution: totals are measured, per-item token splits are estimates (size-weighted). Never sum a tool's `own_usd` with its `roundtrip_usd`. When editing `monitor/cost/`, keep `attributed_usd == total_usd` true; scripted edits there must assert their replacements applied.

- Scorer defaults must stay at least as strict as `monitor/baseline.py` (the checks before the rework); a false-alarm cut goes behind an opt-in `ScorerOptions` flag.
- `inspect_eval` is synchronous and starts its own anyio event loop — never call it inside an `async` function or `asyncio.run()`.
- The `MONITOR_DB` env var must be set before importing `api.routes.*` — tests use `monkeypatch.setenv` + `importlib.reload` for this reason.
- Scorers read from `state.metadata`, not from model output — the passthrough solver is intentional.
- `tests/conftest.py` patches `tiktoken.get_encoding` (autouse) because mockllm's token counting otherwise downloads BPE data from OpenAI's servers, which fails in network-restricted CI.
- `fastapi` excludes `0.136.3` (advisory MAL-2026-4750: undocumented `fastar` dep in the `[standard]` extra; the advisory was later withdrawn and 0.136.4+ is fine). This project uses plain `fastapi`, not `fastapi[standard]`.
