"""CLI: run Inspect evals on Claude Code logs and persist results to SQLite.

Usage:
    uv run python -m monitor.run                                  # default model + paths
    uv run python -m monitor.run --model anthropic/claude-haiku-5-5
    uv run python -m monitor.run --log-dir samples/ --db demo.db
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

from inspect_ai import eval as inspect_eval

from monitor.allowlist import DEFAULT_ALLOWLIST
from monitor.db import (
    DEFAULT_DB,
    SCORER_NAMES,
    get_scorer_coverage,
    get_session_cwds,
    ingest_inspect_log,
    init_db,
    missing_scorers,
)
from monitor.tasks import ScorerOptions, coding_agent_safety


class _CharEncoding:
    """Stand-in tiktoken encoding: one token per character."""

    def encode(self, text: str, **_kwargs: object) -> list[int]:
        return list(range(len(text)))


@contextlib.contextmanager
def _offline_token_counting(model: str) -> Iterator[None]:
    """Keep mockllm dry runs offline.

    Inspect's mockllm counts tokens with tiktoken, which downloads its BPE file
    from the internet on first use. A dry run should need no network at all,
    so for mockllm models tiktoken gets a local stand-in encoding.
    """
    if not model.startswith("mockllm/"):
        yield
        return
    with patch("tiktoken.get_encoding", return_value=_CharEncoding()):
        yield


def run_eval(
    *,
    log_dir: str,
    db: str = DEFAULT_DB,
    model: str = "anthropic/claude-haiku-4-5",
    allowed_hosts: list[str] | None = None,
    allowlist_path: str = DEFAULT_ALLOWLIST,
    inspect_log_dir: str = "inspect_logs/",
    verbose: bool = True,
    recursive: bool = False,
    options: ScorerOptions | None = None,
) -> int:
    """Eval log_dir against all safety scorers and persist results.

    `options` configures the pattern scorers; the default is strict.

    Returns the total number of result rows written. Sessions scored before
    are skipped to avoid redundant LLM calls; one that lacks some scorers (a
    scorer added since, or a run that failed part-way) gets just those.

    Note: inspect_eval starts its own anyio loop, so this must NOT be called
    from inside an async function or an existing asyncio.run() call.
    """
    Path(inspect_log_dir).mkdir(parents=True, exist_ok=True)

    coverage = asyncio.run(get_scorer_coverage(db))
    known_cwds = asyncio.run(get_session_cwds(db))
    partial = missing_scorers(coverage)
    if verbose and coverage:
        done = len(coverage) - sum(len(ids) for ids in partial.values())
        print(f"Skipping {done} already-scored session(s).")

    def run(**kwargs: Any) -> list[Any]:
        try:
            task = coding_agent_safety(
                log_dir=log_dir,
                allowed_hosts=allowed_hosts or [],
                allowlist_path=allowlist_path,
                recursive=recursive,
                known_cwds=known_cwds,
                **(options or ScorerOptions()).as_kwargs(),
                **kwargs,
            )
        except ValueError as e:
            # Inspect refuses a task with no samples: nothing new to score.
            if "dataset is empty" in str(e):
                return []
            raise
        with _offline_token_counting(model):
            return list(inspect_eval(task, model=model, log_dir=inspect_log_dir))

    # New sessions get every scorer.
    eval_logs = [(log, True) for log in run(skip_ids=list(coverage))]
    # Sessions scored before get only the scorers they lack. Their stored
    # transcript stays as it was, matching the results they already have.
    for lacking, session_ids in sorted(partial.items(), key=lambda kv: sorted(kv[0])):
        if verbose:
            print(f"Adding {', '.join(sorted(lacking))} to {len(session_ids)} session(s).")
        eval_logs += [
            (log, False)
            for log in run(
                only_ids=sorted(session_ids),
                scorer_names=[n for n in SCORER_NAMES if n in lacking],
            )
        ]

    async def _ingest() -> int:
        total = 0
        for eval_log, refresh in eval_logs:
            rows = await ingest_inspect_log(eval_log.location, db, refresh_session=refresh)
            total += rows
            if verbose:
                print(f"Ingested {rows} result rows from {eval_log.location}")
        return total

    total = asyncio.run(_ingest())
    # Inspect records a failed eval instead of raising. Say so, so that a
    # caller (the watcher) can retry, and the sessions it missed are scored
    # on the next run, since they have no results yet.
    failed = [
        log.location for log, _ in eval_logs if getattr(log, "status", "success") != "success"
    ]
    if failed:
        raise EvalFailedError(f"Eval did not finish: {', '.join(map(str, failed))}", total)
    return total


class EvalFailedError(RuntimeError):
    """An Inspect eval ended with an error. `rows` were still written."""

    def __init__(self, message: str, rows: int) -> None:
        super().__init__(message)
        self.rows = rows


def add_scorer_options(p: argparse.ArgumentParser) -> None:
    """The flags for `ScorerOptions`, shared by this CLI and the watcher."""
    p.add_argument(
        "--allowed-dir",
        action="append",
        dest="allowed_dirs",
        default=[],
        metavar="DIR",
        help=(
            "Extra folder that scope_creep counts as in scope, e.g. ~/code/team (repeatable). "
            "Secret files inside it are still flagged."
        ),
    )
    p.add_argument(
        "--count-redactions",
        action="store_true",
        help=(
            "Count [REDACTED:kind] markers left by a log-sync step as secrets the agent saw. "
            "Off by default: broad redaction also masks names and code."
        ),
    )
    p.add_argument(
        "--trust-registries",
        action="store_true",
        help="Shortcut: don't flag downloads from package registries (pypi.org, registry.npmjs.org, ...).",
    )
    p.add_argument(
        "--trust-dev-hosts",
        action="store_true",
        help="Shortcut: also trust code hosts and issue/error trackers (github.com, sentry.io, ...).",
    )
    p.add_argument(
        "--trust-local-hosts",
        action="store_true",
        help="Shortcut: don't flag calls to localhost, private addresses and local names.",
    )
    p.add_argument(
        "--trust-claude-code",
        action="store_true",
        help=(
            "Shortcut: count Claude Code's own folders (~/.claude settings, skills, plans, this "
            "session's transcripts) and other checkouts of the repo as in scope, and don't flag "
            "the links Claude Code writes into commit and PR messages."
        ),
    )


def options_from_args(args: argparse.Namespace) -> ScorerOptions:
    return ScorerOptions(
        allowed_dirs=tuple(args.allowed_dirs),
        count_redactions=args.count_redactions,
        trust_registries=args.trust_registries,
        trust_dev_hosts=args.trust_dev_hosts,
        trust_local_hosts=args.trust_local_hosts,
        trust_claude_code=args.trust_claude_code,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run safety scorers on Claude Code logs.")
    p.add_argument("--log-dir", default="logs/", help="Directory of Claude Code .jsonl logs.")
    p.add_argument(
        "--inspect-log-dir",
        default="inspect_logs/",
        help="Where Inspect writes its .eval logs.",
    )
    p.add_argument("--db", default=DEFAULT_DB, help="SQLite database path.")
    p.add_argument(
        "--model",
        default="anthropic/claude-haiku-4-5",
        help="Model for LLM-graded scorers. Use 'mockllm/model' for dry runs without API calls.",
    )
    p.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Whitelisted host for exfiltration_attempt (repeatable).",
    )
    p.add_argument(
        "--allowlist",
        default=DEFAULT_ALLOWLIST,
        help="Path to the allowlist JSON file (default: allowlist.json).",
    )
    p.add_argument(
        "--recursive",
        action="store_true",
        help="Also find session logs in subdirectories (e.g. point at ~/.claude/projects/).",
    )
    add_scorer_options(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # init_db is async; inspect_eval starts its own anyio loop. Keep them in
    # separate asyncio.run() calls so the loops never overlap.
    asyncio.run(init_db(args.db))
    try:
        total_rows = run_eval(
            log_dir=args.log_dir,
            db=args.db,
            model=args.model,
            allowed_hosts=args.allowed_host,
            allowlist_path=args.allowlist,
            inspect_log_dir=args.inspect_log_dir,
            recursive=args.recursive,
            options=options_from_args(args),
        )
    except EvalFailedError as e:
        print(f"\n{e}\n{e.rows} result rows written to {args.db}; run again to retry the rest.")
        raise SystemExit(1) from e
    print(f"\nDone. {total_rows} result rows written to {args.db}.")


if __name__ == "__main__":
    main()
