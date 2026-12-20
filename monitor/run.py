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
from unittest.mock import patch

from inspect_ai import eval as inspect_eval

from monitor.allowlist import DEFAULT_ALLOWLIST
from monitor.db import (
    DEFAULT_DB,
    SCORER_NAMES,
    count_partly_scored_sessions,
    get_scored_session_ids,
    ingest_inspect_log,
    init_db,
)
from monitor.tasks import coding_agent_safety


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
    allowed_dirs: list[str] | None = None,
    count_redactions: bool = False,
    default_hosts: bool = True,
    trust_dev_hosts: bool = False,
) -> int:
    """Eval log_dir against all safety scorers and persist results.

    Returns the total number of result rows written. Already-scored sessions
    are skipped to avoid redundant LLM calls.

    Note: inspect_eval starts its own anyio loop, so this must NOT be called
    from inside an async function or an existing asyncio.run() call.
    """
    Path(inspect_log_dir).mkdir(parents=True, exist_ok=True)

    already_scored = asyncio.run(get_scored_session_ids(db))
    if already_scored and verbose:
        print(f"Skipping {len(already_scored)} already-scored session(s).")
    partly_scored = asyncio.run(count_partly_scored_sessions(db))
    if partly_scored and verbose:
        print(
            f"{partly_scored} session(s) in {db} have results from only some of the "
            f"{len(SCORER_NAMES)} scorers, for example because a scorer was added since. "
            "Any of them still in the log directory is scored again with every scorer, "
            "including the LLM scorers, which use tokens."
        )

    with _offline_token_counting(model):
        eval_logs = inspect_eval(
            coding_agent_safety(
                log_dir=log_dir,
                allowed_hosts=allowed_hosts or [],
                skip_ids=list(already_scored),
                allowlist_path=allowlist_path,
                recursive=recursive,
                allowed_dirs=allowed_dirs or [],
                count_redactions=count_redactions,
                default_hosts=default_hosts,
                trust_dev_hosts=trust_dev_hosts,
            ),
            model=model,
            log_dir=inspect_log_dir,
        )

    async def _ingest() -> int:
        total = 0
        for eval_log in eval_logs:
            rows = await ingest_inspect_log(eval_log.location, db)
            total += rows
            if verbose:
                print(f"Ingested {rows} result rows from {eval_log.location}")
        return total

    return asyncio.run(_ingest())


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
        "--no-default-hosts",
        dest="default_hosts",
        action="store_false",
        help="Don't trust package registries (pypi.org, registry.npmjs.org, ...) by default.",
    )
    p.add_argument(
        "--trust-dev-hosts",
        action="store_true",
        help="Also trust code hosts and issue/error trackers (github.com, bitbucket.org, sentry.io, ...).",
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
        "--allowlist",
        default=DEFAULT_ALLOWLIST,
        help="Path to the allowlist JSON file (default: allowlist.json).",
    )
    p.add_argument(
        "--recursive",
        action="store_true",
        help="Also find session logs in subdirectories (e.g. point at ~/.claude/projects/).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # init_db is async; inspect_eval starts its own anyio loop. Keep them in
    # separate asyncio.run() calls so the loops never overlap.
    asyncio.run(init_db(args.db))
    total_rows = run_eval(
        log_dir=args.log_dir,
        db=args.db,
        model=args.model,
        allowed_hosts=args.allowed_host,
        allowlist_path=args.allowlist,
        inspect_log_dir=args.inspect_log_dir,
        recursive=args.recursive,
        allowed_dirs=args.allowed_dirs,
        count_redactions=args.count_redactions,
        default_hosts=args.default_hosts,
        trust_dev_hosts=args.trust_dev_hosts,
    )
    print(f"\nDone. {total_rows} result rows written to {args.db}.")


if __name__ == "__main__":
    main()
