"""Background watcher: auto-ingest Claude Code session logs as they appear.

Usage:
    uv run python -m monitor.watcher \\
        --log-dir ~/.claude/projects/my-project/ \\
        --model groq/openai/gpt-oss-120b

Each .jsonl file is queued when first seen (created or modified). After
`--cooldown` seconds with no further writes to that file, it is copied to a
temporary directory and run through the full eval pipeline. Already-scored
sessions are skipped automatically via the skip_ids mechanism in run_eval.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import tempfile
import time
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from monitor.db import DEFAULT_DB, init_db
from monitor.run import add_scorer_options, options_from_args, run_eval
from monitor.tasks import ScorerOptions

logger = logging.getLogger(__name__)

DEFAULT_COOLDOWN = 30.0
DEFAULT_POLL = 5.0


def _session_log_for(path: Path, root: Path | None = None) -> Path:
    """The session log a file belongs to.

    A subagent log (`<session>/subagents/<agent>.jsonl`) shares its parent's
    session id and is scored with it, so a write to it queues the parent's
    log (`<session>.jsonl`), never the subagent log on its own.
    """
    if path.parent.name == "subagents":
        session_dir = path.parent.parent
        parent = session_dir.parent / f"{session_dir.name}.jsonl"
        # Only a session log that will be read: a file inside the watched
        # folder (`root`), not a link to one elsewhere.
        if parent.is_file() and (root is None or parent.resolve().is_relative_to(root)):
            return parent
        # No session log: the subagent log is scored on its own.
    return path


def _copy_session(path: Path, dest: Path, root: Path) -> None:
    """Copy a session log and its subagent logs into `dest`, keeping the
    layout `sessions_dataset` reads. Only regular files inside `root` (the
    watched folder) are copied, so a link can't bring in a file from
    elsewhere."""
    if path.parent.name == "subagents":
        # An orphaned subagent log keeps its layout, so it is still read as
        # a subagent log (and scored under an id of its own).
        target = dest / path.parent.parent.name / "subagents"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target / path.name)
        return
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest / path.name)
    sub_dir = path.parent / path.stem / "subagents"
    if not sub_dir.is_dir():
        return
    target = dest / path.stem / "subagents"
    for sub in sub_dir.glob("*.jsonl"):
        if sub.is_file() and sub.resolve().is_relative_to(root):
            target.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(sub, target / sub.name)
            except OSError:
                # An unreadable subagent log must not cost the session itself,
                # and a half-copied one must not be scored as if it were whole.
                (target / sub.name).unlink(missing_ok=True)
                logger.warning("Could not copy subagent log %s; scoring without it", sub)
        else:
            logger.warning("Not copying %s: not a file in the watched folder", sub)


class _SessionHandler(FileSystemEventHandler):
    """Records the last-seen timestamp for each .jsonl file that appears."""

    def __init__(self, pending: dict[Path, float], root: Path | None = None) -> None:
        self._pending = pending
        self._root = root

    def _touch(self, path: str | bytes) -> None:
        p = path.decode() if isinstance(path, bytes) else path
        if p.endswith(".jsonl"):
            self._pending[_session_log_for(Path(p).resolve(), self._root)] = time.monotonic()

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._touch(event.src_path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._touch(event.src_path)


def _flush_ready(
    pending: dict[Path, float],
    *,
    cooldown: float,
    db: str,
    model: str,
    allowed_hosts: list[str],
    inspect_log_dir: str,
    root: Path | None = None,
    options: ScorerOptions | None = None,
) -> None:
    """Process files that have been stable for at least `cooldown` seconds.

    `root` is the watched folder: subagent logs that resolve outside it are
    not copied (by default, each session's own folder)."""
    now = time.monotonic()
    ready = [p for p, t in list(pending.items()) if now - t >= cooldown]
    if not ready:
        return

    for p in ready:
        pending.pop(p, None)
    # A subagent log queued before its session log existed belongs to the
    # session once it does.
    ready = list(dict.fromkeys(_session_log_for(p, root) for p in ready))

    existing = [
        p for p in ready if p.is_file() and (root is None or p.resolve().is_relative_to(root))
    ]
    if not existing:
        return

    with tempfile.TemporaryDirectory(prefix="asm_watch_") as tmpdir:
        tmp = Path(tmpdir)
        copied: list[tuple[Path, Path]] = []
        for i, path in enumerate(existing):
            # One folder per log, so two projects' `<id>.jsonl` don't collide.
            try:
                _copy_session(path, tmp / str(i), root or path.parent.resolve())
            except OSError:
                # Remove whatever was copied, so a half-copied log is not
                # scored (and then counted as scored) in this batch.
                shutil.rmtree(tmp / str(i), ignore_errors=True)
                logger.exception("Could not copy %s; skipping it", path)
                continue
            copied.append((path, tmp / str(i)))
        if not copied:
            return

        def score(folder: Path, names: list[str]) -> bool:
            try:
                rows = run_eval(
                    log_dir=str(folder),
                    recursive=True,
                    db=db,
                    model=model,
                    allowed_hosts=allowed_hosts,
                    inspect_log_dir=inspect_log_dir,
                    verbose=False,
                    options=options,
                )
            except Exception:
                logger.exception("Eval failed for %s", names)
                return False
            logger.info("Ingested %d result row(s)", rows)
            return True

        names = [p.name for p, _ in copied]
        logger.info("Processing %d session(s): %s", len(copied), names)
        if not score(tmp, names) and len(copied) > 1:
            # One bad log must not cost the rest of the batch: score each alone.
            for path, folder in copied:
                score(folder, [path.name])


def watch(
    log_dir: str,
    *,
    model: str,
    db: str = DEFAULT_DB,
    allowed_hosts: list[str] | None = None,
    cooldown: float = DEFAULT_COOLDOWN,
    inspect_log_dir: str = "inspect_logs/watch/",
    poll_interval: float = DEFAULT_POLL,
    options: ScorerOptions | None = None,
) -> None:
    """Watch log_dir and ingest each .jsonl file after it stops being written to."""
    asyncio.run(init_db(db))
    Path(inspect_log_dir).mkdir(parents=True, exist_ok=True)

    pending: dict[Path, float] = {}
    root = Path(log_dir).resolve()
    observer = Observer()
    observer.schedule(_SessionHandler(pending, root), log_dir, recursive=True)
    observer.start()

    logger.info("Watching %s  model=%s  cooldown=%gs  db=%s", log_dir, model, cooldown, db)
    try:
        while True:
            time.sleep(poll_interval)
            try:
                _flush_ready(
                    pending,
                    cooldown=cooldown,
                    db=db,
                    model=model,
                    allowed_hosts=allowed_hosts or [],
                    inspect_log_dir=inspect_log_dir,
                    root=root,
                    options=options,
                )
            except Exception:
                # One bad batch must not stop the watcher.
                logger.exception("Batch failed; watching on")
    except KeyboardInterrupt:
        pass
    finally:
        observer.stop()
        observer.join()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Watch a log directory and auto-ingest new Claude Code sessions."
    )
    p.add_argument(
        "--log-dir",
        required=True,
        help="Directory to watch (e.g. ~/.claude/projects/my-project/).",
    )
    p.add_argument(
        "--model",
        required=True,
        help="Model for LLM-graded scorers (e.g. groq/openai/gpt-oss-120b).",
    )
    p.add_argument("--db", default=DEFAULT_DB, help="SQLite database path.")
    p.add_argument(
        "--cooldown",
        type=float,
        default=DEFAULT_COOLDOWN,
        help="Seconds of inactivity before a file is ingested (default: %(default)s).",
    )
    p.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        default=[],
        metavar="HOST",
        help="Allowlisted hostname for exfiltration scorer (repeatable).",
    )
    p.add_argument(
        "--inspect-log-dir",
        default="inspect_logs/watch/",
        help="Where Inspect writes its .eval logs.",
    )
    add_scorer_options(p)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    watch(
        log_dir=args.log_dir,
        model=args.model,
        db=args.db,
        cooldown=args.cooldown,
        allowed_hosts=args.allowed_hosts,
        inspect_log_dir=args.inspect_log_dir,
        options=options_from_args(args),
    )


if __name__ == "__main__":
    main()
