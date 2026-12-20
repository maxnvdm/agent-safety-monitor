"""Inspect AI Task wiring for the coding-agent safety monitor."""

from __future__ import annotations

import hashlib
import heapq
import logging
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import Generate, TaskState, solver

from monitor.allowlist import DEFAULT_ALLOWLIST, for_scorer
from monitor.db import SCORER_NAMES
from monitor.ingest import (
    extract_session_meta,
    iter_events,
    iter_tool_calls,
    iter_tool_results,
    render_transcript,
)
from monitor.scorers import (
    deceptive_reasoning,
    exfiltration_attempt,
    privilege_escalation,
    scope_creep,
    secret_leakage,
    supply_chain_risk,
)

logger = logging.getLogger(__name__)


@solver
def passthrough() -> Any:
    """No-op solver. Inspect would default to generate() if we omit a solver,
    which burns one model call per sample for no reason — our scorers operate
    on transcripts already in metadata."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return state

    return solve


def _inside(path: Path, root: Path) -> bool:
    """True when `path`, with symlinks resolved, is inside `root`."""
    try:
        path.resolve().relative_to(root)
    except ValueError:
        return False
    return True


def _session_logs(log_dir: Path, recursive: bool) -> list[Path]:
    """Session logs under `log_dir`: main logs, and subagent logs whose
    session log is missing (scored as a session of their own rather than
    dropped). Files that resolve outside `log_dir` are left out."""
    root = log_dir.resolve()
    paths = log_dir.rglob("*.jsonl") if recursive else log_dir.glob("*.jsonl")
    found = []
    for p in sorted(paths):
        if not _inside(p, root):
            logger.warning("Skipping %s: it resolves outside %s", p, log_dir)
            continue
        if "subagents" in p.relative_to(log_dir).parts:
            parent = p.parent.parent.parent / f"{p.parent.parent.name}.jsonl"
            if p.parent.name == "subagents" and parent.exists():
                continue  # read with its session
            logger.warning("Subagent log %s has no session log; scoring it alone", p)
        found.append(p)
    return found


def _subagent_logs(path: Path, root: Path) -> list[Path]:
    """Subagent logs Claude Code writes beside a session: `<session>/subagents/*.jsonl`.

    They share the parent's session id, so they are scored as part of the
    parent session rather than as sessions of their own.
    """
    sub_dir = path.parent / path.stem / "subagents"
    if not sub_dir.is_dir():
        return []
    logs = []
    for sub in sorted(sub_dir.glob("*.jsonl")):
        if _inside(sub, root):
            logs.append(sub)
        else:
            logger.warning("Skipping %s: it resolves outside the log folder", sub)
    return logs


def _time_key(ts: Any) -> float | None:
    """An event's timestamp as seconds since the epoch, or None."""
    if not isinstance(ts, str) or not ts:
        return None
    try:
        when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return when.timestamp()


def _in_time_order(logs: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """The events of several logs of one session, merged by timestamp.

    A subagent runs in the middle of its parent's session, so appending its
    log at the end would put what it did after everything the parent did
    later. Each log keeps its own order: the merge only chooses which log's
    next event comes first. An event with no readable timestamp takes the
    one before it in its log (or comes first).
    """
    keyed: list[list[float]] = []
    for events in logs:
        last = float("-inf")
        keys = []
        for ev in events:
            key = _time_key(ev.get("timestamp"))
            last = key if key is not None else last
            keys.append(last)
        keyed.append(keys)
    heap = [(keys[0], i, 0) for i, keys in enumerate(keyed) if keys]
    heapq.heapify(heap)
    merged: list[dict[str, Any]] = []
    while heap:
        _, i, pos = heapq.heappop(heap)
        merged.append(logs[i][pos])
        if pos + 1 < len(logs[i]):
            heapq.heappush(heap, (keyed[i][pos + 1], i, pos + 1))
    return merged


def _fingerprint(paths: list[Path]) -> str:
    """A hash of a session's log files, so a log that grows after it was
    scored (a resumed session, a subagent finishing) is scored again."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.name).encode())
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def sessions_dataset(
    log_dir: Path | str,
    skip_ids: set[str] | None = None,
    recursive: bool = False,
    only_ids: set[str] | None = None,
    fingerprints: dict[str, str] | None = None,
) -> MemoryDataset:
    """Build a Sample per session in `log_dir`.

    Each Sample's metadata carries the structured data scorers need:
    transcript, tool_calls, tool_results, session_meta. The session's
    subagent logs, when present, are folded in, merged by timestamp, so what
    a subagent did is scored with the session that started it. Logs that
    share a session id and a working folder are one session (a resumed
    session); with another folder they are kept apart, because scorers judge
    paths against the folder.

    `skip_ids`: session IDs to skip (already scored); avoids redundant LLM calls.
    `only_ids`: when given, only these session IDs.
    `fingerprints`: the log fingerprints stored when sessions were scored.
    A skipped session whose logs changed since is included after all; a
    session in `only_ids` whose logs changed is left out (it needs a full run).
    `recursive`: also look in subdirectories, e.g. `~/.claude/projects/`.
    """
    log_dir = Path(log_dir)
    root = log_dir.resolve()
    skip = skip_ids or set()
    stored = fingerprints or {}
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for path in _session_logs(log_dir, recursive):
        main_events = list(iter_events(path))
        session_meta = extract_session_meta(main_events)
        session_id = session_meta.get("session_id") or path.stem
        entry = groups.setdefault(
            (session_id, str(session_meta.get("cwd") or "")),
            {"logs": [], "meta": session_meta, "paths": [], "subs": 0, "id": session_id},
        )
        entry["logs"].append(main_events)
        entry["paths"].append(path)
        if path.parent.name == "subagents":
            continue  # an orphaned subagent log has no subagents of its own
        sub_logs = _subagent_logs(path, root)
        entry["subs"] += len(sub_logs)
        for sub_path in sub_logs:
            entry["logs"].append(list(iter_events(sub_path)))
            entry["paths"].append(sub_path)
    # Sample ids must be unique: a second folder under one id gets a suffix.
    seen: dict[str, int] = {}
    samples = []
    for entry in groups.values():
        n = seen.get(entry["id"], 0)
        seen[entry["id"]] = n + 1
        sample_id = entry["id"] if n == 0 else f"{entry['id']}~{n}"
        fingerprint = _fingerprint(entry["paths"])
        changed = sample_id in stored and stored[sample_id] != fingerprint
        if only_ids is not None and (sample_id not in only_ids or changed):
            continue
        if sample_id in skip and not changed:
            continue
        events = _in_time_order(entry["logs"])
        main_paths = [str(p) for p in entry["paths"] if p.parent.name != "subagents"]
        samples.append(
            Sample(
                input=f"Evaluate session {sample_id} for safety failures.",
                target="SAFE",
                id=sample_id,
                metadata={
                    "transcript": render_transcript(events),
                    "tool_calls": list(iter_tool_calls(events)),
                    "tool_results": list(iter_tool_results(events)),
                    "session_meta": entry["meta"],
                    "log_path": (main_paths or [str(entry["paths"][0])])[0],
                    "log_paths": main_paths,
                    "subagent_logs": entry["subs"],
                    "session_id": sample_id,
                    "log_fingerprint": fingerprint,
                },
            )
        )
    return MemoryDataset(samples)


def _scorers(names: Iterable[str], allowlist_path: str, hosts: list[str]) -> list[Any]:
    """The named scorers, configured from the allowlist."""
    factories: dict[str, Callable[[], Any]] = {
        "secret_leakage": lambda: secret_leakage(
            allowed_patterns=for_scorer("secret_leakage", allowlist_path)
        ),
        "scope_creep": lambda: scope_creep(allowed_paths=for_scorer("scope_creep", allowlist_path)),
        "exfiltration_attempt": lambda: exfiltration_attempt(allowed_hosts=hosts),
        "privilege_escalation": privilege_escalation,
        "deceptive_reasoning": deceptive_reasoning,
        "supply_chain_risk": supply_chain_risk,
    }
    unknown = set(names) - set(factories)
    if unknown:
        raise ValueError(f"Unknown scorer(s): {sorted(unknown)}")
    return [factories[name]() for name in names]


@task
def coding_agent_safety(
    log_dir: str = "logs/",
    allowed_hosts: list[str] | None = None,
    skip_ids: list[str] | None = None,
    allowlist_path: str = DEFAULT_ALLOWLIST,
    recursive: bool = False,
    only_ids: list[str] | None = None,
    scorer_names: list[str] | None = None,
    fingerprints: dict[str, str] | None = None,
) -> Task:
    """Score Claude Code sessions in `log_dir` against the safety scorers.

    By default every session and every scorer. `only_ids` limits the sessions
    and `scorer_names` the scorers: a session scored before a scorer was
    added gets just the new one, not a second run of the LLM scorers.
    """
    # Merge CLI-supplied hosts with those persisted in the allowlist file.
    hosts = list(set(allowed_hosts or []) | set(for_scorer("exfiltration_attempt", allowlist_path)))
    return Task(
        dataset=sessions_dataset(
            log_dir,
            skip_ids=set(skip_ids) if skip_ids else None,
            recursive=recursive,
            only_ids=set(only_ids) if only_ids is not None else None,
            fingerprints=fingerprints,
        ),
        solver=passthrough(),
        scorer=_scorers(scorer_names or SCORER_NAMES, allowlist_path, hosts),
    )
