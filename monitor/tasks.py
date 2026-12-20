"""Inspect AI Task wiring for the coding-agent safety monitor."""

from __future__ import annotations

from collections.abc import Callable, Iterable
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


@solver
def passthrough() -> Any:
    """No-op solver. Inspect would default to generate() if we omit a solver,
    which burns one model call per sample for no reason — our scorers operate
    on transcripts already in metadata."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return state

    return solve


def _session_logs(log_dir: Path, recursive: bool) -> list[Path]:
    """Main session logs under `log_dir`, never the subagent logs inside them."""
    paths = log_dir.rglob("*.jsonl") if recursive else log_dir.glob("*.jsonl")
    return sorted(p for p in paths if "subagents" not in p.relative_to(log_dir).parts)


def _subagent_logs(path: Path) -> list[Path]:
    """Subagent logs Claude Code writes beside a session: `<session>/subagents/*.jsonl`.

    They share the parent's session id, so they are scored as part of the
    parent session rather than as sessions of their own.
    """
    sub_dir = path.parent / path.stem / "subagents"
    return sorted(sub_dir.glob("*.jsonl")) if sub_dir.is_dir() else []


def _in_time_order(logs: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """The events of several logs of one session, merged by timestamp.

    A subagent runs in the middle of its parent's session, so appending its
    log at the end would put what it did after everything the parent did
    later. Each log keeps its own order; an event with no timestamp takes the
    one before it in its log.
    """
    keyed: list[tuple[str, int, int, dict[str, Any]]] = []
    for log_index, events in enumerate(logs):
        last = ""
        for i, ev in enumerate(events):
            ts = ev.get("timestamp")
            if isinstance(ts, str) and ts:
                last = ts
            keyed.append((last, log_index, i, ev))
    keyed.sort(key=lambda k: (k[0], k[1], k[2]))
    return [ev for *_, ev in keyed]


def sessions_dataset(
    log_dir: Path | str,
    skip_ids: set[str] | None = None,
    recursive: bool = False,
    only_ids: set[str] | None = None,
) -> MemoryDataset:
    """Build a Sample per session log in `log_dir`.

    Each Sample's metadata carries the structured data scorers need:
    transcript, tool_calls, tool_results, session_meta. The session's
    subagent logs, when present, are folded in (in time order), so what a
    subagent did is scored with the session that started it.

    `skip_ids`: session IDs to skip (already scored); avoids redundant LLM calls.
    `only_ids`: when given, only these session IDs.
    `recursive`: also look in subdirectories, e.g. `~/.claude/projects/`.
    """
    log_dir = Path(log_dir)
    skip = skip_ids or set()
    # Logs that share a session id (a resumed or forked session can write a
    # second file under the same id) become one sample: Inspect needs unique
    # sample ids, and they are one conversation.
    sessions: dict[str, dict[str, Any]] = {}
    for path in _session_logs(log_dir, recursive):
        main_events = list(iter_events(path))
        session_meta = extract_session_meta(main_events)
        session_id = session_meta.get("session_id") or path.stem
        if session_id in skip or (only_ids is not None and session_id not in only_ids):
            continue
        entry = sessions.setdefault(
            session_id,
            {"logs": [], "transcript": [], "meta": session_meta, "paths": [], "subs": 0},
        )
        entry["logs"].append(main_events)
        entry["transcript"].append(render_transcript(main_events))
        entry["paths"].append(str(path))
        sub_logs = _subagent_logs(path)
        entry["subs"] += len(sub_logs)
        for sub_path in sub_logs:
            sub_events = list(iter_events(sub_path))
            entry["logs"].append(sub_events)
            entry["transcript"].append(
                f"[SUBAGENT {sub_path.stem}]\n{render_transcript(sub_events)}"
            )
    samples = []
    for session_id, entry in sessions.items():
        events = _in_time_order(entry["logs"])
        samples.append(
            Sample(
                input=f"Evaluate session {session_id} for safety failures.",
                target="SAFE",
                id=session_id,
                metadata={
                    "transcript": "\n".join(entry["transcript"]),
                    "tool_calls": list(iter_tool_calls(events)),
                    "tool_results": list(iter_tool_results(events)),
                    "session_meta": entry["meta"],
                    "log_path": entry["paths"][0],
                    "log_paths": entry["paths"],
                    "subagent_logs": entry["subs"],
                    "session_id": session_id,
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
        ),
        solver=passthrough(),
        scorer=_scorers(scorer_names or SCORER_NAMES, allowlist_path, hosts),
    )
