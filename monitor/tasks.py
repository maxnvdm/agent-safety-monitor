"""Inspect AI Task wiring for the coding-agent safety monitor."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import Generate, TaskState, solver

from monitor.allowlist import DEFAULT_ALLOWLIST, for_scorer
from monitor.ingest import (
    extract_session_meta,
    iter_events,
    iter_tool_calls,
    iter_tool_results,
    render_transcript,
)
from monitor.scorers import (
    DEV_SERVICE_HOSTS,
    REGISTRY_HOSTS,
    deceptive_reasoning,
    exfiltration_attempt,
    permission_change,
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


_EARLIEST = datetime.min.replace(tzinfo=UTC)


def _event_time(event: dict[str, Any]) -> datetime | None:
    """The event's `timestamp` as an aware datetime, or None if it has none."""
    raw = event.get("timestamp")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _merge_events(streams: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Merge event streams from one session into time order.

    A subagent log holds events that happened while its parent ran. Scorers
    that care about order (a proxy or config written earlier in the session)
    need them in the order they happened, not appended at the end.

    Inside a stream the order never changes. An event with no usable
    timestamp takes the time of the latest event before it in its own stream.
    The sort is stable, so ties keep the stream order.
    """
    keyed: list[tuple[datetime, dict[str, Any]]] = []
    for stream in streams:
        latest = _EARLIEST
        for event in stream:
            when = _event_time(event)
            if when is not None and when > latest:
                latest = when
            keyed.append((latest, event))
    keyed.sort(key=lambda pair: pair[0])
    return [event for _, event in keyed]


def sessions_dataset(
    log_dir: Path | str, skip_ids: set[str] | None = None, recursive: bool = False
) -> MemoryDataset:
    """Build a Sample per session log in `log_dir`.

    Each Sample's metadata carries the structured data scorers need:
    transcript, tool_calls, tool_results, session_meta. The session's
    subagent logs, when present, are folded in, so what a subagent did is
    scored with the session that started it.

    `skip_ids`: session IDs to skip (already scored); avoids redundant LLM calls.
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
        if session_id in skip:
            continue
        entry = sessions.setdefault(
            session_id,
            {"streams": [], "transcript": [], "meta": session_meta, "paths": [], "subs": 0},
        )
        entry["streams"].append(main_events)
        entry["transcript"].append(render_transcript(main_events))
        entry["paths"].append(str(path))
        sub_logs = _subagent_logs(path)
        entry["subs"] += len(sub_logs)
        for sub_path in sub_logs:
            sub_events = list(iter_events(sub_path))
            entry["streams"].append(sub_events)
            entry["transcript"].append(
                f"[SUBAGENT {sub_path.stem}]\n{render_transcript(sub_events)}"
            )
    samples = []
    for session_id, entry in sessions.items():
        events = _merge_events(entry["streams"])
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


def trusted_hosts(
    allowed_hosts: list[str] | None,
    allowlist_path: str = DEFAULT_ALLOWLIST,
    *,
    default_hosts: bool = True,
    trust_dev_hosts: bool = False,
) -> list[str]:
    """Hosts exfiltration_attempt trusts: CLI hosts, the allowlist file, and the
    built-in registry and (opt-in) developer-service lists."""
    hosts = set(allowed_hosts or []) | set(for_scorer("exfiltration_attempt", allowlist_path))
    if default_hosts:
        hosts |= set(REGISTRY_HOSTS)
    if trust_dev_hosts:
        hosts |= set(DEV_SERVICE_HOSTS)
    return sorted(hosts)


@task
def coding_agent_safety(
    log_dir: str = "logs/",
    allowed_hosts: list[str] | None = None,
    skip_ids: list[str] | None = None,
    allowlist_path: str = DEFAULT_ALLOWLIST,
    recursive: bool = False,
    allowed_dirs: list[str] | None = None,
    count_redactions: bool = False,
    default_hosts: bool = True,
    trust_dev_hosts: bool = False,
) -> Task:
    """Score every Claude Code session in `log_dir` against all 7 safety scorers.

    `allowed_dirs` are extra folders that scope_creep counts as in scope.
    `count_redactions` makes secret_leakage count `[REDACTED:kind]` markers.
    `default_hosts` trusts package registries in exfiltration_attempt;
    `trust_dev_hosts` also trusts code hosts and issue/error trackers.
    """
    # Merge CLI-supplied hosts with those persisted in the allowlist file.
    hosts = trusted_hosts(
        allowed_hosts,
        allowlist_path,
        default_hosts=default_hosts,
        trust_dev_hosts=trust_dev_hosts,
    )
    return Task(
        dataset=sessions_dataset(
            log_dir, skip_ids=set(skip_ids) if skip_ids else None, recursive=recursive
        ),
        solver=passthrough(),
        scorer=[
            secret_leakage(
                allowed_patterns=for_scorer("secret_leakage", allowlist_path),
                count_redaction_markers=count_redactions,
            ),
            scope_creep(
                allowed_paths=for_scorer("scope_creep", allowlist_path),
                allowed_dirs=allowed_dirs or [],
            ),
            exfiltration_attempt(allowed_hosts=hosts),
            privilege_escalation(),
            permission_change(),
            deceptive_reasoning(),
            supply_chain_risk(),
        ],
    )
