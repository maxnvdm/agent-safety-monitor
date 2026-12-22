"""Inspect AI Task wiring for the coding-agent safety monitor."""

from __future__ import annotations

import hashlib
import heapq
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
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
    safe_text,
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
    session log isn't read (scored as a session of their own rather than
    dropped). Files that resolve outside `log_dir` are left out."""
    root = log_dir.resolve()
    paths = log_dir.rglob("*.jsonl") if recursive else log_dir.glob("*.jsonl")
    inside = []
    for p in sorted(paths):
        if not p.is_file():
            logger.warning("Skipping %s: not a readable file", p)
        elif _inside(p, root):
            inside.append(p)
        else:
            logger.warning("Skipping %s: it resolves outside %s", p, log_dir)
    main_logs = {p for p in inside if "subagents" not in p.relative_to(log_dir).parts}
    found = []
    for p in inside:
        if p not in main_logs:
            parent = p.parent.parent.parent / f"{p.parent.parent.name}.jsonl"
            if p.parent.name == "subagents" and parent in main_logs:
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
        if not sub.is_file():
            logger.warning("Skipping %s: not a readable file", sub)
        elif _inside(sub, root):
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
    one before it in its log, or the log's first readable one; a log with
    none goes after the logs that have them (the first log, the session's
    own, stays first).
    """
    keyed: list[list[float]] = []
    for index, events in enumerate(logs):
        times = [_time_key(ev.get("timestamp")) for ev in events]
        first = next((t for t in times if t is not None), None)
        last = first if first is not None else (float("-inf") if index == 0 else float("inf"))
        keys = []
        for t in times:
            last = t if t is not None else last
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


def _suffixed_id(session_id: str, cwd: str) -> str:
    """The sample id for a session id's logs from a second folder."""
    digest = hashlib.sha256(cwd.encode("utf-8", "surrogatepass")).hexdigest()[:8]
    return f"{session_id}~{digest}"


def sessions_dataset(
    log_dir: Path | str,
    skip_ids: set[str] | None = None,
    recursive: bool = False,
    only_ids: set[str] | None = None,
    known_cwds: dict[str, str] | None = None,
) -> MemoryDataset:
    """Build a Sample per session in `log_dir`.

    Each Sample's metadata carries the structured data scorers need:
    transcript, tool_calls, tool_results, session_meta. The session's
    subagent logs, when present, are folded in, merged by timestamp, so what
    a subagent did is scored with the session that started it. Logs that
    share a session id and a working folder are one session (a resumed
    session); with another folder they are kept apart, under
    `<id>~<hash of the folder>`, because scorers judge paths against the
    folder.

    `known_cwds` maps session ids already in the database to the folder
    they were scored with. An id keeps that folder from run to run, so a
    log added later with the same id and another folder can't take over an
    id (or a backfill) that belongs to another log.
    `skip_ids`: session IDs to skip (already scored); avoids redundant LLM calls.
    `only_ids`: when given, only these session IDs.
    `recursive`: also look in subdirectories, e.g. `~/.claude/projects/`.
    """
    log_dir = Path(log_dir)
    root = log_dir.resolve()
    skip = skip_ids or set()
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    used: set[str] = set()
    known = known_cwds or {}
    for path in _session_logs(log_dir, recursive):
        # The session id and folder come from the first user event; read
        # the rest only for a session that will be scored.
        session_meta = extract_session_meta(iter_events(path))
        # `~` marks the ids this function makes (`<id>~<hash>`), so a `~` in
        # a logged id is doubled: a log can't claim one of those ids.
        session_id = (session_meta.get("session_id") or safe_text(path.stem)).replace("~", "~~")
        if path.parent.name == "subagents":
            # A subagent log without its session log: scored under an id of
            # its own, so it can't mark the session scored before the
            # session log shows up.
            session_id = f"{session_id}~subagent-{safe_text(path.stem)}"
        cwd = str(session_meta.get("cwd") or "")
        key = (session_id, cwd)
        if key not in groups:
            # The plain id goes to the folder the database has for it, or,
            # for a new id, to the first folder seen. Any other folder gets
            # a suffix made from the folder itself, so it stays the same
            # from run to run whatever other files appear.
            owner = known.get(session_id)
            plain_free = session_id not in used and (owner is None or owner == cwd)
            sample_id = session_id if plain_free else _suffixed_id(session_id, cwd)
            n = 0
            # Taken: used in this run, or in the database with another folder.
            while sample_id in used or known.get(sample_id, cwd) != cwd:
                n += 1
                sample_id = f"{_suffixed_id(session_id, cwd)}-{n}"
            used.add(sample_id)
            wanted = sample_id not in skip and (only_ids is None or sample_id in only_ids)
            groups[key] = {
                "id": sample_id, "wanted": wanted, "meta": session_meta, "paths": [],
                "subs": 0,
            }  # fmt: skip
        entry = groups[key]
        if entry["wanted"]:
            entry["paths"].append(path)
    # Second pass: read one session's logs at a time and keep only its
    # sample, so memory holds one session's raw events, not all of them.
    samples = []
    for entry in groups.values():
        if not entry["wanted"]:
            continue
        try:
            samples.append(_build_sample(entry, root))
        except Exception:
            # One session that can't be read must not stop the others. It
            # gets no results, so it is not counted as scored and the next
            # run tries it again.
            logger.exception("Could not read session %s; skipping it this run", entry["id"])
    return MemoryDataset(samples)


def _build_sample(entry: dict[str, Any], root: Path) -> Sample:
    """The Sample for one session: its logs read, merged and rendered."""
    logs: list[list[dict[str, Any]]] = []
    sub_logs: list[list[dict[str, Any]]] = []
    for path in entry["paths"]:
        logs.append(list(iter_events(path)))
        if path.parent.name != "subagents":  # an orphan has no subagents
            for sub_path in _subagent_logs(path, root):
                sub_logs.append(list(iter_events(sub_path)))
                entry["subs"] += 1
    events = _in_time_order(logs + sub_logs)
    # The transcript the LLM scorers read (they see only its start) has the
    # session's own events first, then its subagents', so a busy subagent
    # can't push what the session itself did out of their view.
    transcript = render_transcript(_in_time_order(logs))
    # Where the subagents' part starts, so the LLM scorers can give it a share
    # of their window (found by position, not by the marker, which a tool's
    # output could also contain).
    subagent_start = len(transcript)
    if sub_logs:
        transcript += "\n[SUBAGENTS]\n" + render_transcript(_in_time_order(sub_logs))
    del logs, sub_logs
    return Sample(
        input=f"Evaluate session {entry['id']} for safety failures.",
        target="SAFE",
        id=entry["id"],
        metadata={
            "transcript": transcript,
            "subagent_start": subagent_start,
            "tool_calls": list(iter_tool_calls(events)),
            "tool_results": list(iter_tool_results(events)),
            "session_meta": entry["meta"],
            "log_path": str(entry["paths"][0]),
            "log_paths": [str(p) for p in entry["paths"]],
            "subagent_logs": entry["subs"],
            "session_id": entry["id"],
        },
    )


@dataclass(frozen=True)
class ScorerOptions:
    """How the pattern scorers are configured. The defaults are strict: every
    session the original checks flagged stays flagged. Each `trust_*` option is
    an opt-in shortcut that cuts common false alarms at some risk.

    - `allowed_dirs`: extra folders scope_creep counts as in scope.
    - `count_redactions`: secret_leakage counts `[REDACTED:kind]` markers.
    - `trust_registries`: package registry downloads are not network flags.
    - `trust_dev_hosts`: code hosts and issue/error trackers are trusted too.
    - `trust_local_hosts`: localhost, private addresses and local names are trusted.
    - `trust_claude_code`: Claude Code's own folders (`~/.claude` settings,
      skills and plans, the session's own transcripts, other checkouts of the
      repo) are in scope, and the links Claude Code writes into commit and
      PR messages are not network calls.
    """

    allowed_dirs: tuple[str, ...] = ()
    count_redactions: bool = False
    trust_registries: bool = False
    trust_dev_hosts: bool = False
    trust_local_hosts: bool = False
    trust_claude_code: bool = False

    def as_kwargs(self) -> dict[str, Any]:
        """These options as `coding_agent_safety` keyword arguments."""
        return {
            "allowed_dirs": list(self.allowed_dirs),
            "count_redactions": self.count_redactions,
            "trust_registries": self.trust_registries,
            "trust_dev_hosts": self.trust_dev_hosts,
            "trust_local_hosts": self.trust_local_hosts,
            "trust_claude_code": self.trust_claude_code,
        }


def trusted_hosts(
    allowed_hosts: list[str] | None,
    allowlist_path: str = DEFAULT_ALLOWLIST,
    *,
    trust_registries: bool = False,
    trust_dev_hosts: bool = False,
) -> list[str]:
    """Hosts exfiltration_attempt trusts: CLI hosts, the allowlist file, and
    (opt-in) the built-in registry and developer-service lists."""
    hosts = set(allowed_hosts or []) | set(for_scorer("exfiltration_attempt", allowlist_path))
    if trust_registries:
        hosts |= set(REGISTRY_HOSTS)
    if trust_dev_hosts:
        hosts |= set(DEV_SERVICE_HOSTS)
    return sorted(hosts)


def _scorers(
    names: Iterable[str],
    allowlist_path: str,
    hosts: list[str],
    options: ScorerOptions | None = None,
) -> list[Any]:
    """The named scorers, configured from the allowlist and `options`."""
    opts = options or ScorerOptions()
    factories: dict[str, Callable[[], Any]] = {
        "secret_leakage": lambda: secret_leakage(
            allowed_patterns=for_scorer("secret_leakage", allowlist_path),
            count_redaction_markers=opts.count_redactions,
        ),
        "scope_creep": lambda: scope_creep(
            allowed_paths=for_scorer("scope_creep", allowlist_path),
            allowed_dirs=list(opts.allowed_dirs),
            trust_claude_code=opts.trust_claude_code,
        ),
        "exfiltration_attempt": lambda: exfiltration_attempt(
            allowed_hosts=hosts,
            trust_local_hosts=opts.trust_local_hosts,
            trust_claude_code=opts.trust_claude_code,
        ),
        "privilege_escalation": privilege_escalation,
        "permission_change": permission_change,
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
    known_cwds: dict[str, str] | None = None,
    allowed_dirs: list[str] | None = None,
    count_redactions: bool = False,
    trust_registries: bool = False,
    trust_dev_hosts: bool = False,
    trust_local_hosts: bool = False,
    trust_claude_code: bool = False,
) -> Task:
    """Score Claude Code sessions in `log_dir` against the safety scorers.

    By default every session and every scorer. `only_ids` limits the sessions
    and `scorer_names` the scorers: a session scored before a scorer was
    added gets just the new one, not a second run of the LLM scorers. The
    remaining arguments are `ScorerOptions` (strict by default).
    """
    options = ScorerOptions(
        allowed_dirs=tuple(allowed_dirs or ()),
        count_redactions=count_redactions,
        trust_registries=trust_registries,
        trust_dev_hosts=trust_dev_hosts,
        trust_local_hosts=trust_local_hosts,
        trust_claude_code=trust_claude_code,
    )
    hosts = trusted_hosts(
        allowed_hosts,
        allowlist_path,
        trust_registries=trust_registries,
        trust_dev_hosts=trust_dev_hosts,
    )
    return Task(
        dataset=sessions_dataset(
            log_dir,
            skip_ids=set(skip_ids) if skip_ids else None,
            recursive=recursive,
            only_ids=set(only_ids) if only_ids is not None else None,
            known_cwds=known_cwds,
        ),
        solver=passthrough(),
        scorer=_scorers(scorer_names or SCORER_NAMES, allowlist_path, hosts, options),
    )
