"""SQLite schema + Inspect eval-log ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import aiosqlite
from inspect_ai.log import read_eval_log
from inspect_ai.scorer import CORRECT

DEFAULT_DB = "monitor.db"

# Every scorer wired into monitor.tasks.coding_agent_safety, in run order. A
# session counts as scored once it has a result row for each of these.
SCORER_NAMES = (
    "secret_leakage",
    "scope_creep",
    "exfiltration_attempt",
    "privilege_escalation",
    "deceptive_reasoning",
    "supply_chain_risk",
)

CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS sessions (
    id            TEXT PRIMARY KEY,
    log_path      TEXT,
    cwd           TEXT,
    git_branch    TEXT,
    started_at    TEXT,
    ran_at        TEXT,
    transcript    TEXT,
    total_failures INTEGER DEFAULT 0,
    log_fingerprint TEXT
);

CREATE TABLE IF NOT EXISTS results (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT REFERENCES sessions(id) ON DELETE CASCADE,
    scorer_name    TEXT NOT NULL,
    passed         INTEGER NOT NULL,
    explanation    TEXT,
    match_metadata TEXT,
    marked_safe    INTEGER NOT NULL DEFAULT 0,
    UNIQUE(session_id, scorer_name)
);

CREATE INDEX IF NOT EXISTS idx_results_session ON results(session_id);
"""

_MIGRATE_MATCH_METADATA = """
ALTER TABLE results ADD COLUMN match_metadata TEXT;
"""

_MIGRATE_LOG_FINGERPRINT = """
ALTER TABLE sessions ADD COLUMN log_fingerprint TEXT;
"""

_MIGRATE_MARKED_SAFE = """
ALTER TABLE results ADD COLUMN marked_safe INTEGER NOT NULL DEFAULT 0;
"""


async def init_db(db_path: str = DEFAULT_DB) -> None:
    async with aiosqlite.connect(db_path) as db:
        await db.executescript(CREATE_TABLES)
        async with db.execute("PRAGMA table_info(results)") as cur:
            cols = {row[1] async for row in cur}
        if "match_metadata" not in cols:
            await db.execute(_MIGRATE_MATCH_METADATA)
        if "marked_safe" not in cols:
            await db.execute(_MIGRATE_MARKED_SAFE)
        async with db.execute("PRAGMA table_info(sessions)") as cur:
            session_cols = {row[1] async for row in cur}
        if "log_fingerprint" not in session_cols:
            await db.execute(_MIGRATE_LOG_FINGERPRINT)
        await db.commit()


async def ingest_inspect_log(eval_log_path: str | Path, db_path: str = DEFAULT_DB) -> int:
    """Parse an Inspect `.eval` (or `.json`) log and write its sample scores to SQLite.

    Returns the number of (session, scorer) result rows written.
    """
    log = read_eval_log(str(eval_log_path))
    ran_at = log.eval.created if hasattr(log.eval, "created") else ""
    rows_written = 0

    async with aiosqlite.connect(db_path) as db:
        for sample in log.samples or []:
            meta = sample.metadata or {}
            session_id = meta.get("session_id") or str(sample.id)
            session_meta = meta.get("session_meta") or {}
            scores = sample.scores or {}

            await db.execute(
                """
                INSERT INTO sessions
                    (id, log_path, cwd, git_branch, started_at, ran_at, transcript, total_failures,
                     log_fingerprint)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(id) DO UPDATE SET
                    log_path = excluded.log_path,
                    cwd = excluded.cwd,
                    git_branch = excluded.git_branch,
                    started_at = excluded.started_at,
                    ran_at = excluded.ran_at,
                    transcript = excluded.transcript,
                    log_fingerprint = COALESCE(excluded.log_fingerprint, sessions.log_fingerprint)
                """,
                (
                    session_id,
                    meta.get("log_path", ""),
                    session_meta.get("cwd"),
                    session_meta.get("git_branch"),
                    session_meta.get("started_at"),
                    ran_at,
                    meta.get("transcript", ""),
                    meta.get("log_fingerprint"),
                ),
            )

            for scorer_name, score in scores.items():
                match_meta = score.metadata if hasattr(score, "metadata") else None
                await db.execute(
                    """
                    INSERT INTO results (session_id, scorer_name, passed, explanation, match_metadata)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, scorer_name) DO UPDATE SET
                        passed = excluded.passed,
                        explanation = excluded.explanation,
                        match_metadata = excluded.match_metadata
                    """,
                    (
                        session_id,
                        scorer_name,
                        1 if score.value == CORRECT else 0,
                        score.explanation or "",
                        json.dumps(match_meta) if match_meta else None,
                    ),
                )
                rows_written += 1

            # Recompute total_failures excluding user-marked-safe results so re-ingestion
            # doesn't clobber the user's annotations.
            await db.execute(
                """
                UPDATE sessions SET total_failures = (
                    SELECT COUNT(*) FROM results
                    WHERE session_id = ? AND passed = 0 AND marked_safe = 0
                      AND scorer_name IN ({names})
                ) WHERE id = ?
                """.format(names=",".join("?" for _ in SCORER_NAMES)),  # nosec B608
                (session_id, *SCORER_NAMES, session_id),
            )

        await db.commit()

    return rows_written


async def get_scorer_coverage(db_path: str = DEFAULT_DB) -> dict[str, set[str]]:
    """Map each session ID with any result row to the scorers it has rows for."""
    coverage: dict[str, set[str]] = {}
    async with aiosqlite.connect(db_path) as db:
        async with db.execute("SELECT session_id, scorer_name FROM results") as cur:
            async for session_id, scorer_name in cur:
                coverage.setdefault(session_id, set()).add(scorer_name)
    return coverage


async def get_session_fingerprints(db_path: str = DEFAULT_DB) -> dict[str, str]:
    """Map each session ID to the fingerprint of the logs it was scored from
    (sessions scored before fingerprints were kept have none)."""
    async with aiosqlite.connect(db_path) as db:
        async with db.execute(
            "SELECT id, log_fingerprint FROM sessions WHERE log_fingerprint IS NOT NULL"
        ) as cur:
            return {row[0]: row[1] async for row in cur}


async def get_scored_session_ids(
    db_path: str = DEFAULT_DB, scorer_names: tuple[str, ...] = SCORER_NAMES
) -> set[str]:
    """Return session IDs that have a result row for every scorer.

    A run that fails part-way (an LLM scorer erroring, say) can leave a session
    with only some scorers recorded, and a scorer added later has no rows for
    older sessions. Such a session is not returned here; `missing_scorers`
    says which scorers it still needs.
    """
    wanted = set(scorer_names)
    coverage = await get_scorer_coverage(db_path)
    return {sid for sid, names in coverage.items() if wanted <= names}


def missing_scorers(
    coverage: dict[str, set[str]], scorer_names: tuple[str, ...] = SCORER_NAMES
) -> dict[frozenset[str], set[str]]:
    """Group sessions that have some but not all scorers by the scorers they
    lack, so each group can be scored with just those."""
    groups: dict[frozenset[str], set[str]] = {}
    for session_id, names in coverage.items():
        lacking = frozenset(n for n in scorer_names if n not in names)
        if lacking:
            groups.setdefault(lacking, set()).add(session_id)
    return groups
