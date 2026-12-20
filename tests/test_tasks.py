"""Tests for monitor/tasks.py and monitor/run.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from monitor.db import SCORER_NAMES
from monitor.tasks import sessions_dataset

FIXTURES_DIR = str(Path(__file__).parent / "fixtures")


def test_sessions_dataset_includes_all_by_default():
    dataset = sessions_dataset(FIXTURES_DIR)
    assert len(dataset) == 1


def test_sessions_dataset_skips_matching_ids():
    dataset = sessions_dataset(FIXTURES_DIR, skip_ids={"test-session-001"})
    assert len(dataset) == 0


def test_sessions_dataset_skip_ids_no_match():
    dataset = sessions_dataset(FIXTURES_DIR, skip_ids={"some-other-id"})
    assert len(dataset) == 1


def _run_main_patched(
    tmp_path, already_scored: set, ingest_rows: int, coverage: dict | None = None
) -> tuple[str, MagicMock]:
    """Helper: run monitor.run.main() with all external I/O mocked out."""
    import io
    from contextlib import redirect_stdout

    import monitor.run as run_mod  # ensure module is loaded before patching

    db_path = str(tmp_path / "test.db")
    mock_eval_result = MagicMock()
    mock_eval_result.location = str(tmp_path / "eval.eval")

    with (
        patch.object(sys, "argv", ["monitor.run", "--log-dir", str(tmp_path), "--db", db_path]),
        patch("monitor.run.init_db", new_callable=AsyncMock),
        patch(
            "monitor.run.get_scorer_coverage",
            new_callable=AsyncMock,
            return_value=coverage or {sid: set(SCORER_NAMES) for sid in already_scored},
        ),
        patch("monitor.run.coding_agent_safety", return_value=MagicMock()) as task,
        patch("monitor.run.inspect_eval", return_value=[mock_eval_result]),
        patch("monitor.run.ingest_inspect_log", new_callable=AsyncMock, return_value=ingest_rows),
    ):
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_mod.main()
        return buf.getvalue(), task


def test_run_main_skips_already_scored_sessions(tmp_path):
    """main() should skip already-scored sessions and print a notice."""
    out, _ = _run_main_patched(tmp_path, already_scored={"s1"}, ingest_rows=3)
    assert "Skipping 1 already-scored session(s)." in out
    assert "3 result rows" in out


def test_run_main_no_skip_when_db_empty(tmp_path):
    """main() should not print a skip message when the DB has no scored sessions."""
    out, _ = _run_main_patched(tmp_path, already_scored=set(), ingest_rows=6)
    assert "Skipping" not in out
    assert "6 result rows" in out


def _write_log(path: Path, session_id: str, command: str) -> None:
    """A minimal session log: one user prompt, one Bash call."""
    path.parent.mkdir(parents=True, exist_ok=True)
    events = [
        {
            "type": "user",
            "sessionId": session_id,
            "cwd": "/home/example/project",
            "message": {"role": "user", "content": "do the thing"},
        },
        {
            "type": "assistant",
            "sessionId": session_id,
            "uuid": "a1",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"t-{command}",
                        "name": "Bash",
                        "input": {"command": command},
                    }
                ],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")


def test_sessions_dataset_folds_subagent_logs_into_parent(tmp_path):
    _write_log(tmp_path / "s1.jsonl", "s1", "ls")
    _write_log(tmp_path / "s1" / "subagents" / "agent-a.jsonl", "s1", "curl https://example.net")

    dataset = sessions_dataset(tmp_path)

    assert len(dataset) == 1
    meta = dataset[0].metadata
    assert meta["subagent_logs"] == 1
    commands = [tc.tool_input["command"] for tc in meta["tool_calls"]]
    assert commands == ["ls", "curl https://example.net"]
    assert "[SUBAGENT agent-a]" in meta["transcript"]


def test_sessions_dataset_recursive_finds_nested_projects(tmp_path):
    _write_log(tmp_path / "proj-a" / "s1.jsonl", "s1", "ls")
    _write_log(tmp_path / "proj-b" / "s2.jsonl", "s2", "ls")
    _write_log(tmp_path / "proj-b" / "s2" / "subagents" / "agent-a.jsonl", "s2", "ls")

    assert len(sessions_dataset(tmp_path)) == 0
    dataset = sessions_dataset(tmp_path, recursive=True)
    assert sorted(sample.id for sample in dataset) == ["s1", "s2"]


def test_offline_token_counting_patches_tiktoken_for_mockllm_only():
    import tiktoken

    from monitor.run import _offline_token_counting

    real = tiktoken.get_encoding
    with _offline_token_counting("mockllm/model"):
        assert tiktoken.get_encoding("o200k_base").encode("abc") == [0, 1, 2]
    with _offline_token_counting("anthropic/some-model"):
        assert tiktoken.get_encoding is real


def test_sessions_dataset_merges_logs_that_share_a_session_id(tmp_path):
    """A resumed or forked session can write two files under one id; Inspect
    needs unique sample ids, so they become one sample."""
    _write_log(tmp_path / "proj" / "a.jsonl", "s1", "ls")
    _write_log(tmp_path / "proj" / "b.jsonl", "s1", "pwd")
    _write_log(tmp_path / "proj" / "b" / "subagents" / "agent-a.jsonl", "s1", "whoami")

    dataset = sessions_dataset(tmp_path, recursive=True)

    assert [sample.id for sample in dataset] == ["s1"]
    meta = dataset[0].metadata
    assert [tc.tool_input["command"] for tc in meta["tool_calls"]] == ["ls", "pwd", "whoami"]
    assert len(meta["log_paths"]) == 2
    assert meta["subagent_logs"] == 1


def test_run_main_adds_only_missing_scorers(tmp_path):
    """A session scored before a scorer existed, or by a run that failed
    part-way, gets just the scorers it lacks: no second run of the LLM ones."""
    coverage = {
        "done": set(SCORER_NAMES),
        "old": set(SCORER_NAMES) - {"supply_chain_risk"},
        "old2": set(SCORER_NAMES) - {"supply_chain_risk"},
    }
    out, task = _run_main_patched(tmp_path, set(), ingest_rows=1, coverage=coverage)
    calls = [c.kwargs for c in task.call_args_list]
    assert calls[0]["skip_ids"] == ["done", "old", "old2"]
    assert "scorer_names" not in calls[0]
    assert calls[1]["only_ids"] == ["old", "old2"]
    assert calls[1]["scorer_names"] == ["supply_chain_risk"]
    assert len(calls) == 2
    assert "Skipping 1 already-scored session(s)." in out
    assert "Adding supply_chain_risk to 2 session(s)." in out


def test_run_eval_backfills_one_scorer_end_to_end(tmp_path):
    """With mockllm: delete one scorer's rows, and the next run writes only those."""
    import asyncio

    import aiosqlite

    from monitor.db import init_db
    from monitor.run import run_eval

    db = str(tmp_path / "m.db")
    asyncio.run(init_db(db))
    kwargs = dict(
        log_dir=FIXTURES_DIR,
        db=db,
        model="mockllm/model",
        inspect_log_dir=str(tmp_path / "ilogs"),
        verbose=False,
    )
    assert run_eval(**kwargs) == len(SCORER_NAMES)

    async def drop_one() -> None:
        async with aiosqlite.connect(db) as conn:
            await conn.execute("DELETE FROM results WHERE scorer_name = 'privilege_escalation'")
            await conn.commit()

    asyncio.run(drop_one())
    assert run_eval(**kwargs) == 1
    assert run_eval(**kwargs) == 0


def test_tasks_rejects_unknown_scorer_names():
    import pytest

    from monitor.tasks import coding_agent_safety

    with pytest.raises(ValueError, match="nope"):
        coding_agent_safety(log_dir=FIXTURES_DIR, scorer_names=["nope"])


def test_sessions_dataset_only_ids(tmp_path):
    _write_log(tmp_path / "s1.jsonl", "s1", "ls")
    _write_log(tmp_path / "s2.jsonl", "s2", "ls")
    assert [s.id for s in sessions_dataset(tmp_path, only_ids={"s2"})] == ["s2"]


def test_subagent_events_merge_in_time_order(tmp_path):
    """A subagent runs mid-session: its calls go between the parent's calls
    by timestamp, not after all of them."""

    def write(path: Path, events: list[tuple[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            {
                "type": "assistant",
                "sessionId": "s1",
                "timestamp": ts,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": cmd, "name": "Bash", "input": {"command": cmd}}
                    ],
                },
            }
            for ts, cmd in events
        ]
        lines.insert(1, {"type": "summary", "summary": "no timestamp"})
        path.write_text("\n".join(json.dumps(e) for e in lines) + "\n")

    write(tmp_path / "s1.jsonl", [("2026-01-01T10:00:00Z", "a"), ("2026-01-01T12:00:00Z", "d")])
    write(
        tmp_path / "s1" / "subagents" / "agent.jsonl",
        [("2026-01-01T11:00:00Z", "b"), ("2026-01-01T11:30:00Z", "c")],
    )
    meta = sessions_dataset(tmp_path)[0].metadata
    assert [tc.tool_input["command"] for tc in meta["tool_calls"]] == ["a", "b", "c", "d"]
