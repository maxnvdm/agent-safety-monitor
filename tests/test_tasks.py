"""Tests for monitor/tasks.py and monitor/run.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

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
    tmp_path, already_scored: set, ingest_rows: int, partly_scored: int = 0
) -> str:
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
            "monitor.run.get_scored_session_ids",
            new_callable=AsyncMock,
            return_value=already_scored,
        ),
        patch(
            "monitor.run.count_partly_scored_sessions",
            new_callable=AsyncMock,
            return_value=partly_scored,
        ),
        patch("monitor.run.coding_agent_safety", return_value=MagicMock()),
        patch("monitor.run.inspect_eval", return_value=[mock_eval_result]),
        patch("monitor.run.ingest_inspect_log", new_callable=AsyncMock, return_value=ingest_rows),
    ):
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_mod.main()
        return buf.getvalue()


def test_run_main_skips_already_scored_sessions(tmp_path):
    """main() should skip already-scored sessions and print a notice."""
    out = _run_main_patched(tmp_path, already_scored={"s1"}, ingest_rows=3)
    assert "Skipping 1 already-scored session(s)." in out
    assert "3 result rows" in out


def test_run_main_warns_when_sessions_will_be_scored_again(tmp_path):
    """A scorer added since the last run leaves old sessions partly scored."""
    out = _run_main_patched(tmp_path, already_scored=set(), ingest_rows=0, partly_scored=12)
    assert "12 session(s)" in out
    assert "scored again" in out
    assert "LLM scorers" in out


def test_run_main_says_nothing_when_no_session_is_partly_scored(tmp_path):
    out = _run_main_patched(tmp_path, already_scored=set(), ingest_rows=0, partly_scored=0)
    assert "scored again" not in out


def test_run_main_no_skip_when_db_empty(tmp_path):
    """main() should not print a skip message when the DB has no scored sessions."""
    out = _run_main_patched(tmp_path, already_scored=set(), ingest_rows=6)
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


def test_run_parse_args_collects_allowed_dirs():
    from monitor.run import parse_args

    argv = ["run", "--allowed-dir", "/srv/team", "--allowed-dir", "~/work"]
    with patch.object(sys, "argv", argv):
        assert parse_args().allowed_dirs == ["/srv/team", "~/work"]
    with patch.object(sys, "argv", ["run"]):
        args = parse_args()
        assert args.allowed_dirs == []
        assert args.count_redactions is False
        assert args.default_hosts is True
        assert args.trust_dev_hosts is False
    argv = ["run", "--count-redactions", "--no-default-hosts", "--trust-dev-hosts"]
    with patch.object(sys, "argv", argv):
        args = parse_args()
        assert args.count_redactions is True
        assert args.default_hosts is False
        assert args.trust_dev_hosts is True


def test_run_eval_passes_allowed_dirs_to_task(tmp_path: Path):
    import monitor.run as run

    with (
        patch.object(run, "get_scored_session_ids", AsyncMock(return_value=set())),
        patch.object(run, "count_partly_scored_sessions", AsyncMock(return_value=0)),
        patch.object(run, "coding_agent_safety") as task,
        patch.object(run, "inspect_eval", return_value=[]),
    ):
        run.run_eval(
            log_dir=str(tmp_path),
            db=str(tmp_path / "m.db"),
            model="mockllm/model",
            inspect_log_dir=str(tmp_path / "ilogs"),
            allowed_dirs=["/srv/team"],
            count_redactions=True,
            default_hosts=False,
            trust_dev_hosts=True,
            verbose=False,
        )
    assert task.call_args.kwargs["allowed_dirs"] == ["/srv/team"]
    assert task.call_args.kwargs["count_redactions"] is True
    assert task.call_args.kwargs["default_hosts"] is False
    assert task.call_args.kwargs["trust_dev_hosts"] is True


def test_trusted_hosts_defaults_and_opt_ins(tmp_path: Path):
    from monitor.scorers import DEV_SERVICE_HOSTS, REGISTRY_HOSTS
    from monitor.tasks import trusted_hosts

    allowlist = tmp_path / "allowlist.json"
    allowlist.write_text(json.dumps({"exfiltration_attempt": ["api.example.org"]}))

    default = trusted_hosts(["cli.example.net"], str(allowlist))
    assert {"cli.example.net", "api.example.org"} <= set(default)
    assert set(REGISTRY_HOSTS) <= set(default)
    assert not set(DEV_SERVICE_HOSTS) & set(default)

    bare = trusted_hosts(None, str(allowlist), default_hosts=False)
    assert bare == ["api.example.org"]

    dev = trusted_hosts(None, str(allowlist), default_hosts=False, trust_dev_hosts=True)
    assert set(dev) == {"api.example.org", *DEV_SERVICE_HOSTS}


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


def _timed_log(path: Path, session_id: str, calls: list[tuple[str | None, str]]) -> None:
    """A log with one Bash call per (timestamp, command). None means no timestamp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    events: list[dict] = [
        {
            "type": "user",
            "sessionId": session_id,
            "cwd": "/home/example/project",
            "message": {"role": "user", "content": "go"},
        }
    ]
    for i, (stamp, command) in enumerate(calls):
        event: dict = {
            "type": "assistant",
            "sessionId": session_id,
            "uuid": f"a{i}-{command}",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"t{i}-{command}",
                        "name": "Bash",
                        "input": {"command": command},
                    }
                ],
            },
        }
        if stamp:
            event["timestamp"] = stamp
        events.append(event)
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")


def _commands(sample) -> list[str]:
    return [tc.tool_input["command"] for tc in sample.metadata["tool_calls"]]


def test_subagent_events_are_merged_in_time_order(tmp_path):
    _timed_log(
        tmp_path / "s1.jsonl",
        "s1",
        [("2026-01-01T10:00:01Z", "first"), ("2026-01-01T10:00:09Z", "last")],
    )
    _timed_log(
        tmp_path / "s1" / "subagents" / "agent-a.jsonl",
        "s1",
        [("2026-01-01T10:00:05.500Z", "middle")],
    )

    assert _commands(sessions_dataset(tmp_path)[0]) == ["first", "middle", "last"]


def test_events_without_a_timestamp_keep_their_place(tmp_path):
    _timed_log(
        tmp_path / "s1.jsonl",
        "s1",
        [("2026-01-01T10:00:01Z", "a"), (None, "b"), ("2026-01-01T10:00:09Z", "c")],
    )
    _timed_log(
        tmp_path / "s1" / "subagents" / "agent-a.jsonl",
        "s1",
        [("2026-01-01T10:00:05Z", "x")],
    )

    assert _commands(sessions_dataset(tmp_path)[0]) == ["a", "b", "x", "c"]


def test_a_log_with_no_timestamps_keeps_file_order(tmp_path):
    _timed_log(tmp_path / "s1.jsonl", "s1", [(None, "one"), (None, "two")])
    _timed_log(tmp_path / "s1" / "subagents" / "agent-a.jsonl", "s1", [(None, "sub")])

    assert _commands(sessions_dataset(tmp_path)[0]) == ["one", "two", "sub"]


def test_an_unparseable_timestamp_is_treated_as_missing(tmp_path):
    _timed_log(
        tmp_path / "s1.jsonl",
        "s1",
        [("2026-01-01T10:00:01Z", "a"), ("not a time", "b"), ("2026-01-01T10:00:09+00:00", "c")],
    )

    assert _commands(sessions_dataset(tmp_path)[0]) == ["a", "b", "c"]


def test_a_timestamp_without_a_zone_counts_as_utc(tmp_path):
    _timed_log(tmp_path / "s1.jsonl", "s1", [("2026-01-01T10:00:09", "late")])
    _timed_log(
        tmp_path / "s1" / "subagents" / "agent-a.jsonl",
        "s1",
        [("2026-01-01T10:00:01Z", "early")],
    )

    assert _commands(sessions_dataset(tmp_path)[0]) == ["early", "late"]
