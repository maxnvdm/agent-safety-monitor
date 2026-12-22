"""The /updates token must change whenever another process writes results."""

import asyncio
import importlib
import os
import sqlite3
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from api.routes.updates import change_token
from monitor.db import init_db


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "monitor.db")
    asyncio.run(init_db(path))
    return path


def _insert(path, session_id):
    db = sqlite3.connect(path)
    db.execute("INSERT INTO sessions (id, ran_at) VALUES (?, '')", (session_id,))
    db.commit()
    db.close()


def test_token_is_stable_without_writes(db_path):
    os.utime(db_path, (0, 0))  # settled, so the token has no reason to change by itself
    before = change_token(db_path)
    db = sqlite3.connect(db_path)
    db.execute("SELECT * FROM sessions").fetchall()
    db.close()
    assert change_token(db_path) == before


def test_token_changes_on_commit(db_path):
    os.utime(db_path, (0, 0))  # older kernels can stamp two quick writes with one mtime
    before = change_token(db_path)
    _insert(db_path, "s1")
    assert change_token(db_path) != before


def test_token_catches_a_second_commit_in_the_same_clock_step(db_path, monkeypatch):
    """On a filesystem with coarse timestamps the second commit changes no metadata at
    all, so the token must change by itself once the file settles."""
    mtime = int(os.stat(db_path).st_mtime)
    monkeypatch.setattr("api.routes.updates.time.time", lambda: mtime + 1)
    os.utime(db_path, (mtime, mtime))
    polled_between_commits = change_token(db_path)
    _insert(db_path, "s1")
    os.utime(db_path, (mtime, mtime))
    assert change_token(db_path) == polled_between_commits  # the collision

    monkeypatch.setattr("api.routes.updates.time.time", lambda: mtime + 60)
    settled = change_token(db_path)
    assert settled != polled_between_commits
    assert change_token(db_path) == settled


def test_token_leaves_sqlite_locks_alone(db_path):
    """Opening and closing the file would drop this process's locks on it, and let
    another process write in the middle of a transaction."""
    db = sqlite3.connect(db_path, isolation_level=None)
    db.execute("BEGIN IMMEDIATE")
    change_token(db_path)
    script = (
        "import sqlite3, sys; sqlite3.connect(sys.argv[1], timeout=0).execute('BEGIN IMMEDIATE')"
    )
    other = subprocess.run([sys.executable, "-c", script, db_path], capture_output=True, text=True)
    db.close()
    assert "database is locked" in other.stderr


def test_token_changes_on_commit_in_wal_mode(db_path):
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("INSERT INTO sessions (id, ran_at) VALUES ('s0', '')")
    db.commit()
    before = change_token(db_path)
    _insert(db_path, "s1")  # `db` stays open, so this commit stays in the -wal file
    assert change_token(db_path) != before
    db.close()


def test_token_changes_when_database_is_created_or_replaced(tmp_path, db_path):
    path = str(tmp_path / "later.db")
    missing = change_token(path)
    assert change_token(path) == missing
    asyncio.run(init_db(path))
    created = change_token(path)
    assert created != missing
    os.replace(db_path, path)
    assert change_token(path) != created


def test_endpoint_sees_a_write_from_another_process(db_path, monkeypatch):
    monkeypatch.setenv("MONITOR_DB", db_path)
    from api import main as main_mod
    from api.routes import sessions as sessions_mod
    from api.routes import updates as updates_mod

    importlib.reload(sessions_mod)
    importlib.reload(updates_mod)
    importlib.reload(main_mod)
    client = TestClient(main_mod.app)
    os.utime(db_path, (0, 0))

    before = client.get("/updates").json()["token"]
    assert client.get("/updates").json()["token"] == before
    script = (
        "import sqlite3, sys; db = sqlite3.connect(sys.argv[1]);"
        "db.execute(\"INSERT INTO sessions (id, ran_at) VALUES ('s1', '')\"); db.commit()"
    )
    subprocess.run([sys.executable, "-c", script, db_path], check=True)

    assert client.get("/updates").json()["token"] != before
    assert [s["id"] for s in client.get("/sessions/").json()] == ["s1"]
