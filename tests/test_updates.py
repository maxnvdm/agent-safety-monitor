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
    before = change_token(db_path)
    db = sqlite3.connect(db_path)
    db.execute("SELECT * FROM sessions").fetchall()
    db.close()
    assert change_token(db_path) == before


def test_token_changes_on_commit_with_coarse_timestamps(db_path):
    """The change counter alone is enough: size, inode and mtime are held still."""
    stat = os.stat(db_path)
    before = change_token(db_path)
    _insert(db_path, "s1")
    os.utime(db_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    after = os.stat(db_path)
    assert (after.st_size, after.st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
    assert change_token(db_path) != before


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

    before = client.get("/updates").json()["token"]
    assert client.get("/updates").json()["token"] == before
    script = (
        "import sqlite3, sys; db = sqlite3.connect(sys.argv[1]);"
        "db.execute(\"INSERT INTO sessions (id, ran_at) VALUES ('s1', '')\"); db.commit()"
    )
    subprocess.run([sys.executable, "-c", script, db_path], check=True)

    assert client.get("/updates").json()["token"] != before
    assert [s["id"] for s in client.get("/sessions/").json()] == ["s1"]
