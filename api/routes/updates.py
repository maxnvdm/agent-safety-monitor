"""GET /updates — a token that changes whenever the results database does.

Results are written by other processes (`monitor.run`, `monitor.watcher`), so
the API can't know when they land. The dashboard polls this cheap endpoint and
reloads its data only when the token differs from the last one it saw.
"""

from __future__ import annotations

import os

from fastapi import APIRouter

router = APIRouter()
DB = os.getenv("MONITOR_DB", "monitor.db")


def _file_state(path: str) -> str:
    try:
        stat = os.stat(path)
    except OSError:
        return "missing"
    return f"{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}"


def change_token(db_path: str) -> str:
    """Identify the database's current contents from its files' metadata.

    Never open the files here. On POSIX, closing any descriptor to a file drops
    every lock the process holds on it, SQLite's included, so another process
    could write in the middle of this one's transaction and corrupt the
    database (https://www.sqlite.org/howtocorrupt.html, section 2.2).

    In WAL mode commits go to the `-wal` file, so its state counts too.
    """
    return f"{_file_state(db_path)}:{_file_state(db_path + '-wal')}"


@router.get("")
def get_updates() -> dict[str, str]:
    return {"token": change_token(DB)}
