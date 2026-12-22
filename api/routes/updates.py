"""GET /updates — a token that changes whenever the results database does.

Results are written by other processes (`monitor.run`, `monitor.watcher`), so
the API can't know when they land. The dashboard polls this cheap endpoint and
reloads its data only when the token differs from the last one it saw.
"""

from __future__ import annotations

import os
import time

from fastapi import APIRouter

router = APIRouter()
DB = os.getenv("MONITOR_DB", "monitor.db")

# Longer than one step of any common filesystem's clock (2s on FAT, 1s on some
# network mounts, a few ms on Linux disks).
_SETTLED_SECONDS = 3


def _file_state(path: str) -> str:
    try:
        stat = os.stat(path)
    except OSError:
        return "missing"
    recent = time.time() - stat.st_mtime < _SETTLED_SECONDS
    return f"{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}{'-recent' if recent else ''}"


def change_token(db_path: str) -> str:
    """Identify the database's current contents from its files' metadata.

    Never open the files here. On POSIX, closing any descriptor to a file drops
    every lock the process holds on it, SQLite's included, so another process
    could write in the middle of this one's transaction and corrupt the
    database (https://www.sqlite.org/howtocorrupt.html, section 2.2).

    Two commits within one step of the filesystem's clock can leave identical
    metadata, so a file written moments ago is marked recent: the token changes
    once more when it settles, and that last reload picks up the second commit.

    In WAL mode commits go to the `-wal` file, so its state counts too.
    """
    return f"{_file_state(db_path)}:{_file_state(db_path + '-wal')}"


@router.get("")
def get_updates() -> dict[str, str]:
    return {"token": change_token(DB)}
