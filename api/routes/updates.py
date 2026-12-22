"""GET /updates — a token that changes whenever the results database does.

Results are written by other processes (`monitor.run`, `monitor.watcher`), so
the API can't know when they land. The dashboard polls this cheap endpoint and
reloads its data only when the token differs from the last one it saw.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter

router = APIRouter()
DB = os.getenv("MONITOR_DB", "monitor.db")

# SQLite's file change counter: 4 bytes at offset 24 of the header, bumped by
# every commit in rollback-journal mode.
_COUNTER_OFFSET = 24
_COUNTER_SIZE = 4


def _file_state(path: Path) -> str:
    try:
        with path.open("rb") as f:
            stat = os.fstat(f.fileno())
            f.seek(_COUNTER_OFFSET)
            counter = f.read(_COUNTER_SIZE).hex()
    except OSError:
        return "missing"
    return f"{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}-{counter}"


def change_token(db_path: str) -> str:
    """Identify the database's current contents without opening it in SQLite.

    The inode catches a replaced file, and the change counter catches commits
    on filesystems with coarse timestamps. In WAL mode commits go to the
    `-wal` file, so its state is part of the token too.
    """
    return f"{_file_state(Path(db_path))}:{_file_state(Path(db_path + '-wal'))}"


@router.get("")
def get_updates() -> dict[str, str]:
    return {"token": change_token(DB)}
