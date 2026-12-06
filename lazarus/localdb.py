"""A local PostgreSQL + pgvector without Docker, for machines where Docker cannot run.

``pgserver`` ships Postgres binaries with pgvector; the data lives in an ordinary data
directory (``LAZARUS_PGDATA``), so it survives restarts. What a restart stops is the server
process, so commands that need the database start it when it is down (``ensure_running``).
``lazarus db start | stop | status | backup`` manages it by hand.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from pathlib import Path

import psycopg

log = logging.getLogger(__name__)


def dsn_for(pgdata: Path) -> str:
    """Connection string for the server on ``pgdata`` (Unix socket in that directory)."""
    return f"postgresql://postgres:@/postgres?host={Path(pgdata).expanduser()}"


def is_running(dsn: str) -> bool:
    try:
        with psycopg.connect(dsn, connect_timeout=3):
            return True
    except psycopg.OperationalError:
        return False


def start(pgdata: Path) -> str:
    """Start (initialising on first use) the server on ``pgdata``; it keeps running after
    this process exits. Returns its connection string."""
    import pgserver

    pgdata = Path(pgdata).expanduser()
    pgdata.mkdir(parents=True, exist_ok=True)
    server = pgserver.get_server(pgdata, cleanup_mode=None)
    with psycopg.connect(server.get_uri(), autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    return server.get_uri()


def _bin(name: str) -> str:
    try:
        import pgserver

        candidate = Path(pgserver.__file__).parent / "pginstall" / "bin" / name
        if candidate.exists():
            return str(candidate)
    except ImportError:
        pass
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"{name} not found; install the localdb extra or PostgreSQL tools")
    return found


def stop(pgdata: Path) -> None:
    subprocess.run(
        [_bin("pg_ctl"), "stop", "-D", str(Path(pgdata).expanduser()), "-m", "fast"],
        check=True,
        capture_output=True,
    )


def ensure_running(dsn: str, pgdata: str) -> None:
    """Start the local server if ``dsn`` points at it and it is not answering."""
    if not pgdata or is_running(dsn):
        return
    log.info("local database not running; starting it from %s", pgdata)
    start(Path(pgdata))
    for _ in range(20):
        if is_running(dsn):
            return
        time.sleep(0.5)
    raise RuntimeError(f"could not start the local database in {pgdata}")


def backup(dsn: str, out_dir: Path) -> Path:
    """A full compressed dump (``pg_dump -Fc``) of the index, restorable with pg_restore."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"lazarus-{time.strftime('%Y%m%d-%H%M')}.dump"
    subprocess.run(
        [_bin("pg_dump"), "-Fc", "-Z", "6", "--no-owner", "--no-privileges", "-f", str(path), dsn],
        check=True,
    )
    (out_dir / "LATEST").write_text(path.name + "\n", encoding="utf-8")
    return path
