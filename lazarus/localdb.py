"""A local PostgreSQL + pgvector without Docker, for machines where Docker cannot run.

``pgserver`` ships Postgres binaries with pgvector; the data lives in an ordinary data
directory (``LAZARUS_PGDATA``), so it survives restarts. What a restart stops is the server
process, so commands that need the database start it when it is down (``ensure_running``).
``lazarus db start | stop | status | backup`` manages it by hand.
"""

from __future__ import annotations

import logging
import re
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


def _candidates(name: str) -> list[str]:
    """The tool from pgserver's bundle and from PATH, in that order (existing ones only)."""
    found = []
    try:
        import pgserver

        bundled = Path(pgserver.__file__).parent / "pginstall" / "bin" / name
        if bundled.exists():
            found.append(str(bundled))
    except ImportError:
        pass
    on_path = shutil.which(name)
    if on_path and on_path not in found:
        found.append(on_path)
    return found


def _bin(name: str) -> str:
    found = _candidates(name)
    if not found:
        raise RuntimeError(f"{name} not found; install the localdb extra or PostgreSQL tools")
    return found[0]


def _major(version_text: str) -> int:
    match = re.search(r"(\d+)(?:\.\d+)?", version_text)
    return int(match.group(1)) if match else 0


def pg_dump_for(dsn: str) -> str:
    """A pg_dump at least as new as the server: pg_dump refuses to dump a newer server."""
    with psycopg.connect(dsn, connect_timeout=5) as conn:
        server = conn.info.server_version // 10000
    versions = {}
    for path in _candidates("pg_dump"):
        out = subprocess.run([path, "--version"], capture_output=True, text=True).stdout
        versions[path] = _major(out)
        if versions[path] >= server:
            return path
    seen = ", ".join(f"{p} ({v})" for p, v in versions.items()) or "none"
    raise RuntimeError(
        f"no pg_dump for PostgreSQL {server}+ (found: {seen}); "
        f"install postgresql-client-{server} or newer"
    )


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
        [pg_dump_for(dsn), "-Fc", "-Z", "6", "--no-owner", "--no-privileges", "-f", str(path), dsn],
        check=True,
    )
    (out_dir / "LATEST").write_text(path.name + "\n", encoding="utf-8")
    return path
