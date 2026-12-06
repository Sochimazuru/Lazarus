from lazarus.cli import collect


def test_collect_walks_folders_and_skips_obsidian_internals(tmp_path):
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "workspace.md").write_text("x")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "run.md").write_text("x")
    (tmp_path / "paper.pdf").write_bytes(b"%PDF")
    (tmp_path / "image.png").write_bytes(b"x")
    assert {p.name for p in collect([str(tmp_path)])} == {"run.md", "paper.pdf"}


def test_db_status_and_backup_on_a_running_server(dsn, tmp_path, monkeypatch, capsys):
    import pytest

    from lazarus import cli, localdb
    from lazarus.storage import Store

    Store(dsn, "hashing-test", 64)
    monkeypatch.setattr("lazarus.config.load_dotenv", lambda **kw: None)
    monkeypatch.setenv("DATABASE_URL", dsn)
    monkeypatch.setenv("LAZARUS_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("LAZARUS_PGDATA", raising=False)
    cli.main(["db", "status"])
    assert '"documents": 0' in capsys.readouterr().out
    try:
        localdb.pg_dump_for(dsn)
    except RuntimeError as exc:  # e.g. CI: Postgres 17 service, older pg_dump on the runner
        pytest.skip(str(exc))
    cli.main(["db", "backup"])
    dump = capsys.readouterr().out.strip()
    assert dump.endswith(".dump") and (tmp_path / "backups" / "LATEST").exists()


def test_ensure_running_does_nothing_without_a_local_data_dir():
    from lazarus.localdb import ensure_running

    ensure_running("postgresql://nobody@127.0.0.1:1/x", "")  # no pgdata: never starts


def test_pg_dump_choice_requires_a_new_enough_version(monkeypatch):
    import subprocess

    import pytest

    from lazarus import localdb

    class Info:
        server_version = 170012

    class Conn:
        info = Info()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(localdb.psycopg, "connect", lambda *a, **k: Conn())
    monkeypatch.setattr(localdb, "_candidates", lambda name: ["/old/pg_dump", "/new/pg_dump"])
    versions = {"/old/pg_dump": "pg_dump (PostgreSQL) 16.2", "/new/pg_dump": "pg_dump 17.4"}

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, versions[cmd[0]], "")

    monkeypatch.setattr(localdb.subprocess, "run", fake_run)
    assert localdb.pg_dump_for("postgresql://x") == "/new/pg_dump"
    versions["/new/pg_dump"] = "pg_dump 15.1"
    with pytest.raises(RuntimeError, match="PostgreSQL 17"):
        localdb.pg_dump_for("postgresql://x")
