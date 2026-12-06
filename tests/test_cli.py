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
    import shutil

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
    if not shutil.which("pg_dump"):
        try:
            localdb._bin("pg_dump")
        except RuntimeError:
            pytest.skip("no pg_dump available")
    cli.main(["db", "backup"])
    dump = capsys.readouterr().out.strip()
    assert dump.endswith(".dump") and (tmp_path / "backups" / "LATEST").exists()


def test_ensure_running_does_nothing_without_a_local_data_dir():
    from lazarus.localdb import ensure_running

    ensure_running("postgresql://nobody@127.0.0.1:1/x", "")  # no pgdata: never starts
