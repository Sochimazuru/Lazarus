from lazarus.cli import collect


def test_collect_walks_folders_and_skips_obsidian_internals(tmp_path):
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "workspace.md").write_text("x")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "run.md").write_text("x")
    (tmp_path / "paper.pdf").write_bytes(b"%PDF")
    (tmp_path / "image.png").write_bytes(b"x")
    assert {p.name for p in collect([str(tmp_path)])} == {"run.md", "paper.pdf"}
