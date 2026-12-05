import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from lazarus import ingestion

FIXTURE = Path(__file__).parent / "fixtures" / "content_list.json"


def test_blocks_from_content_list_normalises_mineru_output(tmp_path):
    blocks = ingestion.blocks_from_content_list(json.loads(FIXTURE.read_text()), tmp_path)
    assert [b.kind for b in blocks] == ["text", "text", "text", "image", "table", "equation"]
    assert blocks[1].page == 1 and blocks[2].page == 2
    assert "71.2%" in blocks[1].text
    assert blocks[3].image_path == tmp_path / "images" / "fig1.jpg"
    assert "Training loss diverges" in blocks[3].text
    assert "SparseNet" in blocks[4].text


def test_parse_pdf_local_runs_mineru_cli(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1]) / "paper" / "auto"
        out.mkdir(parents=True)
        shutil.copy(FIXTURE, out / "paper_content_list.json")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ingestion.subprocess, "run", fake_run)
    doc = ingestion.parse_pdf_local(pdf, tmp_path / "out")
    assert calls[0][:3] == ["mineru", "-p", str(pdf)]
    assert doc.title == "Why Our Sparse Transformer Missed Its Target"
    assert len(doc.figures) == 2
    assert doc.doc_id == ingestion.doc_id_for(pdf)


class FakeMinerUTasks:
    """mineru-api task endpoints: submit, then 202 until the result is ready."""

    def __init__(self, monkeypatch, results, pending_polls=2, fail=()):
        self.results, self.pending_polls, self.fail = results, pending_polls, set(fail)
        self.tasks: dict[str, tuple[str, int]] = {}
        monkeypatch.setattr(ingestion.httpx, "post", self.post)
        monkeypatch.setattr(ingestion.httpx, "get", self.get)
        monkeypatch.setattr(ingestion.time, "sleep", lambda s: None)

    def post(self, url, files, **kwargs):
        assert url == "http://pod:8000/tasks"
        name = files["files"][0]
        task_id = f"t{len(self.tasks)}"
        self.tasks[task_id] = (name, self.pending_polls)
        return httpx.Response(202, json={"task_id": task_id}, request=httpx.Request("POST", url))

    def get(self, url, **kwargs):
        task_id = url.split("/tasks/")[1].split("/")[0]
        name, left = self.tasks[task_id]
        request = httpx.Request("GET", url)
        if left:
            self.tasks[task_id] = (name, left - 1)
            return httpx.Response(202, json={"status": "processing"}, request=request)
        if name in self.fail:
            return httpx.Response(409, json={"error": "bad pdf"}, request=request)
        stem = name.rsplit(".", 1)[0]
        return httpx.Response(200, json={"results": {stem: self.results}}, request=request)


def test_parse_pdf_remote_polls_task_and_saves_images(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    FakeMinerUTasks(
        monkeypatch,
        {
            "content_list": FIXTURE.read_text(),
            "images": {"fig1.jpg": "data:image/jpeg;base64,/9j/AA=="},
        },
    )
    doc = ingestion.parse_pdf_remote(pdf, "http://pod:8000/", tmp_path)
    assert (tmp_path / "paper" / "images" / "fig1.jpg").read_bytes() == b"\xff\xd8\xff\x00"
    assert doc.figures[0].image_path.exists()


def test_parse_text_splits_markdown(tmp_path):
    note = tmp_path / "note.md"
    note.write_text("# Failed run\n\nLoss went NaN at step 3k.\n\n## Cause\n\nLR too high.")
    doc = ingestion.parse_text(note)
    assert doc.title == "Failed run"
    assert [b.text for b in doc.blocks] == [
        "Failed run",
        "Loss went NaN at step 3k.",
        "Cause",
        "LR too high.",
    ]
    assert doc.blocks[2].heading_level == 2


def test_caption_figures_appends_vlm_description(tmp_path, llm, fake_openrouter):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "fig1.jpg").write_bytes(b"\xff\xd8\xff\x00")
    blocks = ingestion.blocks_from_content_list(json.loads(FIXTURE.read_text()), tmp_path)
    doc = ingestion.ParsedDocument("d1", "paper.pdf", "t", blocks)
    fake_openrouter.replies.append("Loss curve rises sharply after epoch 40.")
    # tab1.jpg is missing on disk, so only the figure is sent.
    assert ingestion.caption_figures(doc, llm, "openai/gpt-5.4-nano", max_figures=5) == 1
    assert "[Figure description] Loss curve rises" in doc.figures[0].text
    sent = fake_openrouter.requests[0]["messages"][0]["content"]
    assert sent[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_caption_figures_stops_at_budget(tmp_path, llm, fake_openrouter):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "fig1.jpg").write_bytes(b"\xff\xd8\xff\x00")
    blocks = ingestion.blocks_from_content_list(json.loads(FIXTURE.read_text()), tmp_path)
    doc = ingestion.ParsedDocument("d1", "paper.pdf", "t", blocks)
    llm.budget.spent_usd = llm.budget.cap_usd
    assert ingestion.caption_figures(doc, llm, "openai/gpt-5.4-nano", max_figures=5) == 0
    assert fake_openrouter.requests == []


def test_parse_pdf_local_reports_mineru_error(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    def failing_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "ModuleNotFoundError: No module named 'six'")

    monkeypatch.setattr(ingestion.subprocess, "run", failing_run)
    with pytest.raises(RuntimeError, match="No module named 'six'"):
        ingestion.parse_pdf_local(pdf, tmp_path / "out")


def test_remote_parse_is_cached_for_later_runs(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    FakeMinerUTasks(monkeypatch, {"content_list": FIXTURE.read_text(), "images": {}})
    assert ingestion.parse_cached(pdf, tmp_path / "out") is None
    parsed = ingestion.parse_pdf_remote(pdf, "http://pod:8000", tmp_path / "out")
    cached = ingestion.parse_cached(pdf, tmp_path / "out")
    assert cached is not None and cached.blocks == parsed.blocks


def test_batch_remote_parse_reports_failures_and_continues(tmp_path, monkeypatch):
    good, bad = tmp_path / "good.pdf", tmp_path / "bad.pdf"
    for p in (good, bad):
        p.write_bytes(b"%PDF-1.4 " + p.name.encode())
    FakeMinerUTasks(
        monkeypatch, {"content_list": FIXTURE.read_text(), "images": {}}, fail={"bad.pdf"}
    )
    failures = ingestion.parse_pdfs_remote([good, bad], "http://pod:8000", tmp_path / "out")
    assert list(failures) == [bad] and "bad pdf" in failures[bad]
    assert ingestion.parse_cached(good, tmp_path / "out") is not None


def test_captions_skip_tables_and_are_cached(tmp_path, llm, fake_openrouter):
    (tmp_path / "images").mkdir()
    for name in ("fig1.jpg", "tab1.jpg"):
        (tmp_path / "images" / name).write_bytes(b"\xff\xd8\xff\x00")

    class Cache(dict):
        def cache_get(self, key):
            return self.get(key)

        def cache_set(self, key, value):
            self[key] = value

    cache = Cache()

    def doc():
        blocks = ingestion.blocks_from_content_list(json.loads(FIXTURE.read_text()), tmp_path)
        return ingestion.ParsedDocument("d1", "paper.pdf", "t", blocks)

    fake_openrouter.replies.append("Loss curve rises sharply after epoch 40.")
    assert ingestion.caption_figures(doc(), llm, "openai/gpt-5.4-nano", 5, cache) == 1
    assert len(fake_openrouter.requests) == 1  # the table image is not sent
    again = doc()
    assert ingestion.caption_figures(again, llm, "openai/gpt-5.4-nano", 5, cache) == 1
    assert len(fake_openrouter.requests) == 1  # second run served from the cache
    assert "Loss curve rises" in again.figures[0].text


def test_batch_parse_sends_nothing_after_deadline(tmp_path, monkeypatch):
    import time

    pdf = tmp_path / "late.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    fake = FakeMinerUTasks(monkeypatch, {"content_list": FIXTURE.read_text(), "images": {}})
    failures = ingestion.parse_pdfs_remote(
        [pdf], "http://pod:8000", tmp_path / "out", deadline=time.monotonic() - 1
    )
    assert failures == {} and fake.tasks == {}  # left for the next pod, not failed
    assert ingestion.parse_cached(pdf, tmp_path / "out") is None
