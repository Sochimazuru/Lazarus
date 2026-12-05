import json
import shutil
import subprocess
from pathlib import Path

from lazarus import ingestion
from lazarus.indexer import Indexer, chunk_blocks
from lazarus.ingestion import Block
from lazarus.storage import Store

FIXTURES = Path(__file__).parent / "fixtures"
GRAPH = json.dumps(
    {
        "entities": [{"name": "SparseNet", "type": "Model", "description": ""}],
        "relations": [
            {
                "source": "SparseNet",
                "relation": "achieved",
                "target": "71.2% top-1 accuracy",
                "evidence": "reached 71.2%",
                "stated": True,
            }
        ],
    }
)


def test_chunking_merges_on_topic_and_splits_on_headings(embedder):
    blocks = [
        Block("text", "Results", 1, heading_level=1),
        Block("text", "SparseNet accuracy on ImageNet was 71.2%.", 1),
        Block("text", "SparseNet accuracy on ImageNet missed the 80% target.", 1),
        Block("image", "Figure 1: loss curve", 2, image_path=Path("f.jpg")),
        Block("text", "Hardware", 3, heading_level=2),
        Block("text", "Eight A100 GPUs.", 3),
    ]
    chunks = chunk_blocks(blocks, embedder, min_chars=10, min_similarity=0.3)
    assert [c.modality for c in chunks] == ["text", "image", "text"]
    assert chunks[0].text.startswith("Results\n") and "80% target" in chunks[0].text
    assert chunks[2].text == "Hardware\nEight A100 GPUs." and chunks[2].page == 3


def test_chunking_splits_off_topic_paragraphs(embedder):
    blocks = [
        Block("text", "SparseNet accuracy on ImageNet was 71.2%.", 1),
        Block("text", "We thank the reviewers for helpful comments.", 2),
    ]
    assert len(chunk_blocks(blocks, embedder, min_chars=10, min_similarity=0.5)) == 2


def _fake_mineru(monkeypatch):
    def fake_run(cmd, **kwargs):
        out = Path(cmd[cmd.index("-o") + 1]) / "paper" / "auto"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIXTURES / "content_list.json", out / "paper_content_list.json")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ingestion.subprocess, "run", fake_run)


def test_index_pdf_end_to_end(tmp_path, monkeypatch, dsn, settings, embedder, llm, fake_openrouter):
    _fake_mineru(monkeypatch)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    store = Store(dsn, embedder.model_name, embedder.dim)
    indexer = Indexer(settings, store, embedder, llm)
    fake_openrouter.replies.extend([GRAPH] * 10)

    report = indexer.index(pdf, tmp_path / "work")
    stats = store.stats()
    assert stats["documents"] == 1
    assert stats["chunks"] == report.chunks >= 3
    assert stats["relations"] == report.relations > 0
    assert store.triples_for("SparseNet")[0][1] == "achieved"
    calls = len(fake_openrouter.requests)

    # Re-indexing the same file replaces it and reuses cached extractions: no new LLM calls.
    indexer.index(pdf, tmp_path / "work")
    assert store.stats()["chunks"] == report.chunks
    assert len(fake_openrouter.requests) == calls


def test_index_without_budget_keeps_chunks_searchable(tmp_path, dsn, settings, embedder, llm):
    note = tmp_path / "note.md"
    note.write_text("# Run 12\n\nLoss went NaN at step 3k because the LR was too high.")
    llm.budget.spent_usd = llm.budget.cap_usd
    store = Store(dsn, embedder.model_name, embedder.dim)
    report = Indexer(settings, store, embedder, llm).index(note, tmp_path)
    assert report.chunks == 1 and report.extraction_skipped == 1
    assert store.stats()["chunks"] == 1


def test_index_without_graph_then_extract_pending(
    tmp_path, monkeypatch, dsn, settings, embedder, llm, fake_openrouter
):
    from lazarus.indexer import extract_pending

    _fake_mineru(monkeypatch)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    store = Store(dsn, embedder.model_name, embedder.dim)
    Indexer(settings, store, embedder, llm, extract=False).index(pdf, tmp_path / "work")
    pending = store.pending_graph_chunks()
    assert pending and fake_openrouter.requests == []

    fake_openrouter.replies.extend([GRAPH] * len(pending))
    report = extract_pending(store, llm, settings.llm_model, workers=2)
    assert report.chunks == len(pending) and report.failed == 0
    assert store.pending_graph_chunks() == []
    assert store.triples_for("SparseNet")
    # Resumable: nothing left, so a second run makes no calls.
    calls = len(fake_openrouter.requests)
    assert extract_pending(store, llm, settings.llm_model).chunks == 0
    assert len(fake_openrouter.requests) == calls


def test_reference_sections_are_not_sent_for_extraction():
    from lazarus.indexer import wants_graph

    assert not wants_graph("References\n[1] A. Author. Some paper. 2025.")
    assert not wants_graph("7 Acknowledgements\nWe thank ...")
    assert wants_graph("5 Results\nSparseNet missed the 80% target.")


def test_extraction_stops_at_deadline_and_leaves_chunks_pending(
    tmp_path, monkeypatch, dsn, settings, embedder, llm, fake_openrouter
):
    import time

    from lazarus.indexer import extract_pending

    _fake_mineru(monkeypatch)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    store = Store(dsn, embedder.model_name, embedder.dim)
    Indexer(settings, store, embedder, llm, extract=False).index(pdf, tmp_path / "work")
    pending = len(store.pending_graph_chunks())
    report = extract_pending(store, llm, settings.llm_model, deadline=time.monotonic() - 1)
    assert "deadline" in report.stopped and report.chunks == 0
    assert len(store.pending_graph_chunks()) == pending and fake_openrouter.requests == []


def test_bad_replies_stay_pending_and_empty_graphs_can_be_redone(
    tmp_path, monkeypatch, dsn, settings, embedder, llm, fake_openrouter
):
    from lazarus.indexer import extract_pending

    _fake_mineru(monkeypatch)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    store = Store(dsn, embedder.model_name, embedder.dim)
    Indexer(settings, store, embedder, llm, extract=False).index(pdf, tmp_path / "work")
    n = len(store.pending_graph_chunks())

    fake_openrouter.replies.extend(['{"entities": [{"name": "cut off'] * n)
    report = extract_pending(store, llm, settings.llm_model)
    assert report.failed == n and len(store.pending_graph_chunks()) == n

    empty = '{"entities": [], "relations": []}'
    fake_openrouter.replies.extend([empty] * n)
    extract_pending(store, llm, settings.llm_model)
    assert store.pending_graph_chunks() == []
    redo = store.reset_empty_graphs(min_chars=0)  # the equation chunk is left done
    assert 0 < redo < n and len(store.pending_graph_chunks()) == redo
    fake_openrouter.replies.extend([GRAPH] * redo)  # cached empties were dropped
    assert extract_pending(store, llm, settings.llm_model).relations > 0
