import numpy as np
import pytest

from lazarus.extraction import Entity, Relation
from lazarus.storage import EmbeddingMismatchError, Store


def test_insert_and_query_chunks_and_triples(dsn):
    store = Store(dsn, "fake-model", 4)
    store.replace_document("d1", "paper.pdf", "Paper")
    cid = store.add_chunk("d1", 2, "text", "SparseNet reached 71.2%", np.ones(4))
    store.add_graph(
        "d1",
        cid,
        [Entity("SparseNet", "Model", "a model"), Entity("71.2% accuracy", "Value", "")],
        [Relation("SparseNet", "achieved", "71.2% accuracy", "reached 71.2%", True)],
    )
    assert store.chunks([cid])[cid].page == 2
    assert store.triples_for("sparsenet") == [
        ("SparseNet", "achieved", "71.2% accuracy", True, cid)
    ]
    stats = store.stats()
    assert (stats["documents"], stats["chunks"], stats["entities"], stats["relations"]) == (
        1,
        1,
        2,
        1,
    )


def test_reindexing_a_document_replaces_its_chunks(dsn):
    store = Store(dsn, "fake-model", 4)
    for _ in range(2):
        store.replace_document("d1", "paper.pdf", "Paper")
        store.add_chunk("d1", 1, "text", "x", np.ones(4))
    assert store.stats()["chunks"] == 1


def test_embedding_model_is_pinned(dsn):
    Store(dsn, "model-a", 4).close()
    Store(dsn, "model-a", 4).close()  # same model reopens fine
    with pytest.raises(EmbeddingMismatchError):
        Store(dsn, "model-b", 4)


def test_jobs_and_cache(dsn):
    store = Store(dsn, "fake-model", 4)
    job = store.create_job("paper.pdf")
    store.update_job(job, "done", doc_id="d1")
    assert store.job(job)["status"] == "done" and store.job(job)["doc_id"] == "d1"
    assert store.cache_get("k") is None
    store.cache_set("k", {"a": 1})
    assert store.cache_get("k") == {"a": 1}


def test_existing_index_opens_with_its_pinned_model(dsn, embedder):
    Store(dsn, embedder.model_name, embedder.dim)
    store = Store.existing(dsn)
    assert (store.embedding_model, store.dim) == (embedder.model_name, embedder.dim)


def test_audit_removes_leaked_example_and_demotes_ungrounded_numbers(dsn, embedder):
    import numpy as np

    from lazarus.extraction import Entity, Relation

    store = Store(dsn, embedder.model_name, embedder.dim)
    store.replace_document("d1", "p.pdf", "Paper")
    vec = np.zeros(embedder.dim, dtype=np.float32)
    vec[0] = 1
    cid = store.add_chunk("d1", 1, "text", "X reached 55.0% accuracy.", vec)
    store.add_graph(
        "d1",
        cid,
        [Entity("X", "Model", "")],
        [
            Relation("X", "achieved", "71.2% top-1 accuracy", "", True),
            Relation("X", "achieved", "55.0% accuracy", "", True),
            Relation("X", "achieved", "61.3% accuracy", "", True),
        ],
    )
    report = store.audit_graph()
    assert report["deleted"] == 1 and report["marked_inferred"] == 1
    stated = dict(store.conn.execute("SELECT target, stated FROM relations").fetchall())
    assert stated == {"55.0% accuracy": True, "61.3% accuracy": False}


def test_paper_metadata_and_citation_labels(dsn, embedder):
    from lazarus.answer import with_papers
    from lazarus.storage import paper_meta

    assert paper_meta("T", "Tien Tran; Namho Koh; Ayush Jain", "", "2026-09-28")["label"] == (
        "Tran et al., 2026"
    )
    assert paper_meta("T", "Ann Lee; Bo Kim", "", "2025")["label"] == "Lee and Kim, 2025"
    assert paper_meta("T", "", "", "")["label"] == ""
    store = Store(dsn, embedder.model_name, embedder.dim)
    store.replace_document("d1", "data/papers/2609.34139.pdf", "parsed title")
    assert store.documents_missing_meta() == [("d1", "data/papers/2609.34139.pdf")]
    store.set_document_meta(
        "d1",
        "Same Tasks",
        ["Tien Tran", "Namho Koh", "X Y"],
        "https://arxiv.org/abs/2609.34139",
        "2026-09-28",
    )
    meta = store.documents_meta(["d1"])["d1"]
    assert meta["title"] == "Same Tasks" and meta["label"] == "Tran et al., 2026"
    assert store.documents_missing_meta() == []
    src = with_papers([{"doc_id": "d1", "citation": "[d1:1]"}], store.documents_meta(["d1"]))
    assert src[0]["paper"]["url"].endswith("2609.34139")
