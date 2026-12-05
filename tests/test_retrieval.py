import pytest

from lazarus.extraction import Entity, Relation
from lazarus.retrieval import Hit, fuse, graph_search, keyword_search, retrieve, vector_search
from lazarus.storage import Store

DOCS = {
    "sparse": "SparseNet reached 71.2% top-1 accuracy on ImageNet, short of the 80% target.",
    "nan": "Training diverged: the loss became NaN after the learning rate warmup ended.",
    "data": "Label noise in CIFAR-100 limited ResNet50 to 62% accuracy.",
    "thanks": "We thank the anonymous reviewers for their comments.",
}


@pytest.fixture
def corpus(dsn, embedder):
    store = Store(dsn, embedder.model_name, embedder.dim)
    store.replace_document("d1", "paper.pdf", "Paper")
    ids = {}
    for page, (name, text) in enumerate(DOCS.items(), start=1):
        ids[name] = store.add_chunk("d1", page, "text", text, embedder.embed_documents([text])[0])
    store.add_graph(
        "d1",
        ids["data"],
        [Entity("ResNet50", "Model", ""), Entity("Label noise", "Issue", "")],
        [
            Relation("62% accuracy", "caused_by", "Label noise", "Label noise ... limited", True),
            Relation("ResNet50", "achieved", "62% accuracy", "limited ResNet50 to 62%", True),
        ],
    )
    return store, ids


def test_vector_search_ranks_semantic_match_first(corpus, embedder):
    store, ids = corpus
    assert vector_search(store, embedder, "loss NaN learning rate", 2)[0].chunk_id == ids["nan"]


def test_keyword_search_matches_any_term(corpus):
    store, ids = corpus
    hits = keyword_search(store, "why did ImageNet accuracy fall short?", 4)
    assert hits[0].chunk_id == ids["sparse"]
    assert ids["thanks"] not in {h.chunk_id for h in hits}


def test_graph_search_follows_entity_edges(corpus):
    store, ids = corpus
    hits, triples = graph_search(store, "What went wrong with resnet50?", 4)
    assert hits[0].chunk_id == ids["data"]
    assert ("ResNet50", "achieved", "62% accuracy") in {
        (t.source, t.relation, t.target) for t in triples
    }


def test_fuse_prefers_chunks_found_by_several_methods():
    fused = fuse({"vector": [Hit(1, 0.9), Hit(2, 0.8)], "keyword": [Hit(2, 1.0)], "graph": []})
    assert [c for c, _ in fused] == [2, 1]


def test_retrieve_combines_methods(corpus, embedder):
    store, ids = corpus
    result = retrieve(store, embedder, "Why did ResNet50 fail on CIFAR-100?", k=3)
    top = result.evidence[0]
    assert top.chunk.id == ids["data"]
    assert set(top.methods) == {"vector", "keyword", "graph"}
    assert result.triples and len(result.evidence) == 3
