import pytest

from lazarus.evaluation import Case, evaluate, recall_at_k, reciprocal_rank
from lazarus.extraction import Entity, Relation
from lazarus.storage import Store

CORPUS = [
    ("sparse", "SparseNet reached 71.2% top-1 accuracy on ImageNet, short of the 80% target."),
    ("sparse_cause", "SparseNet's shortfall came from unstable optimisation of sparse attention."),
    ("nan", "Training diverged: the loss became NaN after the learning rate warmup ended."),
    ("noise", "Label noise in CIFAR-100 limited ResNet50 to 62% accuracy."),
    ("compute", "The GPU budget of 200 A100 hours ran out before convergence."),
    ("ack", "We thank the anonymous reviewers for their comments."),
    ("related", "Prior work on vision transformers is surveyed in Section 2."),
]
CASES = [
    ("Why did SparseNet miss its ImageNet target?", {"sparse", "sparse_cause"}),
    ("What made the loss go NaN during training?", {"nan"}),
    ("What limited ResNet50 on CIFAR-100?", {"noise"}),
    ("Did they run out of GPU compute budget?", {"compute"}),
]


def test_metric_definitions():
    assert recall_at_k([3, 1, 2], frozenset({1, 9}), 2) == 0.5
    assert reciprocal_rank([3, 1, 2], frozenset({1})) == 0.5
    assert reciprocal_rank([3], frozenset({1})) == 0.0


@pytest.fixture
def indexed(dsn, embedder):
    store = Store(dsn, embedder.model_name, embedder.dim)
    store.replace_document("d1", "eval.pdf", "Eval")
    ids = {}
    for page, (name, text) in enumerate(CORPUS, start=1):
        ids[name] = store.add_chunk("d1", page, "text", text, embedder.embed_documents([text])[0])
    store.add_graph(
        "d1",
        ids["sparse_cause"],
        [Entity("SparseNet", "Model", "")],
        [Relation("SparseNet", "caused_by", "unstable optimisation", "", True)],
    )
    return store, ids


def test_hybrid_retrieval_finds_known_answers(indexed, embedder):
    store, ids = indexed
    cases = [Case(q, frozenset(ids[n] for n in names)) for q, names in CASES]
    scores = evaluate(store, embedder, cases, k=3)
    assert scores["queries"] == 4
    assert scores["recall@3"] >= 0.875  # regression floor with the test embedder
    assert scores["mrr"] >= 0.875
