from lazarus.answer import NO_EVIDENCE, compose_answer
from lazarus.retrieval import Evidence, RetrievalResult, Triple
from lazarus.storage import Chunk

MODEL = "openai/gpt-5.4-nano"
DOC = "abcdef0123456789"


def _result() -> RetrievalResult:
    chunks = [
        Chunk(1, DOC, 3, "text", "Label noise in CIFAR-100 limited ResNet50 to 62% accuracy."),
        Chunk(2, DOC, 5, "image", "Figure 2: accuracy plateaus at 62% after epoch 30."),
    ]
    evidence = [
        Evidence(chunks[0], 0.02, ["vector", "keyword", "graph"]),
        Evidence(chunks[1], 0.01, ["vector"]),
    ]
    triples = [Triple("62% accuracy", "caused_by", "Label noise", True, 1)]
    return RetrievalResult("Why did ResNet50 miss?", {}, evidence, triples)


def test_answer_keeps_valid_citations_and_drops_invented_ones(llm, fake_openrouter):
    fake_openrouter.replies.append(
        "ResNet50 reached 62% because of label noise [abcdef01:3]. "
        "Accuracy plateaued [abcdef01:5]. It also used too few GPUs [deadbeef:9]."
    )
    answer = compose_answer(_result(), llm, MODEL)
    assert "[deadbeef:9]" not in answer.text
    assert "[abcdef01:3]" in answer.text and "[abcdef01:5]" in answer.text
    assert [s["cited"] for s in answer.sources] == [True, True]
    assert 0.5 < answer.confidence <= 1.0

    prompt = fake_openrouter.requests[0]["messages"][0]["content"]
    assert "[abcdef01:3] (text) Label noise" in prompt
    assert "62% accuracy --caused_by--> Label noise (stated) [abcdef01:3]" in prompt


def test_uncited_answer_has_zero_confidence(llm, fake_openrouter):
    fake_openrouter.replies.append("Probably overfitting.")
    assert compose_answer(_result(), llm, MODEL).confidence == 0.0


def test_no_evidence_skips_the_llm(llm, fake_openrouter):
    answer = compose_answer(RetrievalResult("q", {}, []), llm, MODEL)
    assert answer.text == NO_EVIDENCE and fake_openrouter.requests == []
