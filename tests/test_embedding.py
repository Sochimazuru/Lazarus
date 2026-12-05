import numpy as np

from lazarus.embedding import Embedder


class RecordingModel:
    prompts = {"query": "Instruct: retrieve\nQuery: "}

    def __init__(self):
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, sentences, **kwargs):
        self.calls.append(kwargs)
        return np.ones((len(sentences), 4)) / 2


def test_documents_yield_one_vector_each_without_query_prompt():
    model = RecordingModel()
    vectors = Embedder("fake", model).embed_documents(["a", "b", "c"])
    assert vectors.shape == (3, 4) and vectors.dtype == np.float32
    assert "prompt_name" not in model.calls[0]
    assert model.calls[0]["normalize_embeddings"] is True


def test_query_uses_query_prompt():
    model = RecordingModel()
    vector = Embedder("fake", model).embed_query("why did it fail?")
    assert vector.shape == (4,)
    assert model.calls[0]["prompt_name"] == "query"


def test_empty_input():
    assert Embedder("fake", RecordingModel()).embed_documents([]).shape == (0, 4)
