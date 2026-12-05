import numpy as np

from lazarus.embedding import Embedder


class RecordingModel:
    prompts = {"query": "Instruct: retrieve\nQuery: "}

    def __init__(self):
        self.calls = []

    def get_embedding_dimension(self):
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


def test_remote_model_matches_embedder_contract():
    import httpx
    import numpy as np

    from lazarus.embedding import Embedder, RemoteModel

    seen = []

    def handler(request):
        body = __import__("json").loads(request.content)
        seen.append(body)
        data = [{"index": i, "embedding": [3.0, 4.0, 0.0]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": list(reversed(data))})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    model = RemoteModel("http://pod:8002/", "Qwen/Qwen3-Embedding-0.6B", http)
    emb = Embedder("Qwen/Qwen3-Embedding-0.6B", model)
    assert emb.dim == 3
    vectors = emb.embed_documents(["a"] * 70)
    assert vectors.shape == (70, 3) and np.allclose(vectors[0], [0.6, 0.8, 0.0])
    assert seen[-1]["truncate_prompt_tokens"] == 1024 and len(seen[-1]["input"]) == 6
