import hashlib
import json
import os
import re

import httpx
import numpy as np
import psycopg
import pytest

from lazarus.config import Settings
from lazarus.embedding import Embedder
from lazarus.llm import Budget, OpenRouterClient

MODELS = {
    "data": [
        {
            "id": "openai/gpt-5.4-nano",
            "pricing": {"prompt": "0.0000002", "completion": "0.00000125"},
        }
    ]
}


class FakeOpenRouter:
    """Stands in for openrouter.ai; replies are queued per test. Never touches the network."""

    def __init__(self, credit: float = 2.85):
        self.replies: list[str] = []
        self.requests: list[dict] = []
        self.credit = credit

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        if path.endswith("/credits"):
            return httpx.Response(
                200, json={"data": {"total_credits": 24, "total_usage": 24 - self.credit}}
            )
        if path.endswith("/key"):
            return httpx.Response(200, json={"data": {"limit_remaining": 20}})
        body = json.loads(request.content)
        self.requests.append(body)
        content = self.replies.pop(0)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0001},
            },
        )


@pytest.fixture
def fake_openrouter():
    return FakeOpenRouter()


@pytest.fixture
def llm(fake_openrouter):
    return OpenRouterClient(
        api_key="test",
        budget=Budget(cap_usd=0.10),
        min_credit_usd=0.50,
        http=httpx.Client(transport=httpx.MockTransport(fake_openrouter.handler)),
    )


@pytest.fixture(scope="session")
def _pg_uri(tmp_path_factory):
    """CI provides LAZARUS_TEST_DATABASE_URL; locally an embedded Postgres (pgserver) is used."""
    uri = os.getenv("LAZARUS_TEST_DATABASE_URL")
    if uri:
        yield uri
        return
    pgserver = pytest.importorskip("pgserver")
    server = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="stop")
    yield server.get_uri()
    server.cleanup()


@pytest.fixture
def dsn(_pg_uri):
    with psycopg.connect(_pg_uri, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
    return _pg_uri


class HashingModel:
    """Deterministic bag-of-words embedder: shared words -> similar vectors."""

    prompts: dict = {}

    def get_sentence_embedding_dimension(self):
        return 64

    def encode(self, sentences, **kwargs):
        out = np.zeros((len(sentences), 64), dtype=np.float32)
        for i, s in enumerate(sentences):
            for word in re.findall(r"\w+", s.lower()):
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def embedder():
    return Embedder("hashing-test", HashingModel())


@pytest.fixture
def settings(monkeypatch):
    """Settings built without reading the real .env, so tests never see live keys."""
    monkeypatch.setattr("lazarus.config.load_dotenv", lambda **kw: None)
    for name in ("OPENROUTER_KEY", "RUNPOD_KEY", "LAZARUS_MINERU_API_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LAZARUS_API_KEY", "test-key")
    return Settings.from_env()
