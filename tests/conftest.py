import json
import os

import httpx
import psycopg
import pytest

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
