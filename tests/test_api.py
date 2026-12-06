import json

import httpx
import pytest
from fastapi.testclient import TestClient

from lazarus.api import create_app
from lazarus.storage import Store

HEADERS = {"X-API-Key": "test-key"}
NOTE = (
    "# SparseNet post-mortem\n\n"
    "SparseNet reached 71.2% top-1 accuracy on ImageNet, short of the 80% target.\n\n"
    "The authors attribute the gap to optimisation instability in sparse attention."
)
GRAPH = json.dumps(
    {
        "entities": [{"name": "SparseNet", "type": "Model", "description": "sparse model"}],
        "relations": [
            {
                "source": "SparseNet",
                "relation": "achieved",
                "target": "71.2% top-1 accuracy",
                "evidence": "",
                "stated": True,
            }
        ],
    }
)


@pytest.fixture
def client(tmp_path, monkeypatch, dsn, settings, embedder, llm):
    monkeypatch.setenv("LAZARUS_DATA_DIR", str(tmp_path))
    from lazarus.config import Settings

    settings = Settings.from_env()
    app = create_app(settings, embedder, llm, lambda: Store(dsn, embedder.model_name, embedder.dim))
    return TestClient(app)


def test_requires_api_key(client):
    assert client.get("/status").status_code == 401
    assert client.get("/status", headers={"X-API-Key": "wrong"}).status_code == 401


def test_upload_query_explore_status(client, fake_openrouter):
    fake_openrouter.replies.extend([GRAPH] * 5)
    resp = client.post(
        "/upload", headers=HEADERS, files={"file": ("sparsenet.md", NOTE.encode(), "text/markdown")}
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    status = client.get("/status", params={"job_id": job_id}, headers=HEADERS).json()
    assert status["job"]["status"] == "done"
    assert status["index"]["documents"] == 1 and status["index"]["chunks"] >= 1

    doc8 = status["job"]["doc_id"][:8]
    fake_openrouter.replies.clear()  # drop unused extraction replies
    fake_openrouter.replies.append(
        f"SparseNet reached 71.2% against an 80% target [{doc8}:1]. It is important to note "
        f"that the authors blame optimization instability [{doc8}:1]."
    )
    body = client.post(
        "/query", headers=HEADERS, json={"query": "Why did SparseNet miss its target?"}
    ).json()
    assert "optimisation instability" in body["answer"]
    assert "important to note" not in body["answer"]
    assert body["confidence"] > 0 and body["sources"][0]["cited"] is True

    explored = client.get("/explore", params={"topic": "SparseNet"}, headers=HEADERS).json()
    assert explored["entities"][0]["name"] == "SparseNet"
    assert explored["entities"][0]["edges"][0]["relation"] == "achieved"
    assert explored["passages"]

    spend = client.get("/status", headers=HEADERS).json()["spend"]
    assert spend["model_calls"] == len(fake_openrouter.requests)


def test_upload_rejects_unsupported_type(client):
    resp = client.post(
        "/upload", headers=HEADERS, files={"file": ("x.exe", b"MZ", "application/octet-stream")}
    )
    assert resp.status_code == 415


def test_upload_by_url(client, monkeypatch, fake_openrouter):
    fake_openrouter.replies.extend([GRAPH] * 5)

    def fake_stream(method, url, **kwargs):
        response = httpx.Response(
            200,
            headers={"content-type": "text/markdown"},
            content=NOTE.encode(),
            request=httpx.Request(method, url),
        )

        class Ctx:
            def __enter__(self):
                return response

            def __exit__(self, *exc):
                return False

        return Ctx()

    monkeypatch.setattr("lazarus.api.httpx.stream", fake_stream)
    resp = client.post("/upload", headers=HEADERS, data={"url": "https://example.org/n.md"})
    job = client.get("/status", params={"job_id": resp.json()["job_id"]}, headers=HEADERS)
    assert job.json()["job"]["status"] == "done"


def test_query_over_budget_returns_402(client, llm):
    llm.budget.spent_usd = llm.budget.cap_usd
    client.post(
        "/upload", headers=HEADERS, files={"file": ("n.md", NOTE.encode(), "text/markdown")}
    )
    resp = client.post("/query", headers=HEADERS, json={"query": "Why did SparseNet miss?"})
    assert resp.status_code == 402


def test_metrics_counts_requests(client):
    client.get("/status", headers=HEADERS)
    client.get("/status", headers=HEADERS)
    routes = client.get("/metrics", headers=HEADERS).json()["routes"]
    assert routes["GET /status"]["requests"] == 2
    assert routes["GET /status"]["errors"] == 0


def test_ui_is_public_and_viz_endpoints_need_the_key(client, fake_openrouter):
    page = client.get("/ui/")
    assert page.status_code == 200 and "Lazarus" in page.text
    assert client.get("/viz/vectors").status_code == 401

    fake_openrouter.replies.extend([GRAPH] * 20)
    client.post("/upload", headers=HEADERS, files={"file": ("n.md", NOTE, "text/markdown")})
    client.post(
        "/upload",
        headers=HEADERS,
        files={"file": ("m.md", NOTE.replace("SparseNet", "DenseNet"), "text/markdown")},
    )
    vectors = client.get("/viz/vectors", headers=HEADERS).json()
    assert vectors["method"] == "pca" and len(vectors["points"]) >= 2
    assert {"x", "y", "doc_id", "modality", "id"} <= set(vectors["points"][0])

    fake_openrouter.replies.clear()
    fake_openrouter.replies.append("SparseNet reached 71.2% [x:1].")
    body = client.post(
        "/query", headers=HEADERS, json={"query": "Why did SparseNet miss?", "map": True}
    ).json()
    assert set(body["map_point"]) == {"x", "y"} and body["chunk_ids"]

    found = client.get("/search", params={"q": "SparseNet target", "k": 3}, headers=HEADERS)
    assert found.status_code == 200 and found.json()["passages"]
    assert {"citation", "page", "text", "paper"} <= set(found.json()["passages"][0])
    assert client.get("/search", params={"q": "x"}, headers=HEADERS).status_code == 400

    graph = client.get("/viz/graph", headers=HEADERS).json()
    assert {"nodes", "edges"} <= set(graph)

    ids = ",".join(map(str, body["chunk_ids"]))
    answer_graph = client.get(
        "/viz/graph", params={"chunk_ids": ids, "expand": 10}, headers=HEADERS
    ).json()
    assert any(e["core"] for e in answer_graph["edges"])
    assert any(n["core"] for n in answer_graph["nodes"])
    assert {"evidence", "count", "stated"} <= set(answer_graph["edges"][0])
