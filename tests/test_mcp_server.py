import json

import httpx
import pytest

from lazarus import mcp_server

PAPER = {
    "label": "Tran et al., 2026",
    "title": "Same Tasks",
    "authors": ["Tien Tran"],
    "year": "2026",
    "url": "https://arxiv.org/abs/2609.34139",
}


def api(handler):
    return mcp_server.LazarusAPI(
        "http://lz:8000/", "k1", httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_ask_and_search_return_paper_details():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.headers["X-API-Key"]))
        if request.url.path == "/query":
            assert json.loads(request.content)["query"] == "Why?"
            return httpx.Response(
                200,
                json={
                    "answer": "A [97152124:6]",
                    "confidence": 0.6,
                    "sources": [
                        {
                            "citation": "[97152124:6]",
                            "page": 6,
                            "cited": True,
                            "snippet": "s",
                            "paper": PAPER,
                            "doc_id": "x",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "query": "q",
                "passages": [{"citation": "[97152124:6]", "page": 6, "text": "t", "paper": PAPER}],
                "relations": [],
            },
        )

    client = api(handler)
    answer = mcp_server.ask_why(client, "Why?")
    assert answer["sources"][0]["paper"]["label"] == "Tran et al., 2026"
    found = mcp_server.search_papers(client, "app transfer", 5)
    assert found["passages"][0]["paper"]["url"].endswith("2609.34139")
    assert seen[0] == ("POST", "/query", "k1") and seen[1][1] == "/search"


def test_clear_errors_for_bad_key_and_unreachable_server():
    client = api(lambda r: httpx.Response(401, json={"detail": "no"}))
    with pytest.raises(RuntimeError, match="LAZARUS_API_KEY"):
        mcp_server.index_status(client)

    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(RuntimeError, match="lazarus serve"):
        mcp_server.index_status(api(down))


def test_add_paper_by_url_or_file(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "pending"})

    client = api(handler)
    assert mcp_server.add_paper(client, "https://arxiv.org/pdf/2609.34139")["job_id"] == "j1"
    note = tmp_path / "run.md"
    note.write_text("# Failed run")
    mcp_server.add_paper(client, str(note))
    assert b"arxiv.org" in seen[0] and b"Failed run" in seen[1]
    with pytest.raises(ValueError):
        mcp_server.add_paper(client, "not a url")


def test_server_registers_the_five_tools():
    pytest.importorskip("mcp")
    import asyncio

    server = mcp_server.build_server(api(lambda r: httpx.Response(200, json={})))
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {"ask_why", "search_papers", "explore_topic", "index_status", "add_paper"}
