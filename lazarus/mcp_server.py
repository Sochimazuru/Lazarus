"""MCP server: Lazarus as tools for AI agents (Claude Code, Claude Desktop, Cursor, Codex...).

A thin client for a running Lazarus REST API (``lazarus serve``), so it starts instantly and
holds no model or database itself. Configure with environment variables:

    LAZARUS_API_URL   base URL of the API (default http://localhost:8000)
    LAZARUS_API_KEY   the API's key (X-API-Key)

Run over stdio with ``lazarus-mcp`` (install the ``mcp`` extra).
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx

INSTRUCTIONS = (
    "Lazarus explains why machine-learning projects and experiments missed their targets, "
    "from an index of research papers (negative results, failed reproductions, "
    "generalisation failures). Use search_papers to read the evidence yourself (no LLM cost) "
    "or ask_why for a written, cited answer (about $0.002). Cite papers by the 'label' and "
    "'title' fields with the page, e.g. (Tran et al., 2026, p. 6), and link the 'url'. "
    "Facts marked stated=false were inferred by the extraction model, not said by the authors."
)


class LazarusAPI:
    """Calls to the Lazarus REST API."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None, http=None):
        self.base = (base_url or os.getenv("LAZARUS_API_URL") or "http://localhost:8000").rstrip(
            "/"
        )
        key = api_key or os.getenv("LAZARUS_API_KEY", "")
        self.http = http or httpx.Client(timeout=180, headers={"X-API-Key": key})
        if http is not None:
            self.http.headers["X-API-Key"] = key

    def _check(self, resp: httpx.Response) -> dict:
        if resp.status_code == 401:
            raise RuntimeError("Lazarus rejected the API key: set LAZARUS_API_KEY")
        if resp.status_code == 402:
            raise RuntimeError(f"Lazarus spend limit reached: {resp.text[:200]}")
        resp.raise_for_status()
        return resp.json()

    def get(self, path: str, **params) -> dict:
        try:
            return self._check(self.http.get(f"{self.base}{path}", params=params))
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"cannot reach Lazarus at {self.base}; start it with `lazarus serve`"
            ) from exc

    def post(self, path: str, **kwargs) -> dict:
        try:
            return self._check(self.http.post(f"{self.base}{path}", **kwargs))
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"cannot reach Lazarus at {self.base}; start it with `lazarus serve`"
            ) from exc


def _paper(p: dict) -> dict:
    return {k: p.get(k) for k in ("label", "title", "authors", "year", "url") if p.get(k)}


def ask_why(api: LazarusAPI, question: str, k: int = 8) -> dict:
    result = api.post("/query", json={"query": question, "k": k})
    return {
        "answer": result["answer"],
        "confidence": result["confidence"],
        "sources": [
            {
                "citation": s["citation"],
                "page": s["page"],
                "cited": s["cited"],
                "snippet": s["snippet"],
                "paper": _paper(s.get("paper") or {}),
            }
            for s in result["sources"]
        ],
    }


def search_papers(api: LazarusAPI, query: str, k: int = 8) -> dict:
    result = api.get("/search", q=query, k=k)
    for p in result["passages"]:
        p["paper"] = _paper(p.get("paper") or {})
    return result


def explore_topic(api: LazarusAPI, topic: str, limit: int = 10) -> dict:
    result = api.get("/explore", topic=topic, limit=limit)
    for p in result.get("passages", []):
        p["paper"] = _paper(p.get("paper") or {})
    return result


def index_status(api: LazarusAPI, job_id: str | None = None) -> dict:
    return api.get("/status", **({"job_id": job_id} if job_id else {}))


def add_paper(api: LazarusAPI, url_or_path: str) -> dict:
    path = Path(url_or_path).expanduser()
    if path.is_file():
        with path.open("rb") as fh:
            return api.post("/upload", files={"file": (path.name, fh)})
    if url_or_path.startswith(("http://", "https://")):
        return api.post("/upload", data={"url": url_or_path})
    raise ValueError("give an http(s) URL or the path of a local PDF, Markdown or text file")


def build_server(api: LazarusAPI | None = None):
    from mcp.server.mcpserver import MCPServer

    api = api or LazarusAPI()
    server = MCPServer(name="lazarus", instructions=INSTRUCTIONS)

    @server.tool(name="ask_why")
    def ask_tool(question: str, k: int = 8) -> dict:
        """Ask why an ML project, method or experiment fell short. Returns a grounded answer,
        a confidence score and the cited sources (paper title, authors, year, arXiv link,
        page). Costs about $0.002 on the server's OpenRouter account."""
        return ask_why(api, question, k)

    @server.tool(name="search_papers")
    def search_tool(query: str, k: int = 8) -> dict:
        """Search the indexed papers (vector + keyword + knowledge graph) without an LLM.
        Returns the top passages with their paper details, and related graph facts."""
        return search_papers(api, query, k)

    @server.tool(name="explore_topic")
    def explore_tool(topic: str, limit: int = 10) -> dict:
        """Knowledge-graph view of a topic: matching entities with their relations
        (stated by the authors or inferred) and passages that mention it."""
        return explore_topic(api, topic, limit)

    @server.tool(name="index_status")
    def status_tool(job_id: str | None = None) -> dict:
        """Size of the index (papers, chunks, entities, relations) and, with a job id, the
        progress of an add_paper upload."""
        return index_status(api, job_id)

    @server.tool(name="add_paper")
    def add_tool(url_or_path: str) -> dict:
        """Add a paper to the index from an http(s) URL or a local file path (PDF,
        Markdown or text). Indexing runs in the background; check it with index_status."""
        return add_paper(api, url_or_path)

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
