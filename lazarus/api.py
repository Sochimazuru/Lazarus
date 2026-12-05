"""REST API: the four Lazarus skills (upload, query, explore, status).

Run with: ``uvicorn lazarus.api:create_app --factory``. Every endpoint needs the
``X-API-Key`` header to match ``LAZARUS_API_KEY``.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    Form,
    HTTPException,
    Request,
    Security,
    UploadFile,
)
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from lazarus.answer import compose_answer
from lazarus.config import Settings
from lazarus.embedding import Embedder
from lazarus.humanize import humanize
from lazarus.indexer import Indexer
from lazarus.ingestion import TEXT_SUFFIXES
from lazarus.llm import Budget, BudgetExceededError, OpenRouterClient
from lazarus.observability import Metrics, configure_logging
from lazarus.retrieval import keyword_search, matching_entities, retrieve
from lazarus.storage import Store

log = logging.getLogger(__name__)

ALLOWED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}
MAX_DOWNLOAD_BYTES = 50_000_000


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=8, ge=1, le=20)


def _download(url: str, dest_dir: Path) -> Path:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(400, "url must be http(s)")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as resp:
        resp.raise_for_status()
        suffix = Path(parsed.path).suffix.lower()
        if "pdf" in resp.headers.get("content-type", ""):
            suffix = ".pdf"
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(415, f"unsupported file type {suffix or 'unknown'}")
        dest = dest_dir / f"{secrets.token_hex(8)}{suffix}"
        size = 0
        with dest.open("wb") as fh:
            for part in resp.iter_bytes():
                size += len(part)
                if size > MAX_DOWNLOAD_BYTES:
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, "file too large")
                fh.write(part)
    return dest


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    llm: OpenRouterClient | None = None,
    store_factory: Callable[[], Store] | None = None,
) -> FastAPI:
    configure_logging()
    settings = settings or Settings.from_env()
    if not settings.api_key:
        raise RuntimeError("LAZARUS_API_KEY must be set")
    embedder = embedder or Embedder(settings.embedding_model)
    if llm is None and settings.openrouter_key:
        llm = OpenRouterClient(
            settings.openrouter_key, Budget(settings.max_spend_usd), settings.min_credit_usd
        )
    if store_factory is None:

        def store_factory() -> Store:
            return Store(settings.database_url, embedder.model_name, embedder.dim)

    store = store_factory()
    data_dir = Path(settings.data_dir)
    uploads = data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    index_lock = threading.Lock()  # one indexing job at a time bounds memory and spend

    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_key(key: str | None = Security(header)) -> None:
        if not key or not secrets.compare_digest(key, settings.api_key):
            raise HTTPException(401, "invalid or missing X-API-Key")

    app = FastAPI(title="Lazarus", dependencies=[Depends(require_key)])
    metrics = Metrics()
    log.info(
        "lazarus up: llm=%s vision=%s answer=%s embedding=%s (%d-dim) budget=$%.2f",
        settings.llm_model,
        settings.vision_model,
        settings.answer_model,
        embedder.model_name,
        embedder.dim,
        settings.max_spend_usd,
    )

    @app.middleware("http")
    async def time_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        seconds = time.perf_counter() - start
        metrics.record(f"{request.method} {request.url.path}", seconds, response.status_code < 500)
        log.info(
            "%s %s -> %d in %.3fs", request.method, request.url.path, response.status_code, seconds
        )
        return response

    def run_job(job_id: str, path: Path, source: str) -> None:
        with index_lock:
            job_store = store_factory()  # own connection: never share a transaction
            try:
                job_store.update_job(job_id, "running")
                report = Indexer(settings, job_store, embedder, llm).index(
                    path, data_dir / "parsed", source=source
                )
                job_store.update_job(job_id, "done", doc_id=report.doc_id)
            except Exception as exc:  # recorded on the job; surfaced via /status
                log.exception("job %s failed", job_id)
                job_store.update_job(job_id, "failed", error=str(exc)[:500])
            finally:
                job_store.close()

    @app.post("/upload", status_code=202)
    def upload(
        background: BackgroundTasks,
        file: UploadFile | None = None,
        url: str | None = Form(default=None),
    ) -> dict:
        if file is not None and file.filename:
            suffix = Path(file.filename).suffix.lower()
            if suffix not in ALLOWED_SUFFIXES:
                raise HTTPException(415, f"unsupported file type {suffix}")
            path = uploads / f"{secrets.token_hex(8)}{suffix}"
            path.write_bytes(file.file.read())
            source = file.filename
        elif url:
            path, source = _download(url, uploads), url
        else:
            raise HTTPException(400, "send a file or a url")
        job_id = store.create_job(source)
        background.add_task(run_job, job_id, path, source)
        return {"job_id": job_id, "status": "pending"}

    @app.post("/query")
    def query(req: QueryRequest) -> dict:
        if llm is None:
            raise HTTPException(503, "OPENROUTER_KEY is not configured")
        result = retrieve(store, embedder, req.query, req.k)
        try:
            answer = compose_answer(result, llm, settings.answer_model)
        except BudgetExceededError as exc:
            raise HTTPException(402, str(exc)) from exc
        return {
            "query": req.query,
            "answer": humanize(answer.text),
            "confidence": answer.confidence,
            "sources": answer.sources,
            "retrieval_seconds": result.seconds,
            "model": settings.answer_model,
        }

    @app.get("/explore")
    def explore(topic: str, limit: int = 10) -> dict:
        entities = []
        for name in matching_entities(store, topic, limit):
            row = store.conn.execute(
                "SELECT type, description FROM entities WHERE key = lower(%s)", (name,)
            ).fetchone()
            edges = [
                {"source": s, "relation": r, "target": t, "stated": st}
                for s, r, t, st, _ in store.triples_for(name)[:25]
            ]
            entities.append({"name": name, "type": row[0], "description": row[1], "edges": edges})
        chunk_ids = [h.chunk_id for h in keyword_search(store, topic, limit)]
        chunks = store.chunks(chunk_ids)
        passages = [
            {"doc_id": c.doc_id, "page": c.page, "modality": c.modality, "snippet": c.content[:300]}
            for c in (chunks[i] for i in chunk_ids)
        ]
        return {"topic": topic, "entities": entities, "passages": passages}

    @app.get("/status")
    def status(job_id: str | None = None) -> dict:
        body: dict = {"index": store.stats()}
        if llm is not None:
            body["spend"] = {
                "model_calls": llm.budget.calls,
                "spent_usd": round(llm.budget.spent_usd, 5),
                "cap_usd": llm.budget.cap_usd,
            }
        if job_id:
            job = store.job(job_id)
            if job is None:
                raise HTTPException(404, "unknown job")
            body["job"] = job
        return body

    @app.get("/metrics")
    def get_metrics() -> dict:
        return {"routes": metrics.snapshot(), "index": store.stats()}

    return app
