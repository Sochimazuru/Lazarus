"""End-to-end indexing: parse -> caption figures -> chunk -> embed -> extract graph -> store."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from lazarus import ingestion
from lazarus.config import Settings
from lazarus.embedding import Embedder
from lazarus.extraction import (
    Entity,
    ExtractionError,
    Relation,
    build_prompt,
    extract_graph,
)
from lazarus.ingestion import Block, ParsedDocument
from lazarus.llm import BudgetExceededError, OpenAICompatClient, OpenRouterClient
from lazarus.storage import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    page: int
    modality: str
    text: str


def chunk_blocks(
    blocks: list[Block],
    embedder: Embedder,
    max_chars: int = 1500,
    min_chars: int = 300,
    min_similarity: float = 0.5,
) -> list[Chunk]:
    """Semantic chunking: adjacent paragraphs merge while they stay on topic.

    A paragraph joins the open chunk if the chunk is still short, or if its embedding is
    close to the previous paragraph's (same model as retrieval); headings always start a
    new chunk and are carried as a prefix. Figures and tables are chunks of their own.
    """
    texts = [b for b in blocks if b.kind in {"text", "equation"} and b.heading_level == 0]
    vectors = dict(
        zip(map(id, texts), embedder.embed_documents([b.text for b in texts]), strict=True)
    )
    chunks: list[Chunk] = []
    heading, parts, page, prev_vec = "", [], 1, None

    def flush() -> None:
        if parts:
            body = "\n".join(parts)
            chunks.append(Chunk(page, "text", f"{heading}\n{body}" if heading else body))
            parts.clear()

    for block in blocks:
        if block.heading_level:
            flush()
            heading, prev_vec = block.text, None
        elif block.kind in {"image", "table"}:
            flush()
            prev_vec = None
            chunks.append(Chunk(block.page, block.kind, block.text or f"[{block.kind}]"))
        else:
            vec = vectors[id(block)]
            size = sum(len(p) for p in parts)
            on_topic = prev_vec is not None and float(np.dot(vec, prev_vec)) >= min_similarity
            if parts and (size + len(block.text) > max_chars or not (size < min_chars or on_topic)):
                flush()
            if not parts:
                page = block.page
            parts.append(block.text)
            prev_vec = vec
    flush()
    return chunks


@dataclass
class IndexReport:
    doc_id: str
    title: str
    chunks: int
    entities: int
    relations: int
    figures_captioned: int
    extraction_skipped: int
    seconds: float


# Sections with nothing to say about why a project failed; their chunks stay searchable but
# are not sent for graph extraction.
SKIP_GRAPH = re.compile(r"^\W*(\d+\.?\s*)?(references|bibliography|acknowledge?ments?)\b", re.I)


def wants_graph(text: str) -> bool:
    return not SKIP_GRAPH.match(text.lstrip().split("\n", 1)[0])


def _cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{build_prompt(text)}".encode()).hexdigest()


def _cached_graph(store: Store, key: str) -> tuple[list[Entity], list[Relation]] | None:
    cached = store.cache_get(key)
    if cached is None:
        return None
    return (
        [Entity(**e) for e in cached["entities"]],
        [Relation(**r) for r in cached["relations"]],
    )


def _cache_graph(store: Store, key: str, entities: list[Entity], relations: list[Relation]):
    store.cache_set(
        key,
        {"entities": [asdict(e) for e in entities], "relations": [asdict(r) for r in relations]},
    )


@dataclass
class ExtractReport:
    chunks: int = 0
    skipped: int = 0
    cached: int = 0
    failed: int = 0
    entities: int = 0
    relations: int = 0
    seconds: float = 0.0
    stopped: str = ""


def extract_pending(
    store: Store,
    llm: OpenRouterClient | OpenAICompatClient,
    model: str,
    workers: int = 1,
    limit: int | None = None,
    batch: int = 128,
    deadline: float | None = None,
    max_tokens: int = 1500,
) -> ExtractReport:
    """Extract the graph for every chunk not done yet; resumable and cached.

    LLM calls run ``workers`` at a time (a vLLM server batches them); database writes stay
    on this thread. Reference and acknowledgement sections are marked done without a call.
    ``deadline`` (a ``time.monotonic()`` value) stops it between batches, e.g. before a
    pod's time cap; whatever is left stays pending for the next run.
    """
    report, start, after = ExtractReport(), time.perf_counter(), 0
    with ThreadPoolExecutor(workers) as pool:
        while limit is None or report.chunks < limit:
            if deadline is not None and time.monotonic() > deadline:
                report.stopped = "deadline reached; remaining chunks stay pending"
                break
            size = batch if limit is None else min(batch, limit - report.chunks)
            chunks = store.pending_graph_chunks(after, size)
            if not chunks:
                break
            after = chunks[-1].id
            todo = []
            for c in chunks:
                report.chunks += 1
                if not wants_graph(c.content):
                    store.mark_graph_done([c.id])
                    report.skipped += 1
                    continue
                key = _cache_key(model, c.content)
                graph = _cached_graph(store, key)
                if graph is not None:
                    report.cached += 1
                    store.add_graph(c.doc_id, c.id, *graph)
                else:
                    todo.append((c, key))
            futures = [
                pool.submit(extract_graph, c.content, llm, model, max_tokens) for c, _ in todo
            ]
            for (chunk, key), future in zip(todo, futures, strict=True):
                try:
                    entities, relations = future.result()
                except BudgetExceededError as exc:
                    report.stopped = str(exc)
                    for f in futures:
                        f.cancel()
                    break
                except Exception as exc:  # a bad reply must not stop a long run
                    log.warning("extraction failed for chunk %d: %s", chunk.id, exc)
                    report.failed += 1
                    continue
                _cache_graph(store, key, entities, relations)
                store.add_graph(chunk.doc_id, chunk.id, entities, relations)
                report.entities += len(entities)
                report.relations += len(relations)
            if report.stopped:
                break
            log.info("graph extraction: %s", asdict(report))
    report.seconds = round(time.perf_counter() - start, 1)
    return report


class Indexer:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        embedder: Embedder,
        llm: OpenRouterClient | None,
        extract: bool = True,
    ):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.extract = extract  # False: captions only; run ``extract_pending`` later

    def parse(self, path: Path, work_dir: Path) -> ParsedDocument:
        suffix = path.suffix.lower()
        if suffix in ingestion.TEXT_SUFFIXES:
            return ingestion.parse_text(path)
        if suffix != ".pdf":
            raise ValueError(f"unsupported file type {suffix!r}")
        cached = ingestion.parse_cached(path, work_dir)
        if cached is not None:
            return cached
        if self.settings.mineru_api_url:
            return ingestion.parse_pdf_remote(
                path, self.settings.mineru_api_url, work_dir, self.settings.mineru_backend
            )
        return ingestion.parse_pdf_local(path, work_dir, self.settings.mineru_backend)

    def _graph(self, text: str) -> tuple[list[Entity], list[Relation]]:
        model = self.settings.llm_model
        key = _cache_key(model, text)
        graph = _cached_graph(self.store, key)
        if graph is None:
            graph = extract_graph(text, self.llm, model)
            _cache_graph(self.store, key, *graph)
        return graph

    def index(self, path: Path, work_dir: Path, source: str | None = None) -> IndexReport:
        start = time.perf_counter()
        doc = self.parse(path, work_dir)
        captioned = 0
        if self.llm and self.settings.caption_figures and doc.figures:
            captioned = ingestion.caption_figures(
                doc,
                self.llm,
                self.settings.vision_model,
                self.settings.max_figures_per_doc,
                cache=self.store,
            )
        chunks = chunk_blocks(doc.blocks, self.embedder)
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.store.replace_document(doc.doc_id, source or doc.source, doc.title)

        n_entities = n_relations = skipped = 0
        budget_left = self.llm is not None and self.extract
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk_id = self.store.add_chunk(
                doc.doc_id, chunk.page, chunk.modality, chunk.text, vector
            )
            if not budget_left:
                skipped += 1
                continue
            if not wants_graph(chunk.text):
                self.store.mark_graph_done([chunk_id])
                continue
            try:
                entities, relations = self._graph(chunk.text)
            except BudgetExceededError as exc:
                log.warning("graph extraction stopped, chunks stay searchable: %s", exc)
                budget_left = False
                skipped += 1
                continue
            except ExtractionError as exc:  # chunk stays pending for `lazarus extract`
                log.warning("graph extraction failed for one chunk: %s", exc)
                skipped += 1
                continue
            self.store.add_graph(doc.doc_id, chunk_id, entities, relations)
            n_entities += len(entities)
            n_relations += len(relations)

        report = IndexReport(
            doc.doc_id,
            doc.title,
            len(chunks),
            n_entities,
            n_relations,
            captioned,
            skipped,
            round(time.perf_counter() - start, 2),
        )
        log.info("indexed %s", asdict(report))
        return report
