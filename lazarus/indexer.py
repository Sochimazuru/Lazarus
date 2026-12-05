"""End-to-end indexing: parse -> caption figures -> chunk -> embed -> extract graph -> store."""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from lazarus import ingestion
from lazarus.config import Settings
from lazarus.embedding import Embedder
from lazarus.extraction import Entity, Relation, build_prompt, extract_graph
from lazarus.ingestion import Block, ParsedDocument
from lazarus.llm import BudgetExceededError, OpenRouterClient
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


class Indexer:
    def __init__(
        self, settings: Settings, store: Store, embedder: Embedder, llm: OpenRouterClient | None
    ):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.llm = llm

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
        key = hashlib.sha256(f"{model}\n{build_prompt(text)}".encode()).hexdigest()
        cached = self.store.cache_get(key)
        if cached is not None:
            return (
                [Entity(**e) for e in cached["entities"]],
                [Relation(**r) for r in cached["relations"]],
            )
        entities, relations = extract_graph(text, self.llm, model)
        self.store.cache_set(
            key,
            {
                "entities": [asdict(e) for e in entities],
                "relations": [asdict(r) for r in relations],
            },
        )
        return entities, relations

    def index(self, path: Path, work_dir: Path, source: str | None = None) -> IndexReport:
        start = time.perf_counter()
        doc = self.parse(path, work_dir)
        captioned = 0
        if self.llm and self.settings.caption_figures and doc.figures:
            captioned = ingestion.caption_figures(
                doc, self.llm, self.settings.vision_model, self.settings.max_figures_per_doc
            )
        chunks = chunk_blocks(doc.blocks, self.embedder)
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.store.replace_document(doc.doc_id, source or doc.source, doc.title)

        n_entities = n_relations = skipped = 0
        budget_left = self.llm is not None
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk_id = self.store.add_chunk(
                doc.doc_id, chunk.page, chunk.modality, chunk.text, vector
            )
            if not budget_left:
                skipped += 1
                continue
            try:
                entities, relations = self._graph(chunk.text)
            except BudgetExceededError as exc:
                log.warning("graph extraction stopped, chunks stay searchable: %s", exc)
                budget_left = False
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
