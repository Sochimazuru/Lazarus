"""Hybrid retrieval: vector (pgvector cosine), keyword (Postgres full-text) and graph.

The three ranked lists are merged with weighted reciprocal rank fusion. The design report's
starting weights (0.50 / 0.35 / 0.15, k=60) were retuned with ``lazarus eval``; see WEIGHTS.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

import numpy as np

from lazarus.embedding import Embedder
from lazarus.storage import Chunk, Store

log = logging.getLogger(__name__)

# Tuned on half of the `lazarus eval` questions, checked on the other half (Dec 2026):
# nDCG@10 0.68 -> 0.78 and Hit@1 0.44 -> 0.62 on held-out questions, against k=60 and the
# old 0.50/0.35/0.15 weights. A small k lets each method's top hit count for more.
WEIGHTS = {"vector": 0.60, "keyword": 0.30, "graph": 0.15}
RRF_K = 10
STOPWORDS = frozenset(
    "the a an and or of to in on for with why what how did does do was were is are it its "
    "this that their our we they model fail failed failure".split()
)


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    score: float


@dataclass(frozen=True)
class Triple:
    source: str
    relation: str
    target: str
    stated: bool
    chunk_id: int


@dataclass
class Evidence:
    chunk: Chunk
    score: float
    methods: list[str]


@dataclass
class RetrievalResult:
    query: str
    hits: dict[str, list[Hit]]
    evidence: list[Evidence]
    triples: list[Triple] = field(default_factory=list)
    seconds: float = 0.0
    query_vector: np.ndarray | None = None  # for placing the query on the vector map


def vector_search(
    store: Store, embedder: Embedder, query: str, k: int, vec: np.ndarray | None = None
) -> list[Hit]:
    vec = embedder.embed_query(query) if vec is None else vec
    rows = store.conn.execute(
        "SELECT id, 1 - (embedding <=> %s) FROM chunks ORDER BY embedding <=> %s LIMIT %s",
        (vec, vec, k),
    ).fetchall()
    return [Hit(int(i), float(s)) for i, s in rows]


def keyword_search(store: Store, query: str, k: int) -> list[Hit]:
    """Full-text match on any query term (OR), ranked by cover density."""
    rows = store.conn.execute(
        "WITH q AS (SELECT nullif(replace(plainto_tsquery('english', %s)::text, '&', '|'), '')"
        " AS t) "
        "SELECT id, ts_rank_cd(tsv, to_tsquery('english', q.t)) AS r FROM chunks, q "
        "WHERE q.t IS NOT NULL AND tsv @@ to_tsquery('english', q.t) "
        "ORDER BY r DESC LIMIT %s",
        (query, k),
    ).fetchall()
    return [Hit(int(i), float(s)) for i, s in rows]


def query_terms(query: str) -> list[str]:
    return [t for t in re.findall(r"[\w.%-]+", query.lower()) if len(t) > 2 and t not in STOPWORDS]


def matching_entities(store: Store, text: str, limit: int = 20) -> list[str]:
    """Entities named in the text, or whose name contains one of its terms."""
    terms = query_terms(text)
    if not terms:
        return []
    rows = store.conn.execute(
        "SELECT name FROM entities WHERE position(key IN %s) > 0 "
        "OR key = ANY(%s) OR key ILIKE ANY(%s) "
        "ORDER BY (position(key IN %s) > 0) DESC, length(key) DESC LIMIT %s",
        (text.lower(), terms, [f"%{t}%" for t in terms], text.lower(), limit),
    ).fetchall()
    return [r[0] for r in rows]


def graph_search(store: Store, query: str, k: int) -> tuple[list[Hit], list[Triple]]:
    """Chunks that hold edges touching entities named in the query; stated edges count double."""
    names = matching_entities(store, query)
    if not names:
        return [], []
    rows = store.conn.execute(
        "SELECT source, relation, target, stated, chunk_id FROM relations "
        "WHERE lower(source) = ANY(%s) OR lower(target) = ANY(%s) ORDER BY stated DESC, id",
        ([n.lower() for n in names], [n.lower() for n in names]),
    ).fetchall()
    triples = [Triple(*r) for r in rows]
    scores: dict[int, float] = {}
    for t in triples:
        scores[t.chunk_id] = scores.get(t.chunk_id, 0.0) + (2.0 if t.stated else 1.0)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
    return [Hit(c, s) for c, s in ranked], triples


def fuse(
    hits: dict[str, list[Hit]], weights: dict[str, float] = WEIGHTS
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for method, ranked in hits.items():
        for rank, hit in enumerate(ranked, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + weights[method] / (RRF_K + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def retrieve(store: Store, embedder: Embedder, query: str, k: int = 8) -> RetrievalResult:
    start = time.perf_counter()
    graph_hits, triples = graph_search(store, query, k)
    query_vector = embedder.embed_query(query)
    hits = {
        "vector": vector_search(store, embedder, query, k, query_vector),
        "keyword": keyword_search(store, query, k),
        "graph": graph_hits,
    }
    fused = fuse(hits)[:k]
    chunks = store.chunks(c for c, _ in fused)
    evidence = [
        Evidence(chunks[c], s, [m for m, hs in hits.items() if any(h.chunk_id == c for h in hs)])
        for c, s in fused
    ]
    keep = {e.chunk.id for e in evidence}
    result = RetrievalResult(
        query,
        hits,
        evidence,
        [t for t in triples if t.chunk_id in keep],
        round(time.perf_counter() - start, 3),
        query_vector,
    )
    log.info(
        "retrieve q=%r took=%.3fs vector=%s keyword=%s graph=%s fused=%s",
        query,
        result.seconds,
        [(h.chunk_id, round(h.score, 3)) for h in hits["vector"]],
        [(h.chunk_id, round(h.score, 3)) for h in hits["keyword"]],
        [(h.chunk_id, h.score) for h in hits["graph"]],
        [(e.chunk.id, round(e.score, 4), e.methods) for e in evidence],
    )
    return result
