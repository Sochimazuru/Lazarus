"""Retrieval metrics over queries with known relevant chunks: Recall@k and MRR."""

from __future__ import annotations

from dataclasses import dataclass

from lazarus.embedding import Embedder
from lazarus.retrieval import retrieve
from lazarus.storage import Store


@dataclass(frozen=True)
class Case:
    query: str
    relevant: frozenset[int]  # chunk ids that answer the query


def recall_at_k(ranked: list[int], relevant: frozenset[int], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: list[int], relevant: frozenset[int]) -> float:
    return next((1.0 / i for i, c in enumerate(ranked, start=1) if c in relevant), 0.0)


def evaluate(store: Store, embedder: Embedder, cases: list[Case], k: int = 5) -> dict:
    recalls, rrs = [], []
    for case in cases:
        ranked = [e.chunk.id for e in retrieve(store, embedder, case.query, k).evidence]
        recalls.append(recall_at_k(ranked, case.relevant, k))
        rrs.append(reciprocal_rank(ranked, case.relevant))
    n = len(cases) or 1
    return {
        f"recall@{k}": round(sum(recalls) / n, 3),
        "mrr": round(sum(rrs) / n, 3),
        "queries": len(cases),
    }
