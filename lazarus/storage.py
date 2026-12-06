"""PostgreSQL storage: pgvector for embeddings, tsvector for keyword search,
plain tables for the knowledge graph, upload jobs and the LLM response cache.

The embedding model name and dimension are pinned in ``meta`` when the schema is first
created; opening the store with a different model raises, so queries are always embedded
with the same model that built the index.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from lazarus.extraction import Entity, Relation


class EmbeddingMismatchError(RuntimeError):
    pass


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key text PRIMARY KEY, value text NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    source text NOT NULL,
    title text NOT NULL,
    indexed_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigserial PRIMARY KEY,
    doc_id text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page int NOT NULL,
    modality text NOT NULL,
    content text NOT NULL,
    embedding vector({dim}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS graph_done boolean NOT NULL DEFAULT false;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS authors text NOT NULL DEFAULT '';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS url text NOT NULL DEFAULT '';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS published text NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE TABLE IF NOT EXISTS entities (
    key text PRIMARY KEY,
    name text NOT NULL,
    type text NOT NULL,
    description text NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS relations (
    id bigserial PRIMARY KEY,
    doc_id text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id bigint NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    source text NOT NULL,
    relation text NOT NULL,
    target text NOT NULL,
    evidence text NOT NULL DEFAULT '',
    stated boolean NOT NULL
);
CREATE INDEX IF NOT EXISTS relations_source_idx ON relations (lower(source));
CREATE INDEX IF NOT EXISTS relations_target_idx ON relations (lower(target));
CREATE TABLE IF NOT EXISTS jobs (
    id text PRIMARY KEY,
    source text NOT NULL,
    status text NOT NULL,
    doc_id text,
    error text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS llm_cache (key text PRIMARY KEY, value text NOT NULL);
"""


def paper_meta(title: str, authors: str, url: str, published: str) -> dict:
    """Citation fields: e.g. label "Tran et al., 2026" for a paper with several authors."""
    names = [a for a in (authors or "").split("; ") if a]
    surname = names[0].split()[-1] if names else ""
    year = (published or "")[:4]
    if len(names) > 2:
        who = f"{surname} et al."
    elif len(names) == 2:
        who = f"{surname} and {names[1].split()[-1]}"
    else:
        who = surname
    label = ", ".join(x for x in (who, year) if x)
    return {"title": title, "authors": names, "year": year, "url": url, "label": label}


@dataclass(frozen=True)
class Chunk:
    id: int
    doc_id: str
    page: int
    modality: str
    content: str


class Store:
    def __init__(self, dsn: str, embedding_model: str, dim: int):
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        had_graph_done = self.conn.execute(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_name = 'chunks' AND column_name = 'graph_done'"
        ).fetchone()
        self.conn.execute(SCHEMA.format(dim=int(dim)))
        if not had_graph_done:  # older index: chunks that already have edges are done
            self.conn.execute(
                "UPDATE chunks SET graph_done = true WHERE id IN (SELECT chunk_id FROM relations)"
            )
        pinned = dict(self.conn.execute("SELECT key, value FROM meta").fetchall())
        wanted = {"embedding_model": embedding_model, "embedding_dim": str(dim)}
        if not pinned:
            for key, value in wanted.items():
                self.conn.execute("INSERT INTO meta VALUES (%s, %s)", (key, value))
        elif pinned != wanted:
            raise EmbeddingMismatchError(
                f"index was built with {pinned}, but this process uses {wanted}"
            )
        self.embedding_model = embedding_model
        self.dim = dim

    @classmethod
    def existing(cls, dsn: str) -> Store:
        """Open an index with its pinned embedding model, without loading that model."""
        with psycopg.connect(dsn) as conn:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        if not meta:
            raise EmbeddingMismatchError("the index is empty; run `lazarus index` first")
        return cls(dsn, meta["embedding_model"], int(meta["embedding_dim"]))

    def close(self) -> None:
        self.conn.close()

    # documents and chunks
    def replace_document(self, doc_id: str, source: str, title: str) -> None:
        """(Re)create a document row; old chunks and relations cascade away."""
        with self.conn.transaction():
            self.conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
            self.conn.execute(
                "INSERT INTO documents (id, source, title) VALUES (%s, %s, %s)",
                (doc_id, source, title),
            )

    def set_document_meta(
        self, doc_id: str, title: str, authors: list[str], url: str, published: str
    ) -> None:
        """Bibliographic details for citations (authors are stored "; "-separated)."""
        self.conn.execute(
            "UPDATE documents SET title = coalesce(nullif(%s, ''), title), authors = %s, "
            "url = %s, published = %s WHERE id = %s",
            (title, "; ".join(authors), url, published, doc_id),
        )

    def documents_meta(self, doc_ids) -> dict[str, dict]:
        """Title, authors, short citation label, year and link for each document."""
        rows = self.conn.execute(
            "SELECT id, title, authors, url, published FROM documents WHERE id = ANY(%s)",
            (list(doc_ids),),
        ).fetchall()
        return {r[0]: paper_meta(*r[1:]) for r in rows}

    def documents_missing_meta(self) -> list[tuple[str, str]]:
        """(doc id, source path) of documents without authors yet."""
        return self.conn.execute(
            "SELECT id, source FROM documents WHERE authors = '' ORDER BY indexed_at"
        ).fetchall()

    def has_document(self, doc_id: str) -> bool:
        return (
            self.conn.execute("SELECT 1 FROM documents WHERE id = %s", (doc_id,)).fetchone()
            is not None
        )

    def count_pending_graph(self) -> int:
        return self.conn.execute("SELECT count(*) FROM chunks WHERE NOT graph_done").fetchone()[0]

    def add_chunk(
        self, doc_id: str, page: int, modality: str, content: str, embedding: np.ndarray
    ) -> int:
        row = self.conn.execute(
            "INSERT INTO chunks (doc_id, page, modality, content, embedding) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (doc_id, page, modality, content, np.asarray(embedding, dtype=np.float32)),
        ).fetchone()
        return int(row[0])

    def chunks(self, ids: Iterable[int]) -> dict[int, Chunk]:
        rows = self.conn.execute(
            "SELECT id, doc_id, page, modality, content FROM chunks WHERE id = ANY(%s)",
            (list(ids),),
        ).fetchall()
        return {r[0]: Chunk(*r) for r in rows}

    # knowledge graph
    def add_graph(
        self, doc_id: str, chunk_id: int, entities: list[Entity], relations: list[Relation]
    ) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO entities (key, name, type, description) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (key) DO UPDATE SET "
                "type = CASE WHEN entities.type = 'Other' THEN EXCLUDED.type "
                "ELSE entities.type END, "
                "description = CASE WHEN entities.description = '' THEN EXCLUDED.description "
                "ELSE entities.description END",
                [(e.name.lower(), e.name, e.type, e.description) for e in entities],
            )
            cur.execute("UPDATE chunks SET graph_done = true WHERE id = %s", (chunk_id,))
            cur.executemany(
                "INSERT INTO relations (doc_id, chunk_id, source, relation, target, evidence, "
                "stated) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (doc_id, chunk_id, r.source, r.relation, r.target, r.evidence, r.stated)
                    for r in relations
                ],
            )

    def mark_graph_done(self, chunk_ids: Iterable[int]) -> None:
        self.conn.execute(
            "UPDATE chunks SET graph_done = true WHERE id = ANY(%s)", (list(chunk_ids),)
        )

    def reset_empty_graphs(self, min_chars: int = 300) -> int:
        """Re-queue chunks recorded with no relations, and drop cached empty extractions.

        Repairs runs where unparseable replies were stored as "nothing found". Short and
        mostly-LaTeX chunks (proofs, equations) are left alone: an empty graph is expected
        there. Returns how many chunks were re-queued.
        """
        rows = self.conn.execute(
            "SELECT id, content FROM chunks c WHERE graph_done "
            "AND NOT EXISTS (SELECT 1 FROM relations r WHERE r.chunk_id = c.id)"
        ).fetchall()
        ids = [
            cid
            for cid, text in rows
            if len(text) >= min_chars and text.count("\\") + text.count("$") <= len(text) / 40
        ]
        self.conn.execute(
            "DELETE FROM llm_cache WHERE value::jsonb @> '{\"relations\": []}' "
            "AND jsonb_array_length(value::jsonb -> 'relations') = 0"
        )
        self.conn.execute("UPDATE chunks SET graph_done = false WHERE id = ANY(%s)", (ids,))
        return len(ids)

    def audit_graph(self, leaked: tuple[str, ...] = ("71.2% top-1 accuracy",)) -> dict[str, int]:
        """Repair stored edges: delete ones naming a ``leaked`` phrase (an example once in the
        extraction prompt) that their chunk does not contain, and mark as inferred the
        stated edges that quote a number absent from their chunk."""
        from lazarus.extraction import is_grounded

        deleted = 0
        for phrase in leaked:
            number = phrase.split("%")[0]
            deleted += self.conn.execute(
                "DELETE FROM relations r USING chunks c WHERE c.id = r.chunk_id "
                "AND (lower(r.source) = lower(%s) OR lower(r.target) = lower(%s)) "
                "AND position(%s in c.content) = 0",
                (phrase, phrase, number),
            ).rowcount
        rows = self.conn.execute(
            "SELECT r.id, r.source, r.target, c.content FROM relations r "
            "JOIN chunks c ON c.id = r.chunk_id WHERE r.stated"
        ).fetchall()
        ungrounded = [
            rid
            for rid, src, tgt, text in rows
            if not (is_grounded(src, text) and is_grounded(tgt, text))
        ]
        self.conn.execute("UPDATE relations SET stated = false WHERE id = ANY(%s)", (ungrounded,))
        orphans = self.conn.execute(
            "DELETE FROM entities e WHERE NOT EXISTS (SELECT 1 FROM relations r "
            "WHERE lower(r.source) = e.key OR lower(r.target) = e.key)"
        ).rowcount
        return {"deleted": deleted, "marked_inferred": len(ungrounded), "orphans_removed": orphans}

    def pending_graph_chunks(self, after_id: int = 0, limit: int | None = None) -> list[Chunk]:
        """Chunks (id > ``after_id``) whose graph has not been extracted yet, in id order."""
        rows = self.conn.execute(
            "SELECT id, doc_id, page, modality, content FROM chunks "
            "WHERE NOT graph_done AND id > %s ORDER BY id LIMIT %s",
            (after_id, limit),
        ).fetchall()
        return [Chunk(*r) for r in rows]

    def triples_for(self, name: str) -> list[tuple[str, str, str, bool, int]]:
        """Edges touching an entity: (source, relation, target, stated, chunk_id)."""
        return self.conn.execute(
            "SELECT source, relation, target, stated, chunk_id FROM relations "
            "WHERE lower(source) = lower(%s) OR lower(target) = lower(%s) ORDER BY id",
            (name, name),
        ).fetchall()

    # jobs
    def create_job(self, source: str) -> str:
        job_id = uuid.uuid4().hex[:12]
        self.conn.execute(
            "INSERT INTO jobs (id, source, status) VALUES (%s, %s, 'pending')", (job_id, source)
        )
        return job_id

    def update_job(
        self, job_id: str, status: str, doc_id: str | None = None, error: str | None = None
    ) -> None:
        self.conn.execute(
            "UPDATE jobs SET status = %s, doc_id = coalesce(%s, doc_id), error = %s, "
            "updated_at = now() WHERE id = %s",
            (status, doc_id, error, job_id),
        )

    def job(self, job_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT id, source, status, doc_id, error FROM jobs WHERE id = %s", (job_id,)
        ).fetchone()
        return (
            dict(zip(("id", "source", "status", "doc_id", "error"), row, strict=True))
            if row
            else None
        )

    # LLM response cache, keyed by model + prompt hash, so re-indexing costs nothing
    def cache_get(self, key: str) -> object | None:
        row = self.conn.execute("SELECT value FROM llm_cache WHERE key = %s", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_set(self, key: str, value: object) -> None:
        self.conn.execute(
            "INSERT INTO llm_cache VALUES (%s, %s) ON CONFLICT (key) DO UPDATE "
            "SET value = EXCLUDED.value",
            (key, json.dumps(value)),
        )

    def stats(self) -> dict:
        one = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "documents": one("SELECT count(*) FROM documents"),
            "chunks": one("SELECT count(*) FROM chunks"),
            "entities": one("SELECT count(*) FROM entities"),
            "relations": one("SELECT count(*) FROM relations"),
            "jobs_pending": one("SELECT count(*) FROM jobs WHERE status IN ('pending', 'running')"),
            "jobs_failed": one("SELECT count(*) FROM jobs WHERE status = 'failed'"),
            "last_indexed": one("SELECT max(indexed_at) FROM documents"),
            "embedding_model": self.embedding_model,
            "embedding_dim": self.dim,
        }
