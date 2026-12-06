"""Pictures of the index: a 2-D map of the vector space and a view of the knowledge graph.

The vector map projects every chunk embedding (1024 dimensions) to 2-D with UMAP (cosine
metric), so nearby points are chunks with similar meaning. The fitted projection is saved,
which lets a query vector be placed on the same map: it lands among the chunks it is
closest to. Without ``umap-learn`` a PCA projection is used instead (coarser, but exact and
dependency-free). The projection is refitted when the number of chunks changes.
"""

from __future__ import annotations

import logging
import pickle
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lazarus.storage import Store

log = logging.getLogger(__name__)
_lock = threading.Lock()


@dataclass
class VectorMap:
    method: str
    chunk_ids: np.ndarray
    coords: np.ndarray  # (n, 2)
    doc_ids: list[str]
    modalities: list[str]
    reducer: object  # fitted UMAP, or (mean, components) for PCA

    def project(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        if self.method == "pca":
            mean, components = self.reducer
            return (vectors - mean) @ components.T
        return np.asarray(self.reducer.transform(vectors))


def _as_array(value) -> np.ndarray:
    """pgvector returns a numpy array or its own ``Vector`` type, depending on version."""
    return np.asarray(value.to_numpy() if hasattr(value, "to_numpy") else value)


def _load_vectors(store: Store) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    rows = store.conn.execute(
        "SELECT id, doc_id, modality, embedding FROM chunks ORDER BY id"
    ).fetchall()
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    vectors = np.array([_as_array(r[3]) for r in rows], dtype=np.float32)
    return ids, vectors, [r[1] for r in rows], [r[2] for r in rows]


def _fit(vectors: np.ndarray) -> tuple[str, object, np.ndarray]:
    try:
        if len(vectors) < 50:  # UMAP needs a neighbourhood; tiny indexes use PCA
            raise ImportError
        import umap

        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
        return "umap", reducer, reducer.fit_transform(vectors)
    except ImportError:
        mean = vectors.mean(axis=0)
        _, _, vt = np.linalg.svd(vectors - mean, full_matrices=False)
        components = vt[:2]
        return "pca", (mean, components), (vectors - mean) @ components.T


def vector_map(store: Store, cache_dir: Path) -> VectorMap:
    """The 2-D map of all chunks, fitted once per index size and cached on disk."""
    with _lock:
        count = store.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        path = cache_dir / f"vector_map_{count}.pkl"
        if path.exists():
            with path.open("rb") as fh:
                return pickle.load(fh)
        ids, vectors, doc_ids, modalities = _load_vectors(store)
        if len(ids) < 2:
            raise ValueError("index too small to map")
        log.info("fitting vector map over %d chunks", len(ids))
        method, reducer, coords = _fit(vectors)
        vmap = VectorMap(method, ids, np.asarray(coords), doc_ids, modalities, reducer)
        cache_dir.mkdir(parents=True, exist_ok=True)
        for old in cache_dir.glob("vector_map_*.pkl"):
            old.unlink()
        with path.open("wb") as fh:
            pickle.dump(vmap, fh)
        return vmap


def clean_title(title: str) -> str:
    """Strip markup MinerU leaves in some titles (e.g. small caps as <sub> runs)."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", title or "")).strip()


# Words that link everything and so explain nothing; never chosen as hubs.
GENERIC = {
    "model",
    "models",
    "method",
    "methods",
    "baseline",
    "baselines",
    "ablation study",
    "evaluation",
    "training",
    "experiment",
    "experiments",
    "authors",
    "dataset",
    "datasets",
    "llms",
    "llm",
    "issue",
    "results",
    "approach",
    "framework",
    "benchmark",
    "benchmarks",
    "performance",
    "accuracy",
    "data",
    "task",
    "tasks",
    "agent",
    "agents",
    "system",
}


def graph_view(
    store: Store, chunk_ids: list[int] | None = None, limit: int = 60, expand: int = 0
) -> dict:
    """Nodes and edges for drawing. Names that differ only in case are one node.

    Without ``chunk_ids``: the failure overview. Hubs are Issue entities, ranked by how
    many different papers raise them, with their most frequent relations.

    With ``chunk_ids`` (e.g. a query's evidence): the entities and relations extracted from
    those chunks, marked ``core``; ``expand`` adds up to that many more edges from the rest
    of the graph that touch those entities, edges joining two core entities first, so the
    answer's facts show how they connect.
    """
    agg = (
        "SELECT lower(source), relation, lower(target), bool_or(stated), count(*), "
        "min(doc_id), min(evidence) FROM relations "
    )
    if chunk_ids:
        rows = store.conn.execute(
            agg + "WHERE chunk_id = ANY(%s) GROUP BY 1, 2, 3 ORDER BY count(*) DESC LIMIT %s",
            (list(chunk_ids), limit * 2),
        ).fetchall()
        core = {n for r in rows for n in (r[0], r[2])}
        extra = []
        if expand and core:
            extra = store.conn.execute(
                agg + "WHERE (lower(source) = ANY(%s) OR lower(target) = ANY(%s)) "
                "AND NOT chunk_id = ANY(%s) GROUP BY 1, 2, 3 "
                "ORDER BY bool_and(lower(source) = ANY(%s) AND lower(target) = ANY(%s)) DESC, "
                "count(*) DESC LIMIT %s",
                (list(core), list(core), list(chunk_ids), list(core), list(core), expand),
            ).fetchall()
        tagged = [(*r, True) for r in rows] + [(*r, False) for r in extra]
    else:
        hubs = max(8, limit // 4)
        rows = store.conn.execute(
            "WITH ends AS (SELECT lower(source) AS n, doc_id FROM relations "
            "  UNION ALL SELECT lower(target), doc_id FROM relations), "
            "hubs AS (SELECT n FROM ends JOIN entities e ON e.key = n "
            "  WHERE length(n) > 3 AND e.type = 'Issue' "
            "  AND n <> ALL(%s) GROUP BY n "
            "  ORDER BY count(DISTINCT doc_id) DESC, count(*) DESC LIMIT %s) "
            + agg
            + "WHERE lower(source) IN (SELECT n FROM hubs) "
            "OR lower(target) IN (SELECT n FROM hubs) "
            "GROUP BY 1, 2, 3 ORDER BY count(*) DESC LIMIT %s",
            (list(GENERIC), hubs, limit),
        ).fetchall()
        core = set()
        tagged = [(*r, False) for r in rows]

    keys = {n for r in tagged for n in (r[0], r[2])}
    known = {
        k: (name, etype)
        for k, name, etype in store.conn.execute(
            "SELECT key, name, type FROM entities WHERE key = ANY(%s)", (list(keys),)
        ).fetchall()
    }

    def name(key: str) -> str:
        return known.get(key, (key, ""))[0]

    degree: dict[str, int] = {}
    for s_, _, t, _, n, _, _, _ in tagged:
        degree[s_] = degree.get(s_, 0) + n
        degree[t] = degree.get(t, 0) + n
    return {
        "nodes": [
            {
                "id": name(k),
                "type": known.get(k, ("", "Other"))[1],
                "degree": degree.get(k, 0),
                "core": k in core,
            }
            for k in sorted(keys)
        ],
        "edges": [
            {
                "source": name(s_),
                "relation": r,
                "target": name(t),
                "stated": st,
                "count": n,
                "doc_id": d,
                "evidence": (ev or "")[:200],
                "core": is_core,
            }
            for s_, r, t, st, n, d, ev, is_core in tagged
        ],
    }


TYPE_COLOURS = {
    "Model": "#4C78A8",
    "Dataset": "#F58518",
    "Metric": "#54A24B",
    "Value": "#B279A2",
    "Method": "#72B7B2",
    "Hardware": "#9D755D",
    "Issue": "#E45756",
    "Other": "#BAB0AC",
}


def render_snapshots(
    store: Store,
    vmap: VectorMap,
    out_dir: Path,
    query: str | None = None,
    query_vector: np.ndarray | None = None,
    hit_ids: list[int] | None = None,
    titles: dict[str, str] | None = None,
) -> list[Path]:
    """PNG snapshots: the vector map, the knowledge graph, and (with a query) the query's
    position on the map with its retrieved chunks, plus the graph of those chunks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    out_dir.mkdir(parents=True, exist_ok=True)
    titles = {k: clean_title(v) for k, v in (titles or {}).items()}
    docs = sorted(set(vmap.doc_ids))
    cmap = plt.get_cmap("tab20")
    colour = {d: cmap(i % 20) for i, d in enumerate(docs)}
    point_colours = [colour[d] for d in vmap.doc_ids]
    written = []

    def base_map(ax, alpha=0.55):
        ax.scatter(
            vmap.coords[:, 0], vmap.coords[:, 1], s=3, c=point_colours, alpha=alpha, linewidths=0
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig, ax = plt.subplots(figsize=(12, 10), dpi=130)
    base_map(ax)
    for d in docs:  # label each paper at the centre of its chunks
        pts = vmap.coords[[i for i, x in enumerate(vmap.doc_ids) if x == d]]
        if len(pts) >= 25:
            cx, cy = np.median(pts, axis=0)
            ax.annotate((titles.get(d) or d)[:38], (cx, cy), fontsize=5.5, ha="center", alpha=0.85)
    ax.set_title(
        f"Lazarus vector space: {len(vmap.chunk_ids):,} chunks from {len(docs)} papers "
        f"(1024-d Qwen3-Embedding, {vmap.method.upper()} to 2-D; colour = paper)"
    )
    path = out_dir / "vector_map.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    def draw_graph(view: dict, title: str, path: Path) -> None:
        g = nx.MultiDiGraph()
        for n in view["nodes"]:
            g.add_node(n["id"], type=n["type"])
        for e in view["edges"]:
            g.add_edge(e["source"], e["target"], label=e["relation"], stated=e["stated"])
        fig, ax = plt.subplots(figsize=(14, 11), dpi=130)
        pos = nx.spring_layout(g, k=2.6 / max(1, len(g) ** 0.5), seed=7, iterations=300)
        deg = dict(g.degree())
        nx.draw_networkx_edges(
            g,
            pos,
            ax=ax,
            alpha=0.35,
            arrows=True,
            arrowsize=7,
            edge_color=["#333" if d["stated"] else "#999" for _, _, d in g.edges(data=True)],
            style=["solid" if d["stated"] else "dashed" for _, _, d in g.edges(data=True)],
        )
        nx.draw_networkx_nodes(
            g,
            pos,
            ax=ax,
            node_size=[40 + 25 * deg[n] for n in g],
            node_color=[TYPE_COLOURS.get(g.nodes[n]["type"], "#BAB0AC") for n in g],
            alpha=0.9,
        )
        nx.draw_networkx_labels(g, pos, ax=ax, labels={n: n[:28] for n in g}, font_size=6)
        if len(g.edges) <= 80:
            labels = {(u, v): d["label"] for u, v, d in g.edges(data=True)}
            nx.draw_networkx_edge_labels(g, pos, ax=ax, edge_labels=labels, font_size=5)
        handles = [
            plt.Line2D([], [], marker="o", ls="", color=c, label=t) for t, c in TYPE_COLOURS.items()
        ]
        ax.legend(handles=handles, loc="lower left", fontsize=7, title="entity type")
        ax.set_title(title)
        ax.axis("off")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    stats = store.stats()
    draw_graph(
        graph_view(store, limit=60),
        f"Lazarus failure graph: issues raised by the most papers, and what they link to\n"
        f"(from {stats['entities']:,} entities and {stats['relations']:,} relations; "
        f"solid = stated by the authors, dashed = inferred)",
        out_dir / "knowledge_graph.png",
    )

    if query_vector is not None:
        q = vmap.project(query_vector)[0]
        hit_ids = hit_ids or []
        index = {int(c): i for i, c in enumerate(vmap.chunk_ids)}
        hits = [index[h] for h in hit_ids if h in index]
        fig, (ax, zoom) = plt.subplots(1, 2, figsize=(18, 8.5), dpi=130)
        for a in (ax, zoom):
            base_map(a, alpha=0.25)
            if hits:
                a.scatter(*vmap.coords[hits].T, s=40, facecolors="none", edgecolors="black")
                for h in hits:
                    a.plot(*zip(q, vmap.coords[h], strict=True), color="red", lw=0.6, alpha=0.6)
            a.scatter([q[0]], [q[1]], s=260, marker="*", color="red", edgecolors="black", zorder=5)
        pts = np.vstack([vmap.coords[hits], q[None, :]]) if hits else q[None, :]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = np.maximum((hi - lo) * 0.35, 0.6)
        zoom.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        zoom.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        for h in hits:
            d = vmap.doc_ids[h]
            zoom.annotate(
                (titles.get(d) or d)[:30],
                vmap.coords[h],
                fontsize=6,
                xytext=(4, 4),
                textcoords="offset points",
            )
        ax.set_title(f'Query on the vector map (red star): "{query}"', fontsize=9)
        zoom.set_title(
            f"Zoom: query at ({q[0]:.2f}, {q[1]:.2f}) and its {len(hits)} retrieved chunks",
            fontsize=9,
        )
        path = out_dir / "query_on_map.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
        if hit_ids:
            draw_graph(
                graph_view(store, chunk_ids=hit_ids, limit=40),
                f'Knowledge graph behind the answer to: "{query}"',
                out_dir / "query_graph.png",
            )
    return written
