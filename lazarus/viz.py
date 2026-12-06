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
    "failure",
    "failures",
    "future work",
    "gate",
    "limitation",
    "limitations",
    "error",
    "errors",
    "problem",
    "problems",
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


def failure_overview(store: Store, hubs: int = 8, per_hub: int = 4) -> list[dict]:
    """The Issue entities raised by the most papers, each with its most frequent links."""
    rows = store.conn.execute(
        "WITH ends AS (SELECT lower(source) AS n, doc_id FROM relations "
        "  UNION ALL SELECT lower(target), doc_id FROM relations) "
        "SELECT e.name, count(DISTINCT ends.doc_id) FROM ends JOIN entities e ON e.key = ends.n "
        "WHERE e.type = 'Issue' AND length(ends.n) > 3 AND ends.n <> ALL(%s) "
        "GROUP BY e.name ORDER BY count(DISTINCT ends.doc_id) DESC, count(*) DESC LIMIT %s",
        (list(GENERIC), hubs),
    ).fetchall()
    out = []
    for name, papers in rows:
        edges = store.conn.execute(
            "SELECT relation, CASE WHEN lower(source) = lower(%s) THEN target ELSE source END, "
            "lower(source) = lower(%s), bool_or(stated), count(*) FROM relations "
            "WHERE lower(source) = lower(%s) OR lower(target) = lower(%s) "
            "GROUP BY 1, 2, 3 ORDER BY bool_or(stated) DESC, count(*) DESC LIMIT %s",
            (name, name, name, name, per_hub * 3),
        ).fetchall()
        seen, picked = set(), []
        for relation, other, outgoing, stated, n in edges:
            if other.lower() in seen or other.lower() == name.lower():
                continue
            seen.add(other.lower())
            picked.append((relation, other, outgoing, stated, n))
            if len(picked) == per_hub:
                break
        out.append({"name": name, "papers": papers, "edges": picked})
    return out


def _radial_tree(graph, root, ring: float = 3.0) -> dict:
    """Radial tree layout: ``root`` in the centre, each BFS level on the next ring, every
    subtree in its own angular slice (sized by its leaf count), so boxes do not collide."""
    import math

    import networkx as nx

    tree = nx.bfs_tree(graph, root)
    leaves: dict = {}

    def count(node) -> int:
        kids = list(tree.successors(node))
        leaves[node] = sum(count(k) for k in kids) if kids else 1
        return leaves[node]

    count(root)
    pos = {root: (0.0, 0.0)}

    def place(node, lo: float, hi: float, depth: int) -> None:
        kids = list(tree.successors(node))
        total = sum(leaves[k] for k in kids) or 1
        start = lo
        for kid in kids:
            span = (hi - lo) * leaves[kid] / total
            angle = start + span / 2
            radius = ring * (depth + 1) * (1.0 if depth == 0 else 0.85)
            pos[kid] = (radius * math.cos(angle), radius * math.sin(angle))
            place(kid, start, start + span, depth + 1)
            start += span

    place(root, 0.0, 2 * math.pi, 0)
    return pos


def _wrap(text: str, width: int = 22, lines: int = 2) -> str:
    import textwrap

    parts = textwrap.wrap(text, width) or [text]
    if len(parts) > lines:
        parts = parts[:lines]
        parts[-1] = parts[-1][: width - 1] + "…"
    return "\n".join(parts)


def render_snapshots(
    store: Store,
    vmap: VectorMap,
    out_dir: Path,
    query: str | None = None,
    query_vector: np.ndarray | None = None,
    hit_ids: list[int] | None = None,
    titles: dict[str, str] | None = None,
    cited_ids: list[int] | None = None,
) -> list[Path]:
    """Legible PNG snapshots: the vector space; the area of it a query lands in; the
    failure overview of the knowledge graph; and the graph behind one answer."""
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    from matplotlib.patches import Ellipse

    out_dir.mkdir(parents=True, exist_ok=True)
    titles = {k: clean_title(v) for k, v in (titles or {}).items()}
    docs = sorted(set(vmap.doc_ids))
    cmap = plt.get_cmap("tab20")
    colour = {d: cmap(i % 20) for i, d in enumerate(docs)}
    xy = vmap.coords
    written: list[Path] = []
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 15})

    def save(fig, name: str) -> None:
        path = out_dir / name
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        written.append(path)

    def clean_axes(ax) -> None:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # 1. The vector space: points only.
    fig, ax = plt.subplots(figsize=(12, 12), dpi=150)
    ax.scatter(xy[:, 0], xy[:, 1], s=2.5, c=[colour[d] for d in vmap.doc_ids], alpha=0.7, lw=0)
    clean_axes(ax)
    ax.set_title(
        f"Lazarus vector space: {len(xy):,} chunks from {len(docs)} papers\n"
        f"1024-dimensional Qwen3 embeddings projected to 2-D ({vmap.method.upper()}); "
        "one colour per paper",
        pad=14,
    )
    save(fig, "vector_map.png")

    # 2. Where a query lands: the cluster of the paper that answers it, highlighted.
    if query_vector is not None:
        index = {int(c): i for i, c in enumerate(vmap.chunk_ids)}
        hits = [index[h] for h in (hit_ids or []) if h in index]
        focus = [index[h] for h in (cited_ids or hit_ids or []) if h in index] or hits
        top = (
            max(
                {vmap.doc_ids[h] for h in focus},
                key=lambda d: sum(vmap.doc_ids[h] == d for h in focus),
            )
            if focus
            else None
        )
        cluster = np.array([i for i, d in enumerate(vmap.doc_ids) if d == top]) if top else hits
        pts = xy[cluster] if len(cluster) else xy[hits]
        centre = np.median(pts, axis=0)
        dist = np.linalg.norm(pts - centre, axis=1)
        # The dense core around the retrieved chunks, not the paper's stray chunks elsewhere.
        anchor = np.median(xy[hits], axis=0) if hits else centre
        dist = np.linalg.norm(pts - anchor, axis=1)
        core = pts[dist <= max(np.percentile(dist, 55), 0.3)]
        lo, hi = core.min(axis=0), core.max(axis=0)
        span = np.maximum(hi - lo, 0.6) * 1.35 + 0.4
        fig, ax = plt.subplots(figsize=(12, 12), dpi=150)
        ax.scatter(xy[:, 0], xy[:, 1], s=2, c="#cfcfcf", alpha=0.6, lw=0)
        ax.add_patch(
            Ellipse(
                (lo + hi) / 2,
                span[0],
                span[1],
                facecolor="#e4572e22",
                edgecolor="#c0392b",
                lw=2.2,
                ls="--",
                zorder=3,
            )
        )
        if len(cluster):
            ax.scatter(*xy[cluster].T, s=7, c="#e4572e", alpha=0.85, lw=0, zorder=4)
        if hits:
            ax.scatter(*xy[hits].T, s=46, c="#c0392b", edgecolors="black", lw=0.8, zorder=5)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        left = (lo[0] + hi[0]) / 2 < (x0 + x1) / 2
        corner = (
            (x1 - 0.03 * (x1 - x0), y1 - 0.04 * (y1 - y0))
            if left
            else (x0 + 0.03 * (x1 - x0), y1 - 0.04 * (y1 - y0))
        )
        edge = (lo + hi) / 2 + np.array([span[0] / 2 if left else -span[0] / 2, 0])
        ax.annotate(
            "The answer lives in this cluster:\n"
            + _wrap(titles.get(top, top or ""), 40, 3)
            + f"\n({len(cluster)} chunks of this paper; {len(hits)} retrieved)",
            xy=edge,
            xytext=corner,
            ha="right" if left else "left",
            va="top",
            fontsize=12,
            bbox={"boxstyle": "round,pad=0.5", "fc": "white", "ec": "#c0392b"},
            arrowprops={"arrowstyle": "-|>", "color": "#c0392b", "lw": 1.8},
            zorder=6,
        )
        clean_axes(ax)
        ax.set_title(
            "Where the query lands in the vector space\n"
            + _wrap(f"“{query}”", 80, 2)
            + "\nred: the paper's chunks; dots outlined in black: chunks retrieved for the answer",
            pad=14,
        )
        save(fig, "query_on_map.png")

    def boxed(ax, x, y, text, colour, size=9, bold=False):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=size,
            zorder=6,
            fontweight="bold" if bold else "normal",
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": colour, "lw": 1.4},
        )

    # 3. Failure overview: issue hubs on a ring, their links fanned outward.
    overview = failure_overview(store)
    if overview:
        fig, ax = plt.subplots(figsize=(18, 18), dpi=130)
        n = len(overview)
        for i, hub in enumerate(overview):
            a = 2 * math.pi * i / n + math.pi / 2
            hx, hy = 3.6 * math.cos(a), 3.6 * math.sin(a)
            k = len(hub["edges"])
            for j, (relation, other, outgoing, stated, _n) in enumerate(hub["edges"]):
                b = a + (j - (k - 1) / 2) * 0.5
                reach = 1.9 if j % 2 == 0 else 2.6  # staggered so neighbours never touch
                ox, oy = hx + reach * math.cos(b), hy + reach * math.sin(b)
                start, end = ((hx, hy), (ox, oy)) if outgoing else ((ox, oy), (hx, hy))
                ax.annotate(
                    "",
                    xy=end,
                    xytext=start,
                    zorder=2,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": "#555" if stated else "#999",
                        "lw": 1.3,
                        "ls": "-" if stated else "--",
                        "shrinkA": 28,
                        "shrinkB": 28,
                    },
                )
                ax.text(
                    (hx + ox) / 2,
                    (hy + oy) / 2,
                    relation.replace("_", " "),
                    fontsize=8,
                    color="#444",
                    style="italic",
                    ha="center",
                    va="center",
                    zorder=3,
                    bbox={"fc": "white", "ec": "none", "pad": 0.5, "alpha": 0.85},
                )
                boxed(ax, ox, oy, _wrap(other, 20, 2), "#9aa5b1", size=9)
            boxed(
                ax,
                hx,
                hy,
                _wrap(hub["name"], 18, 2) + f"\n{hub['papers']} papers",
                TYPE_COLOURS["Issue"],
                size=12,
                bold=True,
            )
        boxed(
            ax,
            0,
            0,
            f"Recurring failure\nissues across\n{len(docs)} papers",
            "#333",
            size=13,
            bold=True,
        )
        ax.set_xlim(-7.6, 7.6)
        ax.set_ylim(-7.6, 7.6)
        ax.set_aspect("equal")
        ax.axis("off")
        stats = store.stats()
        ax.set_title(
            f"Lazarus knowledge graph: the {n} issues raised by the most papers and their "
            f"strongest links\n(from {stats['entities']:,} entities and {stats['relations']:,} "
            "relations; solid = stated by the authors, dashed = inferred)",
            fontsize=16,
            pad=16,
        )
        save(fig, "knowledge_graph.png")

    # 4. The graph behind one answer: its most important facts, one tile per component.
    if hit_ids:
        view = graph_view(store, chunk_ids=hit_ids, limit=80)
        types = {nd["id"]: nd["type"] for nd in view["nodes"]}
        rank = {"Issue": 3, "Model": 2, "Dataset": 2, "Method": 1, "Metric": 1}

        def importance(e):
            return (
                rank.get(types.get(e["source"]), 0) + rank.get(types.get(e["target"]), 0),
                e["stated"],
                e["count"],
            )

        # Keep the picture connected: grow outward from the most important entity of the
        # largest cluster of facts, then add the second cluster as a side panel if it has
        # enough to say.
        full = nx.Graph()
        for e in view["edges"]:
            full.add_edge(e["source"], e["target"], e=e)
        clusters = sorted(
            nx.connected_components(full),
            key=lambda c: sum(
                importance(d["e"])[0] for _, _, d in full.subgraph(c).edges(data=True)
            ),
            reverse=True,
        )

        def grow(cluster, budget):
            sub = full.subgraph(cluster)
            seed = max(
                sub,
                key=lambda nd: sum(
                    importance(d["e"])[0] + 1 for _, _, d in sub.edges(nd, data=True)
                ),
            )
            picked, frontier, seen = [], [seed], {seed}
            while frontier and len(picked) < budget:
                node = frontier.pop(0)
                for _, other, d in sorted(
                    sub.edges(node, data=True), key=lambda t: importance(t[2]["e"]), reverse=True
                ):
                    if d["e"] not in picked and len(picked) < budget:
                        picked.append(d["e"])
                    if other not in seen:
                        seen.add(other)
                        frontier.append(other)
            return picked

        chosen = grow(clusters[0], 16) if clusters else []
        if len(clusters) > 1 and full.subgraph(clusters[1]).number_of_edges() >= 3:
            chosen += grow(clusters[1], 6)
        g = nx.DiGraph()
        for e in chosen:
            g.add_edge(e["source"], e["target"], label=e["relation"], stated=e["stated"])
        comps = sorted(nx.weakly_connected_components(g), key=len, reverse=True)
        cols = len(comps)
        rows_n = 1
        pos = {}
        offset = 0.0
        for comp in comps:
            sub = g.subgraph(comp).to_undirected()
            root = max(sub, key=sub.degree)
            local = _radial_tree(sub, root, ring=3.4)
            xs = [p[0] for p in local.values()]
            shift = offset - min(xs)
            for node, (x, y) in local.items():
                pos[node] = (x + shift, y)
            offset = max(x + shift for x, _ in local.values()) + 5.0
        fig, ax = plt.subplots(figsize=(11 * cols + 4, 12 * rows_n), dpi=120)
        for u, v, d in g.edges(data=True):
            ax.annotate(
                "",
                xy=pos[v],
                xytext=pos[u],
                zorder=2,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "#c0392b" if d["stated"] else "#999",
                    "lw": 1.6,
                    "ls": "-" if d["stated"] else "--",
                    "shrinkA": 30,
                    "shrinkB": 30,
                },
            )
            mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
            ax.text(
                mx,
                my,
                d["label"].replace("_", " "),
                fontsize=9,
                color="#333",
                style="italic",
                ha="center",
                va="center",
                zorder=3,
                bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.9},
            )
        for node, (x, y) in pos.items():
            boxed(
                ax,
                x,
                y,
                _wrap(node, 22, 2),
                TYPE_COLOURS.get(types.get(node, "Other")),
                size=10,
                bold=types.get(node) == "Issue",
            )
        handles = [
            plt.Line2D([], [], marker="s", ls="", mfc="white", mec=c, mew=2, ms=11, label=t)
            for t, c in TYPE_COLOURS.items()
        ]
        ax.legend(
            handles=handles,
            loc="lower right",
            fontsize=10,
            title="box outline = type",
            frameon=True,
        )
        # Text boxes and arrows do not move the axis limits, so set them from the layout.
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        ax.set_xlim(min(xs) - 2.2, max(xs) + 2.2)
        ax.set_ylim(min(ys) - 1.6, max(ys) + 1.6)
        ax.axis("off")
        ax.set_title(
            "The knowledge graph behind the answer to\n"
            + _wrap(f"“{query}”", 90, 2)
            + f"\n{len(chosen)} most important facts from the {len(hit_ids)} retrieved chunks "
            "(red = stated by the authors, dashed grey = inferred)",
            fontsize=14,
            pad=14,
        )
        save(fig, "query_graph.png")
    return written
