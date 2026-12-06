"""Command line: ``lazarus <command>``; see ``lazarus --help`` for the list."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from lazarus import ingestion
from lazarus.config import Settings
from lazarus.ingestion import TEXT_SUFFIXES
from lazarus.llm import Budget, OpenRouterClient
from lazarus.observability import configure_logging
from lazarus.runpod import (
    EMBED_DIM,
    EMBED_MODEL,
    EMBED_PORT,
    LLM_MODEL,
    NoCapacityError,
    RunPodClient,
    cleanup_pods,
    llm_pod,
    mineru_pod,
    port_url,
)

# Output budget for extraction on a pod: no per-token bill there, and dense chunks need more
# than 1500 tokens of JSON. With the schema caps a reply cannot exceed ~2800 tokens.
POD_MAX_TOKENS = 3500
# Parallel extraction calls on a pod. More makes each reply slower, and RunPod's proxy
# cuts any request after ~100 s (HTTP 524).
POD_WORKERS = 32
CAPACITY_WAIT_S = 120  # pause before retrying when RunPod has no free GPUs
NEEDS_DB = {"index", "extract", "query", "snapshot", "serve", "eval"}
SKIP_DIRS = {".obsidian", ".git", ".trash", "node_modules"}


def collect(paths: list[str]) -> list[Path]:
    """Files to index; folders (e.g. an Obsidian vault) are walked recursively."""
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        candidates = [p] if p.is_file() else sorted(p.rglob("*"))
        out += [
            f
            for f in candidates
            if f.is_file()
            and f.suffix.lower() in TEXT_SUFFIXES | {".pdf"}
            and not SKIP_DIRS.intersection(f.parts)
        ]
    return out


def _llm(settings: Settings) -> OpenRouterClient | None:
    if not settings.openrouter_key:
        return None
    return OpenRouterClient(
        settings.openrouter_key, Budget(settings.max_spend_usd), settings.min_credit_usd
    )


def _store(settings: Settings, embedder):
    from lazarus.storage import Store

    return Store(settings.database_url, embedder.model_name, embedder.dim)


def cmd_balance(settings: Settings, args: argparse.Namespace) -> None:
    report: dict = {}
    if settings.openrouter_key:
        report["openrouter_remaining_usd"] = round(_llm(settings).remaining_credit(), 4)
    if settings.runpod_key:
        rp = RunPodClient(settings.runpod_key)
        report["runpod_balance_usd"] = round(rp.balance(), 4)
        report["runpod_pods"] = [
            {
                "id": p["id"],
                "name": p.get("name"),
                "status": p.get("desiredStatus"),
                "cost_per_hr": p.get("costPerHr"),
            }
            for p in rp.list_pods()
        ]
    print(json.dumps(report, indent=2))


def cmd_fetch(settings: Settings, args: argparse.Namespace) -> None:
    from lazarus import sources

    until = date.fromisoformat(args.until) if args.until else date.today()
    since = date.fromisoformat(args.since) if args.since else until - timedelta(days=91)
    papers = sources.search(since, until, max_candidates=args.candidates)
    chosen = [p for p in papers if p.score >= args.min_score][: args.limit]
    print(f"{len(papers)} candidates {since}..{until}, downloading {len(chosen)}")
    paths = sources.download(chosen, Path(args.out))
    print(f"{len(paths)} PDFs in {args.out}")


def cmd_index(settings: Settings, args: argparse.Namespace) -> None:
    from lazarus.embedding import Embedder
    from lazarus.indexer import Indexer

    files = collect(args.paths)
    if not files:
        sys.exit("nothing to index")
    work_dir = Path(settings.data_dir) / "parsed"
    llm = None if args.no_llm else _llm(settings)
    if args.gpu:
        if not settings.runpod_key:
            sys.exit("--gpu needs RUNPOD_KEY")
        _index_on_pods(settings, args, files, work_dir, llm)
    else:
        embedder = Embedder(settings.embedding_model)
        store = _store(settings, embedder)
        _index_files(Indexer(settings, store, embedder, llm, not args.no_graph), files, work_dir)
    try:  # bibliographic details for citations; harmless if offline
        from lazarus.storage import Store

        print("paper details:", json.dumps(enrich_papers(Store.existing(settings.database_url))))
    except Exception as exc:  # never fail an index run over metadata
        print(f"paper details skipped: {exc}")
    if llm:
        print(f"OpenRouter spend this run: ${llm.budget.spent_usd:.4f}")


def _index_on_pods(settings, args, files, work_dir, llm) -> None:
    """Parse on MinerU pods, caption locally, then embed and extract on vLLM pods.

    Each step runs in rounds of pods, each stopping before its time cap, until nothing is
    left or ``--rounds`` is used up. Papers already in the index are never redone.
    """
    from lazarus.embedding import Embedder, RemoteModel
    from lazarus.indexer import Indexer, extract_pending
    from lazarus.llm import OpenAICompatClient
    from lazarus.storage import Store

    if settings.embedding_model != EMBED_MODEL:
        sys.exit(f"--gpu embeds with {EMBED_MODEL}; the index uses {settings.embedding_model}")
    client = RunPodClient(settings.runpod_key)
    store = Store(settings.database_url, EMBED_MODEL, EMBED_DIM)
    todo = [f for f in files if not store.has_document(ingestion.doc_id_for(f))]
    print(f"{len(files) - len(todo)} of {len(files)} files already indexed", flush=True)

    _parse_on_pods(client, settings, todo, work_dir, args.pods, args.rounds)

    if llm and settings.caption_figures:  # cached now, so indexing on the pod costs nothing
        _precaption(settings, store, llm, todo, work_dir)

    extract = not (args.no_llm or args.no_graph)
    for round_no in range(1, args.rounds + 1):
        todo = [
            f
            for f in todo
            if not store.has_document(ingestion.doc_id_for(f)) and _parsed(f, work_dir)
        ]
        pending = store.count_pending_graph() if extract else 0
        if not todo and not pending:
            break
        print(f"vLLM round {round_no}: {len(todo)} files to index, {pending} chunks to extract")
        deadline = _pod_deadline(settings)
        try:
            with llm_pod(client, settings) as url:
                embedder = Embedder(
                    EMBED_MODEL, RemoteModel(port_url(url, EMBED_PORT), EMBED_MODEL)
                )
                indexer = Indexer(settings, store, embedder, llm, extract=False)
                _index_files(indexer, todo, work_dir, deadline)
                if extract and time.monotonic() < deadline:
                    report = extract_pending(
                        store,
                        OpenAICompatClient(url),
                        LLM_MODEL,
                        workers=POD_WORKERS,
                        deadline=deadline,
                        max_tokens=POD_MAX_TOKENS,
                    )
                    print(json.dumps(dataclasses.asdict(report)), flush=True)
        except NoCapacityError as exc:  # nothing was created; try again next round
            print(f"no vLLM pod this round: {str(exc)[:160]}", flush=True)
            time.sleep(CAPACITY_WAIT_S)
    print(json.dumps(store.stats(), default=str))


def _parsed(path: Path, work_dir: Path) -> bool:
    return path.suffix.lower() != ".pdf" or ingestion.parse_cached(path, work_dir) is not None


def _parse_on_pods(client, settings, files, work_dir, pods: int, rounds: int) -> None:
    """Parse unparsed PDFs on ``pods`` MinerU pods at once, in rounds."""
    from concurrent.futures import ThreadPoolExecutor

    def one_pod(batch: list[Path]) -> dict[Path, str]:
        deadline = _pod_deadline(settings)
        try:
            with mineru_pod(client, settings) as url:
                return ingestion.parse_pdfs_remote(
                    batch, url, work_dir, settings.mineru_backend, deadline=deadline
                )
        except NoCapacityError as exc:  # nothing was created; the batch waits a round
            print(f"  no pod this round: {str(exc)[:160]}", flush=True)
            return {}

    for round_no in range(1, rounds + 1):
        pending = [f for f in files if not _parsed(f, work_dir)]
        if not pending:
            return
        n = min(pods, len(pending))
        print(f"MinerU round {round_no}: {len(pending)} PDFs on {n} pod(s)", flush=True)
        try:
            with ThreadPoolExecutor(n) as pool:
                results = list(pool.map(one_pod, [pending[i::n] for i in range(n)]))
        except KeyboardInterrupt:  # pods in worker threads: sweep them before leaving
            print("interrupted; terminated:", cleanup_pods(client) or "none")
            raise
        for failures in results:
            for path, error in failures.items():
                print(f"  parse failed: {path.name}: {error[:200]}", flush=True)
        if len([f for f in files if not _parsed(f, work_dir)]) == len(pending):
            time.sleep(CAPACITY_WAIT_S)  # no progress (e.g. no GPUs free): wait, then retry


def _precaption(settings, store, llm, files: list[Path], work_dir: Path) -> None:
    from lazarus.indexer import Indexer

    parser = Indexer(settings, store, None, llm)
    done = 0
    for f in files:
        if not _parsed(f, work_dir):
            continue
        doc = parser.parse(f, work_dir)
        done += ingestion.caption_figures(
            doc, llm, settings.vision_model, settings.max_figures_per_doc, cache=store
        )
    print(f"figure captions ready: {done} (OpenRouter ${llm.budget.spent_usd:.4f} so far)")


def _pod_deadline(settings: Settings) -> float:
    """Stop pod work 3 minutes before the pod's dead-man switch removes it."""
    return time.monotonic() + (settings.runpod_max_minutes - 3) * 60


def _index_files(indexer, files: list[Path], work_dir: Path, deadline: float | None = None):
    for f in files:
        if deadline is not None and time.monotonic() > deadline:
            print("pod deadline reached; remaining files wait for the next round")
            return
        try:
            report = indexer.index(f, work_dir)
        except Exception as exc:  # one bad file must not stop a large batch
            print(json.dumps({"file": str(f), "error": f"{type(exc).__name__}: {exc}"}))
            continue
        print(json.dumps(dataclasses.asdict(report)), flush=True)


def cmd_extract(settings: Settings, args: argparse.Namespace) -> None:
    """Graph extraction for chunks indexed without it, via OpenRouter or a vLLM pod."""
    from lazarus.indexer import extract_pending
    from lazarus.llm import OpenAICompatClient
    from lazarus.storage import Store

    store = Store.existing(settings.database_url)  # no embedding model needed here
    if args.redo_empty:
        print(f"re-queued {store.reset_empty_graphs()} chunks that had no relations")
    pending = len(store.pending_graph_chunks(limit=args.limit))
    print(f"{pending} chunks waiting for graph extraction")
    if not pending:
        return
    if args.gpu:
        if not settings.runpod_key:
            sys.exit("--gpu needs RUNPOD_KEY")
        client = RunPodClient(settings.runpod_key)
        for round_no in range(1, args.rounds + 1):  # one pod per round, each before its cap
            left = store.count_pending_graph()
            if not left:
                break
            print(f"extraction round {round_no}: {left} chunks", flush=True)
            deadline = _pod_deadline(settings)
            try:
                with llm_pod(client, settings) as url:
                    report = extract_pending(
                        store,
                        OpenAICompatClient(url),
                        LLM_MODEL,
                        args.workers,
                        args.limit,
                        deadline=deadline,
                        max_tokens=POD_MAX_TOKENS,
                    )
            except NoCapacityError as exc:
                print(f"no vLLM pod this round: {str(exc)[:160]}", flush=True)
                time.sleep(CAPACITY_WAIT_S)
                continue
            print(json.dumps(dataclasses.asdict(report)), flush=True)
            if args.limit or report.chunks == report.failed:  # done, or no progress
                break
    else:
        llm = _llm(settings)
        if llm is None:
            sys.exit("OPENROUTER_KEY is not set")
        report = extract_pending(store, llm, settings.llm_model, args.workers, args.limit)
        print(f"OpenRouter spend this run: ${llm.budget.spent_usd:.4f}")
    print(json.dumps(dataclasses.asdict(report)))
    print(json.dumps(store.stats(), default=str))


def cmd_query(settings: Settings, args: argparse.Namespace) -> None:
    from lazarus.answer import compose_answer, with_papers
    from lazarus.embedding import Embedder
    from lazarus.humanize import humanize
    from lazarus.retrieval import retrieve

    llm = _llm(settings)
    if llm is None:
        sys.exit("OPENROUTER_KEY is not set")
    embedder = Embedder(settings.embedding_model)
    store = _store(settings, embedder)
    result = retrieve(store, embedder, args.text, args.k)
    answer = compose_answer(result, llm, settings.answer_model)
    print(humanize(answer.text))
    print(f"\nconfidence {answer.confidence}  spend ${llm.budget.spent_usd:.5f}\n\nSources:")
    meta = store.documents_meta({s["doc_id"] for s in answer.sources})
    for s in with_papers(answer.sources, meta):
        if s["cited"]:
            paper = s["paper"]
            who = f"{paper['label']}. " if paper.get("label") else ""
            link = f" {paper['url']}" if paper.get("url") else ""
            print(f"  {s['citation']} {who}{paper.get('title', '')}, p. {s['page']}.{link}")


def cmd_snapshot(settings: Settings, args: argparse.Namespace) -> None:
    """PNG snapshots of the vector map and knowledge graph, and where a query lands."""
    from lazarus.embedding import Embedder
    from lazarus.retrieval import retrieve
    from lazarus.viz import render_snapshots, vector_map

    embedder = Embedder(settings.embedding_model)
    store = _store(settings, embedder)
    vmap = vector_map(store, Path(settings.data_dir) / "viz")
    titles = dict(store.conn.execute("SELECT id, title FROM documents").fetchall())
    result = retrieve(store, embedder, args.query, args.k) if args.query else None
    # Without an answer there are no citations; chunks found by meaning stand in for them.
    focus = [e.chunk.id for e in result.evidence if "vector" in e.methods] if result else None
    paths = render_snapshots(
        store,
        vmap,
        Path(args.out),
        query=args.query,
        query_vector=result.query_vector if result else None,
        hit_ids=[e.chunk.id for e in result.evidence] if result else None,
        cited_ids=focus,
        titles=titles,
    )
    for p in paths:
        print(p)


def cmd_eval(settings: Settings, args: argparse.Namespace) -> None:
    """Retrieval and answer-quality metrics on a generated test set (see evaluation.py)."""
    from lazarus import evaluation
    from lazarus.embedding import Embedder

    llm = _llm(settings)
    if llm is None:
        sys.exit("OPENROUTER_KEY is not set (needed to write test questions and grade answers)")
    out = Path(settings.data_dir) / "eval"
    embedder = Embedder(settings.embedding_model)
    store = _store(settings, embedder)
    cases = evaluation.build_testset(
        store, llm, settings.llm_model, args.questions, out / "testset.jsonl"
    )
    print(
        f"test set: {sum(c.answerable for c in cases)} answerable, "
        f"{sum(not c.answerable for c in cases)} unanswerable",
        flush=True,
    )
    retrieval = evaluation.evaluate_retrieval(store, embedder, cases)
    print(json.dumps({k: v for k, v in retrieval.items()}, indent=2), flush=True)
    generation = None
    if args.answers:
        generation = evaluation.evaluate_generation(
            store, embedder, cases, llm, settings.answer_model, args.answers
        )
    stats = store.stats()
    meta = {
        "documents": stats["documents"],
        "chunks": stats["chunks"],
        "relations": stats["relations"],
        "answerable": sum(c.answerable for c in cases),
        "unanswerable": sum(not c.answerable for c in cases),
    }
    (out / "report.json").write_text(
        json.dumps({"meta": meta, "retrieval": retrieval, "generation": generation}, indent=2)
    )
    report = evaluation.markdown_report(retrieval, generation, meta)
    (out / "report.md").write_text(report)
    print(report)
    print(f"OpenRouter spend this run: ${llm.budget.spent_usd:.4f}")


def cmd_enrich(settings: Settings, args: argparse.Namespace) -> None:
    """Fill in title, authors, date and link for papers, from the arXiv API."""
    from lazarus.storage import Store

    store = Store.existing(settings.database_url)
    print(json.dumps(enrich_papers(store, dict(a.split("=", 1) for a in args.arxiv or []))))


def enrich_papers(store, overrides: dict[str, str] | None = None) -> dict:
    """Look up arXiv metadata for documents without authors. ``overrides`` maps a doc id
    (or its first 8 characters) to an arXiv id for files not named after their arXiv id."""
    from lazarus import sources

    overrides = overrides or {}
    wanted: dict[str, str] = {}
    for doc_id, source in store.documents_missing_meta():
        arxiv = (
            overrides.get(doc_id) or overrides.get(doc_id[:8]) or sources.arxiv_id_from_path(source)
        )
        if arxiv:
            wanted[doc_id] = arxiv
    found = sources.fetch_metadata(sorted(set(wanted.values()))) if wanted else {}
    updated = 0
    for doc_id, arxiv in wanted.items():
        paper = found.get(arxiv)
        if paper:
            url = f"https://arxiv.org/abs/{arxiv}"
            store.set_document_meta(doc_id, paper.title, paper.authors, url, paper.published)
            updated += 1
    return {"looked_up": len(wanted), "updated": updated}


def cmd_db(settings: Settings, args: argparse.Namespace) -> None:
    """Manage the local database (no Docker): start, stop, status, backup."""
    from lazarus import localdb

    pgdata = Path(args.pgdata or settings.local_pgdata or "~/.lazarus-pg").expanduser()
    dsn = settings.database_url or localdb.dsn_for(pgdata)
    if args.action == "start":
        uri = localdb.start(pgdata)
        print(f"running: {uri}")
        if not settings.database_url:
            print(f"add to .env:\n  DATABASE_URL={uri}\n  LAZARUS_PGDATA={pgdata}")
    elif args.action == "stop":
        localdb.stop(pgdata)
        print("stopped")
    elif args.action == "status":
        if not localdb.is_running(dsn):
            sys.exit(f"not running ({dsn}); start it with `lazarus db start`")
        from lazarus.storage import Store

        print(json.dumps(Store.existing(dsn).stats(), default=str, indent=2))
    elif args.action == "backup":
        print(localdb.backup(dsn, Path(settings.data_dir) / "backups"))
    elif args.action == "audit":  # check stored graph edges against their source text
        from lazarus.storage import Store

        print(json.dumps(Store.existing(dsn).audit_graph()))


def cmd_pods(settings: Settings, args: argparse.Namespace) -> None:
    client = RunPodClient(settings.runpod_key)
    if args.cleanup:
        print("terminated:", cleanup_pods(client) or "none")
    else:
        print(json.dumps(client.list_pods(), indent=2))


def cmd_serve(settings: Settings, args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("lazarus.api:create_app", factory=True, host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lazarus")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("balance", help="OpenRouter credit, RunPod balance and running pods")
    p = sub.add_parser("fetch", help="download recent arXiv papers that report failures")
    p.add_argument("--since", help="YYYY-MM-DD (default: 91 days before --until)")
    p.add_argument("--until", help="YYYY-MM-DD (default: today)")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--min-score", type=int, default=1)
    p.add_argument("--candidates", type=int, default=1000)
    p.add_argument("--out", default="data/papers")
    p = sub.add_parser("index", help="index PDFs, Markdown or text files and folders")
    p.add_argument("paths", nargs="+")
    p.add_argument(
        "--gpu",
        action="store_true",
        help="parse, embed and extract on temporary RunPod pods (each dropped after use)",
    )
    p.add_argument("--no-llm", action="store_true", help="skip captioning and graph extraction")
    p.add_argument(
        "--no-graph", action="store_true", help="caption figures but leave the graph to `extract`"
    )
    p.add_argument("--pods", type=int, default=1, help="MinerU pods to run at once (--gpu)")
    p.add_argument("--rounds", type=int, default=8, help="max pod rounds per step (--gpu)")
    p = sub.add_parser("extract", help="build the knowledge graph for chunks that lack it")
    p.add_argument("--gpu", action="store_true", help=f"run {LLM_MODEL} on a temporary pod")
    p.add_argument("--workers", type=int, default=1, help="parallel LLM calls (32 for --gpu)")
    p.add_argument("--limit", type=int)
    p.add_argument("--rounds", type=int, default=6, help="max pods one after another (--gpu)")
    p.add_argument(
        "--redo-empty",
        action="store_true",
        help="first re-queue chunks whose extraction produced no relations",
    )
    p = sub.add_parser("query", help="ask why a project failed")
    p.add_argument("text")
    p.add_argument("-k", type=int, default=8)
    p = sub.add_parser("snapshot", help="PNGs of the vector map, the graph and a query on them")
    p.add_argument("query", nargs="?", help="also show where this query lands (no LLM call)")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--out", default="data/snapshots")
    p = sub.add_parser("enrich", help="add paper titles, authors and links from arXiv")
    p.add_argument("--arxiv", nargs="*", help="DOCID=ARXIVID for files not named by arXiv id")
    p = sub.add_parser("eval", help="retrieval and answer metrics on a generated test set")
    p.add_argument("--questions", type=int, default=100, help="answerable test questions")
    p.add_argument(
        "--answers", type=int, default=40, help="questions to answer and grade (0: none)"
    )
    p = sub.add_parser("db", help="the local database: start, stop, status, backup, audit")
    p.add_argument("action", choices=["start", "stop", "status", "backup", "audit"])
    p.add_argument("--pgdata", help="data directory (default: LAZARUS_PGDATA or ~/.lazarus-pg)")
    p = sub.add_parser("pods", help="list RunPod pods")
    p.add_argument("--cleanup", action="store_true", help="terminate all lazarus- pods")
    p = sub.add_parser("serve", help="run the REST API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    configure_logging()
    commands = {
        "balance": cmd_balance,
        "fetch": cmd_fetch,
        "index": cmd_index,
        "extract": cmd_extract,
        "query": cmd_query,
        "snapshot": cmd_snapshot,
        "db": cmd_db,
        "eval": cmd_eval,
        "enrich": cmd_enrich,
        "pods": cmd_pods,
        "serve": cmd_serve,
    }
    settings = Settings.from_env()
    if args.command in NEEDS_DB and settings.local_pgdata:
        from lazarus.localdb import ensure_running

        ensure_running(settings.database_url, settings.local_pgdata)
    commands[args.command](settings, args)


if __name__ == "__main__":
    main()
