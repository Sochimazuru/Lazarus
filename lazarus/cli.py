"""Command line: ``lazarus balance | fetch | index | extract | query | pods | serve``."""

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
    EMBED_MODEL,
    EMBED_PORT,
    LLM_MODEL,
    RunPodClient,
    cleanup_pods,
    llm_pod,
    mineru_pod,
    port_url,
)

# Output budget for extraction on a pod: no per-token bill there, and dense chunks need more
# than 1500 tokens of JSON (shorter limits cut replies off mid-object).
POD_MAX_TOKENS = 3000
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
    from lazarus.embedding import Embedder, RemoteModel
    from lazarus.indexer import Indexer, extract_pending
    from lazarus.llm import OpenAICompatClient

    files = collect(args.paths)
    if not files:
        sys.exit("nothing to index")
    work_dir = Path(settings.data_dir) / "parsed"
    if args.gpu and not settings.runpod_key:
        sys.exit("--gpu needs RUNPOD_KEY")
    if args.gpu:
        # Parse every new PDF in one MinerU pod session; that pod is dropped before indexing.
        pending = [
            f
            for f in files
            if f.suffix.lower() == ".pdf" and ingestion.parse_cached(f, work_dir) is None
        ]
        if pending:
            with mineru_pod(RunPodClient(settings.runpod_key), settings) as url:
                failures = ingestion.parse_pdfs_remote(
                    pending, url, work_dir, settings.mineru_backend
                )
            print(f"parsed {len(pending) - len(failures)}/{len(pending)} PDFs on the GPU pod")
            for path, error in failures.items():
                print(f"  parse failed: {path.name}: {error}")

    llm = None if args.no_llm else _llm(settings)
    if not args.gpu:
        embedder = Embedder(settings.embedding_model)
        store = _store(settings, embedder)
        _index_files(Indexer(settings, store, embedder, llm, not args.no_graph), files, work_dir)
    else:
        # One vLLM pod serves the embedding model and the extraction LLM: embedding the
        # corpus on this CPU would take hours, on the pod minutes. Queries are still embedded
        # locally with the same model, so vectors share one space.
        if settings.embedding_model != EMBED_MODEL:
            sys.exit(f"--gpu embeds with {EMBED_MODEL}; the index uses {settings.embedding_model}")
        deadline = _pod_deadline(settings)
        with llm_pod(RunPodClient(settings.runpod_key), settings) as url:
            embedder = Embedder(EMBED_MODEL, RemoteModel(port_url(url, EMBED_PORT), EMBED_MODEL))
            store = _store(settings, embedder)
            _index_files(Indexer(settings, store, embedder, llm, extract=False), files, work_dir)
            if not (args.no_llm or args.no_graph):
                report = extract_pending(
                    store,
                    OpenAICompatClient(url),
                    LLM_MODEL,
                    workers=64,
                    deadline=deadline,
                    max_tokens=POD_MAX_TOKENS,
                )
                print(json.dumps(dataclasses.asdict(report)))
        print(json.dumps(store.stats(), default=str))
    if llm:
        print(f"OpenRouter spend this run: ${llm.budget.spent_usd:.4f}")


def _pod_deadline(settings: Settings) -> float:
    """Stop pod work 3 minutes before the pod's dead-man switch removes it."""
    return time.monotonic() + (settings.runpod_max_minutes - 3) * 60


def _index_files(indexer, files: list[Path], work_dir: Path) -> None:
    for f in files:
        try:
            report = indexer.index(f, work_dir)
        except Exception as exc:  # one bad file must not stop a large batch
            print(json.dumps({"file": str(f), "error": f"{type(exc).__name__}: {exc}"}))
            continue
        print(json.dumps(dataclasses.asdict(report)))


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
        deadline = _pod_deadline(settings)
        with llm_pod(RunPodClient(settings.runpod_key), settings) as url:
            report = extract_pending(
                store,
                OpenAICompatClient(url),
                LLM_MODEL,
                args.workers,
                args.limit,
                deadline=deadline,
                max_tokens=POD_MAX_TOKENS,
            )
    else:
        llm = _llm(settings)
        if llm is None:
            sys.exit("OPENROUTER_KEY is not set")
        report = extract_pending(store, llm, settings.llm_model, args.workers, args.limit)
        print(f"OpenRouter spend this run: ${llm.budget.spent_usd:.4f}")
    print(json.dumps(dataclasses.asdict(report)))
    print(json.dumps(store.stats(), default=str))


def cmd_query(settings: Settings, args: argparse.Namespace) -> None:
    from lazarus.answer import compose_answer
    from lazarus.embedding import Embedder
    from lazarus.humanize import humanize
    from lazarus.retrieval import retrieve

    llm = _llm(settings)
    if llm is None:
        sys.exit("OPENROUTER_KEY is not set")
    embedder = Embedder(settings.embedding_model)
    result = retrieve(_store(settings, embedder), embedder, args.text, args.k)
    answer = compose_answer(result, llm, settings.answer_model)
    print(humanize(answer.text))
    print(f"\nconfidence {answer.confidence}  spend ${llm.budget.spent_usd:.5f}")
    for s in answer.sources:
        if s["cited"]:
            print(f"  {s['citation']} {s['modality']}: {s['snippet'][:120]}")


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
    p = sub.add_parser("extract", help="build the knowledge graph for chunks that lack it")
    p.add_argument("--gpu", action="store_true", help=f"run {LLM_MODEL} on a temporary pod")
    p.add_argument("--workers", type=int, default=1, help="parallel LLM calls (64 for --gpu)")
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--redo-empty",
        action="store_true",
        help="first re-queue chunks whose extraction produced no relations",
    )
    p = sub.add_parser("query", help="ask why a project failed")
    p.add_argument("text")
    p.add_argument("-k", type=int, default=8)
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
        "pods": cmd_pods,
        "serve": cmd_serve,
    }
    commands[args.command](Settings.from_env(), args)


if __name__ == "__main__":
    main()
