"""Command line: ``lazarus balance | index | query | pods | serve``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from lazarus.config import Settings
from lazarus.ingestion import TEXT_SUFFIXES
from lazarus.llm import Budget, OpenRouterClient
from lazarus.observability import configure_logging
from lazarus.runpod import RunPodClient, cleanup_pods, mineru_pod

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


def cmd_index(settings: Settings, args: argparse.Namespace) -> None:
    from lazarus.embedding import Embedder
    from lazarus.indexer import Indexer

    files = collect(args.paths)
    if not files:
        sys.exit("nothing to index")
    needs_gpu = args.gpu and any(f.suffix.lower() == ".pdf" for f in files)
    if needs_gpu and not settings.runpod_key:
        sys.exit("--gpu needs RUNPOD_KEY")
    embedder = Embedder(settings.embedding_model)
    store = _store(settings, embedder)
    llm = None if args.no_llm else _llm(settings)
    pod = mineru_pod(RunPodClient(settings.runpod_key), settings) if needs_gpu else nullcontext()
    with pod as url:
        run_settings = dataclasses.replace(settings, mineru_api_url=url) if url else settings
        indexer = Indexer(run_settings, store, embedder, llm)
        for f in files:
            report = indexer.index(f, Path(settings.data_dir) / "parsed")
            print(json.dumps(dataclasses.asdict(report)))
    if llm:
        print(f"OpenRouter spend this run: ${llm.budget.spent_usd:.4f}")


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
    p = sub.add_parser("index", help="index PDFs, Markdown or text files and folders")
    p.add_argument("paths", nargs="+")
    p.add_argument("--gpu", action="store_true", help="parse PDFs on a temporary RunPod pod")
    p.add_argument("--no-llm", action="store_true", help="skip captioning and graph extraction")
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
        "index": cmd_index,
        "query": cmd_query,
        "pods": cmd_pods,
        "serve": cmd_serve,
    }
    commands[args.command](Settings.from_env(), args)


if __name__ == "__main__":
    main()
