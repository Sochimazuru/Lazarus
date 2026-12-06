# Lazarus

Lazarus is a multimodal retrieval-augmented generation (RAG) system that explains **why
machine-learning projects missed their targets**. It reads papers, reports and notes (text,
figures, tables and equations), builds a knowledge graph and a vector index in PostgreSQL,
and answers questions with evidence and `[DocID:Page]` citations.

```mermaid
flowchart LR
    A[PDF / Markdown / URL] --> B[MinerU parse<br/>local or RunPod GPU]
    B --> C[Figure captions<br/>VLM via OpenRouter]
    C --> D[Semantic chunking]
    D --> E[Embeddings<br/>Qwen3-Embedding-0.6B, local]
    D --> F[Entity + relation extraction<br/>LLM, cached]
    E --> G[(PostgreSQL<br/>pgvector + full text + graph)]
    F --> G
    Q[Question] --> R[Hybrid retrieval<br/>vector + keyword + graph, RRF]
    G --> R
    R --> S[Grounded answer<br/>citations checked]
    S --> T[Style pass] --> U[Answer + sources + confidence]
```

## How it works

| Stage | Module | Notes |
|---|---|---|
| Parse | `ingestion.py` | MinerU `content_list` from the `mineru` CLI or a `mineru-api` server; Markdown/text split into paragraphs |
| Figures | `ingestion.caption_figures` | VLM description of each extracted figure, capped per document |
| Chunk | `indexer.chunk_blocks` | Neighbouring paragraphs merge while their embeddings stay similar; headings start new chunks |
| Embed | `embedding.py` | One open model for chunking, indexing and queries; the database pins the model name and dimension |
| Graph | `extraction.py` | Typed entities and relations, each flagged *stated* by the authors or *inferred* |
| Store | `storage.py` | PostgreSQL: pgvector (HNSW, cosine), generated `tsvector`, entity and relation tables, jobs, LLM cache |
| Retrieve | `retrieval.py` | Weighted reciprocal rank fusion: vector 0.60, keyword 0.30, graph 0.15, k=10 (tuned with `lazarus eval`) |
| Answer | `answer.py` | Evidence-only prompt; citations not in the retrieved evidence are removed; heuristic confidence |
| Style | `humanize.py` | Rule-based British-English pass; numbers and citations are never changed |

## Cost guardrails

Every paid call is checked **before** it is sent:

| Service | Guard | Default (env var) |
|---|---|---|
| OpenRouter | Per-process spend cap, worst-case estimate from list price | $0.50 (`LAZARUS_MAX_SPEND_USD`) |
| OpenRouter | Refuse when account credit falls below a floor | $0.50 (`LAZARUS_MIN_CREDIT_USD`) |
| OpenRouter | Extraction results and figure captions cached in Postgres; re-indexing is free | always on |
| RunPod | Refuse to start unless balance covers the worst case plus a reserve | $1.00 reserve (`LAZARUS_RUNPOD_MIN_BALANCE_USD`) |
| RunPod | Price cap; an over-cap pod is deleted at once | $0.40/hr (`LAZARUS_RUNPOD_MAX_USD_PER_HR`) |
| RunPod | Time cap with an in-pod dead-man switch | 45 min (`LAZARUS_RUNPOD_MAX_MINUTES`) |
| RunPod | Pod always terminated and checked gone after use; `lazarus pods --cleanup` sweeps leftovers | always on |
| RunPod | A pod whose own log shows its service failed to start is dropped within a minute | always on |

When the OpenRouter budget runs out during indexing, graph extraction stops but chunks stay
searchable. Over-budget queries return HTTP 402. Check balances any time with `lazarus balance`.

## Setup (after cloning)

You need Python 3.10+, [uv](https://docs.astral.sh/uv/), Docker, and on Windows WSL 2
(Ubuntu). A fresh clone starts with an **empty index**: you build your own from papers you
choose. Keys are optional, and each one unlocks more:

| Key | What it adds | Without it |
|---|---|---|
| `LAZARUS_API_KEY` (any secret you pick) | the REST API and web UI | CLI only |
| `OPENROUTER_KEY` | answers, figure captions | `lazarus index --no-llm` and search still work; `query` needs it |
| `RUNPOD_KEY` | fast GPU parsing, embedding and graph extraction | everything runs on your CPU (slow for PDFs) |

```bash
git clone https://github.com/Sochimazuru/Lazarus && cd Lazarus
cp .env.example .env                  # fill in the keys you have
docker compose up -d db               # Postgres 17 + pgvector on localhost:5432, restarts itself
uv venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, ~200 MB
uv pip install -e ".[embed,viz,dev]"
lazarus balance                       # checks your OpenRouter and RunPod keys
```

**No Docker?** (e.g. a Windows build where Docker Desktop cannot run) Use a local
Postgres with pgvector instead; its data is an ordinary folder that survives restarts:

```bash
uv pip install -e ".[localdb]"
lazarus db start                      # prints the two lines to add to .env:
#   DATABASE_URL=postgresql://postgres:@/postgres?host=/home/you/.lazarus-pg
#   LAZARUS_PGDATA=/home/you/.lazarus-pg
```

With `LAZARUS_PGDATA` set, `index`, `extract`, `query`, `snapshot` and `serve` start the
database themselves when it is down. `lazarus db status | stop | backup` manage it; a
backup is a `pg_dump` file in `data/backups/` that `pg_restore` loads into any Postgres
with pgvector, including the Docker one.

Then build an index and use it:

```bash
lazarus fetch --limit 20                          # recent arXiv papers reporting failures
lazarus index --gpu data/papers                   # or: lazarus index --no-llm data/papers (free, CPU)
lazarus query "Why did <some method> fail to beat its baseline?"
lazarus serve                                     # then open http://localhost:8000/ui/
```

To index your own work instead, point `index` at a folder of PDFs, Markdown or text files
(an Obsidian vault works). Rough costs from our runs: about $0.011 of RunPod per paper with
`--gpu` (parse, embed, graph), plus about $0.0005 of OpenRouter per figure caption and
$0.002 per question. Install `.[parse]` to run MinerU locally without RunPod (needs a few
GB of model downloads; CPU parsing takes minutes per paper).

## Command line

```bash
lazarus fetch --limit 50                      # recent arXiv papers reporting failures (last 91 days)
lazarus index paper.md notes/                 # files or folders, e.g. an Obsidian vault
lazarus index --gpu --pods 2 data/papers      # parse, embed and extract on RunPod pods
lazarus index --no-llm papers/                # vectors and keyword search only, no spend
lazarus index --no-graph papers/              # captions now, knowledge graph later
lazarus extract --gpu --workers 64            # graph for every chunk still pending (resumable)
lazarus query "Why did SparseNet miss its ImageNet target?"
lazarus snapshot "Why did X fail?"            # PNGs: vector map, graph, query on the map
lazarus pods --cleanup                        # terminate any leftover lazarus- pods
lazarus serve --port 8000                     # REST API
```

`fetch` searches arXiv (cs.LG, cs.CL, cs.CV, cs.AI, stat.ML) for strong failure phrases
(negative results, failed reproductions, generalisation failures), ranks candidates by
failure signals in the title and abstract, and downloads the PDFs with a manifest.

With `--gpu`, the heavy steps run on temporary pods, each dropped after use:

1. **MinerU pod:** every new PDF is parsed through `mineru-api`'s task API; results are
   saved under `data/parsed/`, so a PDF is never parsed twice.
2. **vLLM pod:** serves the same embedding model (Qwen3-Embedding-0.6B) and an extraction
   model (Qwen3-4B-Instruct-2507). Chunks are embedded there, then the graph is extracted 64
   calls at a time. Extraction stops three minutes before the pod's time cap; whatever is
   left stays pending for `lazarus extract --gpu`. Queries are embedded locally with the
   same weights, so all vectors share one space.

Figure captions use OpenRouter (images only; tables are already text) and are cached.

## Pilot results (December 2026)

50 arXiv papers from 5 Sep – 2 Dec 2026 (1,248 pages), chosen by `lazarus fetch` from 341
candidates matching strong failure phrases:

| Step | Where | Time | Cost |
|---|---|---|---|
| Parse (MinerU 3.4.5) | RTX-class pod | 44 min | $0.12 |
| Embed + captions | vLLM pod + OpenRouter | ~25 min | $0.20 OpenRouter (tables included, since fixed) |
| Graph extraction | vLLM pods, Qwen3-4B | ~100 min | $0.36 |

Result: 5,901 chunks, 22,196 entities, 19,531 relations (85% marked as stated by the
authors). 1,742 chunks, mostly large tables, are still pending extraction. A query costs
about $0.002.

## Web UI and pictures of the index

`lazarus serve`, then open <http://localhost:8000/ui/> and enter the API key. The page:

- answers questions with citations and lists the evidence it used;
- plots every chunk on a **2-D map of the 1024-d embedding space** (UMAP, colour = paper),
  places the query on that map as a star and draws lines to the chunks it retrieved;
- shows the **knowledge graph**: entities shared by the most papers, or the entities and
  relations behind the last answer (solid = stated by the authors, dashed = inferred);
- uploads a PDF, Markdown file or URL into the index.

The same views as PNG files (no LLM call):

```bash
lazarus snapshot "Why did trajectory replay fail to improve GSM8K accuracy?"
# data/snapshots/vector_map.png, knowledge_graph.png, query_on_map.png, query_graph.png
```

Install the `viz` extra for these (`uv pip install -e ".[viz]"`).

## REST API

Every request needs `X-API-Key: $LAZARUS_API_KEY`. OpenAPI docs are served at `/docs`.

```bash
# Upload a file or a URL; indexing runs in the background
curl -H "X-API-Key: $KEY" -F file=@paper.pdf localhost:8000/upload
curl -H "X-API-Key: $KEY" -F url=https://arxiv.org/pdf/2511.01234 localhost:8000/upload
# -> {"job_id": "3f2a9c1b7e44", "status": "pending"}

curl -H "X-API-Key: $KEY" "localhost:8000/status?job_id=3f2a9c1b7e44"

curl -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"query": "Why did SparseNet miss its target?"}' localhost:8000/query
# -> {"answer": "... [9c1e04ab:3]", "confidence": 0.8, "sources": [...], ...}

curl -H "X-API-Key: $KEY" "localhost:8000/explore?topic=SparseNet"   # entities, edges, passages
curl -H "X-API-Key: $KEY" localhost:8000/metrics                     # per-route latency
curl -H "X-API-Key: $KEY" localhost:8000/viz/vectors                 # 2-D map of all chunks
curl -H "X-API-Key: $KEY" "localhost:8000/viz/graph?limit=60"        # graph nodes and edges
# POST /query with "map": true also returns the query's point on /viz/vectors
```

| Endpoint | Purpose |
|---|---|
| `POST /upload` | add a file or URL; indexing runs in the background |
| `GET /status` | index size, spend, and a job's progress (`?job_id=`) |
| `POST /query` | grounded answer, sources, confidence (`"map": true` adds the query's map point) |
| `GET /explore` | entities, edges and passages about a topic |
| `GET /viz/vectors` | every chunk on the 2-D map of the embedding space |
| `GET /viz/graph` | knowledge-graph nodes and edges (`?chunk_ids=` for one answer) |
| `GET /metrics` | per-route latency and error counts |
| `/ui/` | the browser front end (static; it calls the endpoints above with the key) |

## Using Lazarus from another machine

The API is plain HTTPS + JSON with one shared key, so anything that can make HTTP requests
can use it (curl, Python, a notebook, the web UI).

1. **Share a running instance.** `lazarus serve --host 0.0.0.0` and put it behind HTTPS,
   for example with a Cloudflare tunnel (`cloudflared tunnel --url http://localhost:8000`)
   or Tailscale. Others open `https://<host>/ui/` or call the API with the key. The host
   machine must stay on.
2. **Host it.** `docker compose up -d` on a small VPS (4 GB RAM or more for the embedding
   model), then restore this index with `pg_dump` / `pg_restore`, or rebuild it with
   `lazarus index`.
3. **Run your own copy on your own papers.** Clone the repo, fill in `.env`
   (`OPENROUTER_KEY`, `RUNPOD_KEY`, `LAZARUS_API_KEY`), and run
   `lazarus index --gpu path/to/your/papers`. Each person's files and spend stay in their
   own instance.

To add files to a shared instance, use `POST /upload` or the UI. PDFs uploaded that way
are parsed on the server's CPU unless the image is built with `WITH_MINERU=true`, so large
batches are better indexed with `lazarus index --gpu`. Every caller shares the server's
OpenRouter budget (`LAZARUS_MAX_SPEND_USD` per process); when it is used up, queries return
HTTP 402. Give each user their own instance or key if spend must be separated.

## Docker

```bash
docker compose up --build       # app on 127.0.0.1:8000, Postgres with a persistent volume
```

The app reads `.env`. Build with `--build-arg WITH_MINERU=true` to parse PDFs inside the
container.

## RAG-Anything script

`process_document.py` is RAG-Anything's example pipeline, adapted to write into
`/data/rag_storage` (shared with a LightRAG WebUI container) and to default to
`gpt-5.4-nano`. Install it with `uv pip install -e ".[raganything]"` and run
`python process_document.py paper.pdf --api-key ... --base-url ...`. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Development

```bash
pytest -q                       # embedded Postgres via pgserver; no network or API spend
ruff check . && ruff format --check .
```

Tests use fakes for OpenRouter, RunPod and MinerU, so they never spend credit. CI runs the
same checks against a `pgvector/pgvector` service container.

## Inspiration

The dual vector and knowledge-graph design follows ideas from
[LightRAG](https://github.com/HKUDS/LightRAG), and the multimodal handling follows
[RAG-Anything](https://github.com/HKUDS/RAG-Anything) (both MIT). Lazarus's own code is a
separate implementation. Parsing uses [MinerU](https://github.com/opendatalab/MinerU).

## Licence

[MIT](LICENSE)
