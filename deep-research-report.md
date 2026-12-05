# Lazarus: Research-Grade Multimodal RAG for ML Failures

This document outlines a detailed design and implementation plan for **Lazarus**, an open-source, research-focused Retrieval-Augmented-Generation (RAG) system that identifies *why* machine-learning projects or experiments failed to meet targets.  Lazarus will analyze recent (last ~3 months of 2026) ML publications, extracting reported limits, negative results, and failure modes.  It will ingest multimodal content (text and figures), index structured knowledge and embeddings, and answer queries with evidence-grounded explanations. 

## Legal & Architectural Lineage

Lazarus draws high-level inspiration from existing frameworks but must establish its **own identity and codebase**.  Two influential projects are [LightRAG](https://github.com/HKUDS/LightRAG) and [RAG-Anything](https://github.com/HKUDS/RAG-Anything), both MIT-licensed.  Under the MIT license, one *may* reuse ideas and even code **provided** all original copyright notices and license text are retained. In practice, Lazarus should **reimplement** functionality in its own style rather than copy code verbatim.  For example, LightRAG’s “dual-layer” approach (combining vectors and a knowledge graph) can inspire Lazarus’s architecture, but all classes/functions should be written from scratch with new names.  Likewise, RAG-Anything’s multimodal dual-graph strategy guides our design, but Lazarus’s modules and patterns should be defined independently.  We will of course include an MIT LICENSE file and, if any code is reused, preserve the original headers, but the aim is a **clean, original codebase** that cites these projects for context in documentation rather than appearing as a superficial fork.

## Corpus Sources and Inclusion Criteria

**Time window:** Lazarus will target documents published in the last 3 months of 2026 (≈Sept–Dec 2026).  Achievable sources include arXiv preprints, conference workshops (e.g. NeurIPS, ICML, ICLR late-2026), journal issues, and technical blogs from that period. Key source categories are:

- **Reproducibility/Negative Results Tracks:** For example, NeurIPS’s 2026 Machine Learning Reproducibility Challenge invites papers re-testing and auditing results.  The MLRC blog highlights works that “re-examine central claims [and] establish which results replicate”. These papers explicitly discuss failures to reproduce or limitations, making them prime Lazarus inputs.

- **Negative-Result Publications:** Look for workshops or tracks on *“Reproducibility and Negative Results”* (e.g. the EASE conference 2026 track). Their call for submissions typically requires *genuine* failures (“lack of effect, not lack of power”).  We include papers whose **conclusion** is a negative result or marked underperformance (e.g. “we could not reach the target accuracy”).  

- **Benchmark Reports and Ablation Studies:** Studies highlighting benchmarks not met, contest results, or open challenges.  For example, any “this approach failed on X dataset” or “gradient issues” are included.

- **Error/Failure Analyses:** Papers explicitly analyzing failure modes (e.g. “failure mode analysis”, “why our model fails on Y”). Also consider survey or meta-papers on common pitfalls. 

- **Supplementary Material/Errata:** Technical reports (arXiv/tech reports) documenting unsuccessful experiments, and any published *errata* noting previously reported results were incorrect. 

Inclusion criteria demand **clear evidence of a shortfall or failure**.  Casual mentions (e.g. “our method didn’t beat SOTA”) may be included if accompanied by analysis.  Crucially, Lazarus should *not* infer failure without evidence; we only ingest where authors report limits or perform thorough analysis.  To quote community guidelines: “A negative result … should be a result of a lack of effect, not lack of methodological rigor”.  Thus Lazarus will ignore flawed experiments due to poor design, focusing on genuine learning limits cited by authors.

## Metadata Schema

For each ingested document, Lazarus will extract structured metadata capturing performance limits and context. The schema will include fields like:

- **Project/Model**: Name of the model/experiment.
- **Task/Dataset**: What problem or dataset was targeted.
- **Metrics**: Performance metrics (e.g. accuracy, F1) and target vs observed values.
- **Baseline/SOTA**: The expected or state-of-the-art value for comparison.
- **Hardware/Compute**: Any mention of hardware, GPU hours, budgets.
- **Training/Eval Config**: Key hyperparameters, data splits, etc.
- **Failure Mode**: Categorical tags (e.g. “overfitting”, “data quality”, “optimization issue”).
- **Stated Cause**: Author’s own explanation of the failure (if given).
- **Evidence**: Page or figure references where results or analyses appear.
- **Date & Source**: Publication date, DOI/URL.
- **Confidence**: An optional confidence/confound note for inferred content.

Lazarus will **distinguish explicitly-author stated causes from inferred guesses**. Only label a “cause” if the source text clearly states it. Any LLM-inferred causality will be marked as such (e.g. appended as *“inferred”* or low-confidence) and not blindly presented as fact. As a reminder, *correlation is not causation*: Lazarus will avoid asserting cause-effect unless the document itself does. 

## Document Ingestion Pipeline

1. **Parser**: Use [MinerU](https://github.com/opendatalab/MinerU) for all PDFs and image content. MinerU is designed for agentic workflows and can accurately extract text, tables, and images with coordinates.  Lazarus’s pipeline will automate `mineru parse document.pdf --json` to get structured text output and extracted images/figures.

2. **Image Processing**: Detected figures/charts/images will be rendered (via MinerU’s built-in screenshot or an image cropping tool) and fed to a Vision-Language Model (VLM) for analysis. The VLM (e.g. OpenAI’s GPT-4o Vision, or a local VLM like LLaVA or Qwen-VL on RunPod) will produce a textual description, extract any visible text in figures (OCR if needed), and identify visual entities. 

3. **Text Processing**: The raw text from MinerU will be chunked intelligently (e.g. by sections or paragraphs) using a size/overlap strategy tuned for Lazarus’s use case. We will preserve MinerU’s hierarchical locators (`doc:<id>/tier:standard/page:x/block:y`) as provenance.

4. **Entity & Relation Extraction**: For each text chunk (and separately for each figure’s descriptive text), Lazarus will prompt an LLM (via OpenAI or local model) to **extract entities and typed relationships**. For example, from a sentence like “Our model achieved 75% accuracy (vs target 90%) on Dataset Z.”, extract entities (“Model X”, “Dataset Z”, “Accuracy 75%”, “Target 90%”) and relations (“Model X –achieved– 75% accuracy on Dataset Z”, “Target not met”). For images, the VLM’s description becomes input for extraction similarly.

5. **Vector Embeddings**: Independently, the textual content (chunks and figure captions) will be embedded using a dedicated embedding model to produce fixed-length vectors for semantic search. Note: **We do not use the LLM’s analysis prompt results as embeddings**. The embedding model (e.g. OpenAI’s `text-embedding-3` via API, or a self-hosted open model) will encode each chunk/caption into a numeric vector. For images, we may embed the image caption or use a multi-modal embedding (like CLIP or Gemini-VL) if available.

These steps yield two parallel representations for each document unit: (a) a set of extracted entities/relations (forming graph triples), and (b) a vector embedding.

## Indexing: Knowledge Graphs and Vector Store

Lazarus will maintain **dual data stores** inspired by LightRAG and RAG-Anything:

- **Text Knowledge Graph (KG)**: A graph of entities and relations extracted from textual chunks (and captions). Nodes might include models, datasets, results, etc., and edges capture semantic relations (“achieves”, “compares to”, “reports”, etc.). The KG schema will be modest (entity types like *Model*, *Dataset*, *Metric*, *Value*, *Issue* with edge types *achieved*, *target*, *cause*, etc.). For a lightweight initial approach, an in-memory or embedded graph (e.g. [NetworkX](https://networkx.github.io/) or a local SQLite schema of nodes/edges) can be used. For scale, Lazarus could support Neo4j or JanusGraph with persistence. 

- **Image Knowledge Graph**: Similarly, entities and relations extracted from figures/images form a **multimodal KG**. For example, if a chart shows “Accuracy vs Epoch”, the analysis might yield an “accuracy curve” entity. We connect image-derived entities via “belongs_to” relations to text entities as RAG-Anything does. Initially, Lazarus might merge image KG nodes into the main KG (with a modality flag) or keep a separate graph and link by matching names/entities. 

- **Vector Index**: All text chunks (and figure caption texts) have embeddings stored in a vector database. If feasible, separate indexes for text and images could be built (e.g. Qdrant or Faiss), but they can also be unified if using a single embedding space (some embeddings handle text+image together). We will start with a single vector index (e.g. Qdrant via Docker, or Chroma) and tag each vector with metadata linking to its source KG node or document ID.

**Graph Fusion**: Lazarus will align the text and image graphs by entity names (as RAG-Anything does), effectively creating one combined KG. For instance, if text and a figure both mention *Model X*, these nodes merge. This fused graph plus the unified vector store form the retrieval index. 

**Design choice**: It is important *not* to naively mix graphs/vectors without schema. Lazarus will preserve separate identity of text vs image facts, then merge on overlap (entity names/types). Querying will allow retrieval via either modality. 

## Models: Embedding and LLM/VLM Choices

- **Embedding Models:** OpenAI’s `text-embedding-3` or `text-embedding-3-small` (Ada family) are high-quality, but *closed-source*. These *cannot be downloaded* to RunPod (they’re API-only). OpenRouter likewise does not support embedding calls. Thus, to use embeddings on local RunPod compute, we need an open model. Options include [Gemini 3.5 Embedding](https://huggingface.co/google/gemini-pro-3.5-embedding) (if Google releases weights), [Qwen3-VL-Embedding-2B](https://github.com/QwenLM/Qwen-3.5-2B) (open model) or [Stella](https://huggingface.co/nomic/embeddings) / [BGE-M3](https://github.com/BAAI/BGE) from Hugging Face. According to benchmarks, Gemini Embedding 2 (Google) is 3072-dimensional and excels across modalities; the open-source Qwen3-VL-2B (2048-dim) can match or beat closed APIs on multimodal tasks. Lazarus might use a smaller open model to save cost/latency (e.g. nomic-embed-text or a 768-dim model) for a minimal setup, with the option to switch to higher-capacity models via OpenAI if needed.

- **LLM/VLM Models:** For entity extraction, Lazarus will use an LLM (possibly GPT-6 Luna or GPT-4o via OpenAI/OpenRouter) to parse text into facts. If using RunPod, models like Qwen-3.6B or LLaMA-2-13B can perform extraction (with custom prompts). The final answer generation (“Compose answer”) needs a stronger model (Claude 3 Sonnet or GPT-6 possibly) to handle long context reliably.  For images, an open VLM (like Qwen-3.5-BiA-L or MMEB on HuggingFace) or OpenAI's vision API can generate captions/insights. Each model and version used will be logged for provenance.

- **API Routing:** We’ll primarily call models via OpenAI or OpenRouter (which proxies many providers) for convenience, except embeddings (which run on RunPod). The design should allow swapping model endpoints by environment/config so we can, for example, use OpenAI's GPT-4o for query-answering, but fall back to Anthropic’s Claude via OpenRouter if needed. Similarly, MinerU and a local embedding/VLM would run on RunPod VMs.

- **Resource Management:** All API keys (OpenAI, RunPod, etc.) are stored in env variables, not in code. We must implement retry/backoff for rate limits and log API usage. We should monitor token use and GPU hours for budgeting.

## Retrieval and Answering

Lazarus’s query pipeline will be **hybrid**:

1. **Query Processing:** Given a user’s natural-language query (e.g. *“Why did ResNet50 fail to reach 95% on CIFAR-100?”*), Lazarus will first identify query intents (e.g. keywords like “CIFAR-100”, metric names) possibly via a lightweight LLM or rule-based parser.

2. **Vector Retrieval:** Convert the query to an embedding (same model as indexing) and do a nearest-neighbor search (e.g. cosine similarity in Qdrant). This yields candidate chunks/figures with semantically similar content.

3. **Keyword (BM25) Retrieval:** Simultaneously, perform a lexical search (e.g. SQLite FTS or Whoosh) over the chunk texts to catch exact keyword matches (especially important for acronyms or technical terms). 

4. **Graph Query:** Use the KG to find relevant entities. For example, if the query names a specific model or experiment, we can traverse related nodes in the KG (e.g. fetch all edges from that model).  This is a specialized “KG retrieval” (like GraphRAG). 

5. **Fusion & Re-ranking:** Combine the hits from vector, BM25, and KG via **reciprocal rank fusion** (RRF) or simple weighted merging. For example, DocuSearch’s weights (0.50 for vector, 0.35 for BM25, 0.15 for KG) are a reasonable starting point. The fused list is then optionally passed to an LLM cross-encoder or a simpler rescoring to fine-tune relevance.  

6. **Query Decomposition (optional):** For complex queries (“why...?”), we may decompose into subqueries (e.g. “what was the target vs achieved?” and “what did authors say about it?”). This could use a simple planner LLM, but should be carefully validated to avoid hallucination.

7. **Answer Generation:** Feed the top-K retrieved chunks (with context) into an answer-generation LLM prompt, asking *“Based on the following evidence, explain why the project did not meet its target.”* The prompt will instruct the model to **quote or cite** specific lines or figure captions as evidence, and to explicitly mention uncertainty. We will include instruction: *“Your answer must be grounded in the provided evidence, with citations. Do not hallucinate.”* For example, DocuSearch’s formulation explicitly requires answers “strictly from retrieved evidence, without hallucinating”.

8. **Humanization Pass:** Finally, use a style transformation (the user’s “Claude humanizer” skill) to polish phrasing. This step tweaks wording to sound natural (e.g. replacing jargon or repetitive structures) but must **never alter factual content, citations, or numeric values**. For instance, if the raw LLM answer contains bullet-point or AI-like phrasing, the humanizer step would render it fluidly in UK English. This could be done via a lightweight prompt to an LLM (e.g. instructing it to rephrase succinctly).

Throughout, Lazarus logs the **retrieval rationale**: which chunks were selected, their scores, and how they link to the query. We will also expose **confidence/uncertainty** in the answer (for instance, by noting “some sources hint X” vs “clearly Y”). Ideally, we compute a confidence score based on retrieval signal strength and answer content, but at least we report the number of supporting evidence pieces.

## Observability and Dashboard

A research-grade system needs transparency. Lazarus will maintain metadata and optionally snapshots that can be shown in a UI or exported:

- **Index Stats:** Number of documents indexed, total vector count, embedding dimension, model names/versions, KG node and edge counts, etc. E.g. “Vectors: 10k (768-dim), KG nodes: 2k, edges: 5k”.

- **Schema & Graph Visualization:** Display the KG schema (entity types, example edges) and possibly a sample subgraph near the query. Tools like NetworkX or Neo4j Bloom can visualize nodes/edges; Lazarus UI could embed an interactive graph where clicking an entity shows its neighbors.

- **Vector Space Projection:** Compute a 2D/3D projection (UMAP/t-SNE) of the high-dimensional embedding vectors for visualization. **Note:** These are projections, not raw dimensions. We must clearly label axes “UMAP-1” etc. A scatter plot might show how query vectors cluster with document vectors. 

- **Query Trace:** For a given query, show the retrieval pipeline: e.g. query text → embedding → top candidates (with scores) → fused list → final answer. Also list which evidence snippets were cited. This can be a text log or part of UI.

- **Performance Metrics:** For evaluation, log metrics like Retrieval Recall@k, MRR, nDCG on held-out queries. Also measure answer quality by some automated check if possible (e.g. answer consistency vs evidence). These metrics help monitor regressions. 

- **Cost & Latency:** Track API call counts, tokens used, and runtime for each stage. This can be exposed in a “Stats” page.

All these should be exportable as snapshots or reports (JSON or images) for reproducibility. For instance, a benchmark run might save a complete trace of a query as JSON, including all the above data.

## Lazarus UI & API

Lazarus will expose a **web interface** and REST API with four main user-facing endpoints (“skills”):

1. **Lazarus Query** (`POST /query`): Ask a question about why a specific ML project or experiment failed. The request includes the project name or description and the query text. The response is a humanized answer with citations and optional confidence. (Internally it runs the hybrid retrieval and answer generation described above.)

2. **Lazarus Upload** (`POST /upload`): Ingest new documents (PDFs, URLs, text). This should accept file upload or a link; it triggers asynchronous processing (parsing, indexing). It returns an acknowledgement with a job ID. Users can poll `GET /status` for progress.

3. **Lazarus Explore** (`GET /explore?topic=X`): Allows exploratory queries over the knowledge base. For example, “What does Lazarus know about Model Y?” or “list known failure modes”. This could use a more structured query (e.g. SPARQL or natural language). It should return entity-centric info and data available (like “The corpus contains 5 documents on Model Y, including these results… ” plus key edges).

4. **Lazarus Status** (`GET /status`): Reports on the knowledge base: number of documents, any ingestion errors, index health, last update time. Similar to the dashboard metrics but in API form.

Each endpoint requires an API key or token (simple token auth or API key in headers) to prevent misuse. The **Upload** is async: it enqueues a parse job (tracked by an ID) and processes in the background, updating the vector and KG stores. The **API** should be containerized (via Docker) and documented (e.g. OpenAPI schema). Docker Compose will run services: the Lazarus app, a vector DB (like Qdrant), and possibly a KG DB. 

## Repository & Code Organization

From day one, maintain a *clean, professional* codebase:

- **Single Package:** Use a single Python package (e.g. `lazarus/`) with submodules (`ingestion.py`, `indexing.py`, `retrieval.py`, `api.py`, etc). Avoid scattering independent scripts. For example, `lazarus.parser`, `lazarus.embedding`, `lazarus.kg`, etc.

- **Minimal Files:** Don’t generate boilerplate that isn’t used. Each module/class should have a clear purpose. No empty classes or unused imports. Adhere to PEP8 and use type hints. 

- **Environment & Dependencies:** Use `pyproject.toml` with pinned dependencies (lockfile) for reproducibility. Document Python version (e.g. >=3.10). Include an `.env.example` (without secrets) for API keys and model configs. 

- **CI/CD:** Set up GitHub Actions (or similar) for linting (flake8), formatting (Black), and testing on each push. Include security scanning (bandit) if possible. Use a pre-commit config to enforce style and catch issues early. 

- **Git Practices:** Write meaningful commits (imperative tense, e.g. “Add mineru parsing module”). Keep history linear and clean (consider using rebase/squash). Don’t fabricate a fake history; it’s fine if initial commits are just scaffolding. Be transparent about any assistance or code generation (e.g. “Add initial parser logic (based on MinerU docs)”).

- **Documentation:** A concise `README.md` explaining the project, setup, and usage. Only add markdown or docs for essential info (e.g. quickstart, architecture diagram, API reference). Avoid long prose in the repo; put extended discussion in this planning document instead. 

- **Tests:** Create unit tests for core functions (e.g. parsing, retrieval) under `tests/`. Include a few integration tests (for example, ingest a small sample PDF and query a known fact). Use pytest. 

- **Release Management:** Tag versions (semantic versioning) and include a CHANGELOG. Use CI to build Docker images and publish to a registry if desired.

## Implementation Roadmap

1. **Project Setup:** Initialize repository, CI, and basic folder structure (package, docker, tests). (Milestone: Repo skeleton complete; passes lint.)

2. **Document Ingestion:** Implement MinerU integration to parse PDFs and extract images. (Milestone: Ability to index a PDF’s text and images into interim storage; unit test on a sample PDF.)

3. **Entity Extraction Module:** Develop the prompt/LLM calls to extract entities/relations from text and image captions. (Milestone: Given a chunk of text, produce a JSON of entities and edges; test with controlled examples.)

4. **Vector Embedding Module:** Wire in an embedding model (e.g. HuggingFace) to compute vectors for chunks. (Milestone: Each chunk yields a fixed vector; test that search on a tiny dataset works.)

5. **Storage Backend:** Choose and integrate the DBs. For example, deploy Qdrant (or Chroma) in Docker, and use SQLite (or a graph library) for KG. (Milestone: Ingested data is stored and retrievable by ID.)

6. **Indexing Pipeline:** Combine parsing, extraction, and embedding to fully index a document end-to-end. (Milestone: On uploading a doc, we see its entities/edges in KG and vectors in DB.)

7. **Retrieval Logic:** Implement the hybrid retrieval: vector search, BM25 (e.g. via SQLite FTS), and graph query. (Milestone: Given a sample query, retrieve top-N relevant chunks from each source.)

8. **Answer Generation:** Connect the retrieval results to an LLM prompt. (Milestone: The system produces a draft answer with citations.)

9. **Humanization Step:** Add the final style prompt or model call for humanization. (Milestone: Answer output is smoother and follows style guidelines, without altering facts.)

10. **API & UI:** Build the Flask/FastAPI endpoints (Query, Upload, Explore, Status) and a minimal web UI (optional; at least test endpoints via curl/Postman). (Milestone: All 4 skills operable via HTTP requests; Swagger docs available.)

11. **Observability & Dashboard:** Implement logging and a basic dashboard (could be part of the UI) showing index stats and recent queries. (Milestone: Dashboard shows number of docs, example graph viz.)

12. **Testing & Metrics:** Run evaluation on held-out queries with known answers to compute metrics (Recall@k, MRR). (Milestone: Write a test suite of queries; track metrics in CI.)

13. **Final Polishing:** Clean up code, write README, ensure license compliance. (Milestone: Repo reviewed, ready for open-source release.)

At each phase, conduct reviews to ensure no “dead code” or unused dependencies slip in. Treat each commit as a logical unit (e.g. “feat: add BM25 retrieval”), and verify functionality before moving on. 

## Risks & Evaluation

- **Hallucinations:** Even with grounding, LLMs may invent unsourced reasons. Mitigation: Explicitly filter or reject claims not backed by evidence; display “(inferred)” if unsure.

- **Completeness of Corpus:** We rely on available documents. Lazarus should log its data coverage (e.g. which conferences/journals it scraped) so users know the KB’s scope.

- **Scalability:** For a large corpus, graph size and vector DB may grow. Initially, use small-scale defaults (e.g. SQLite, local indices), but allow swapping in robust solutions (e.g. Neo4j, Qdrant cluster).

- **Cost:** LLM/API calls can be expensive. Use smaller models for extraction, and cache results. Possibly use RunPod spot instances for heavy tasks.

- **Reproducibility:** Everything (model versions, parameters, data snapshots) should be logged. Use lockfiles and Docker for a fully reproducible environment.

Metrics:
- **Retrieval**: Recall@K (how often a relevant failure document is among top-K) and MRR using a validation set of known failure queries.
- **Answer**: Evaluate answer faithfulness by manual review or an automated QA check if possible (e.g. does the answer quote actual text).
- **Processing**: Ingestion success rate, average processing time per document, and resource usage.
- **User Testing**: Have experts judge if answers seem plausible and complete, and check citation correctness.

## Prompt for AI Coding Agent

```
You are LazarusBuilder, an expert AI assistant tasked with creating **Lazarus**, a multimodal RAG system for analyzing why ML projects failed.  Follow these instructions carefully and implement the system in well-organized steps. Verify functionality and commit changes frequently. Do NOT generate unnecessary files or unused code. Keep each commit focused and atomic.

1. **Initialize the Project**: Create a new Git repository. Add a `pyproject.toml` (or `requirements.txt`) with essential dependencies (fastapi or flask, httpx, mineru, vector DB client, graph library, etc.). Set up `.gitignore` and an empty LICENSE (MIT) and README. Configure CI (GitHub Actions) for linting and testing. Write an initial commit message like `chore: initialize project`. Verify lint passes on an empty codebase.

2. **Document Ingestion Module**: Add a module `lazarus/ingestion.py` that uses MinerU to parse a PDF. Write code to call `mineru parse` (via subprocess or its SDK) and output text content (JSON) and extracted images. Test with a sample PDF (you can mock this or use a small test PDF) and assert that you get structured text. Commit as `feat: add MinerU parsing module`.

3. **Image and Figure Extraction**: Extend ingestion to extract figure images or screenshots from PDFs (MinerU provides images by default). Save these temporarily. Integrate a VLM model call (can be a stub prompt) to generate captions for images. For now, just demonstrate calling an LLM (e.g. `openai.ChatCompletion`) on a placeholder image description. Commit as `feat: extract and caption figures`.

4. **Entity Extraction**: Create `lazarus/extraction.py`. Implement a function that, given a text chunk, calls an LLM to output entities and relations in JSON format. You may start with a fixed prompt template. Write unit tests using a known snippet: check it identifies an entity like a metric and its value. Commit `feat: entity-relation extraction from text`.

5. **Vector Embeddings**: In `lazarus/embedding.py`, add code to call an embedding model. For a minimal setup, use a local HuggingFace model (e.g. `sentence-transformers/all-MiniLM-L6-v2`) to embed text. Ensure each chunk yields a numpy vector. Commit `feat: text embedding function`.

6. **Storage Setup**: Pick a vector DB (e.g. Qdrant) and graph store. For now, implement a simple in-memory or SQLite storage: one table for vectors (id, vector) and one for KG triples (subject, relation, object). Initialize these in `lazarus/storage.py`. Add code to insert and query. Commit `feat: basic storage schema`.

7. **Indexing Pipeline**: In `lazarus/indexer.py`, wire ingestion, extraction, and embedding: parse a doc, break into chunks, extract entities, compute embeddings, and store them. Write a test that indexes one sample document, then assert the DB has entries. Commit `feat: end-to-end document indexing`.

8. **Retrieval Engine**: Implement `lazarus/retrieval.py` with functions to (a) perform vector search (e.g. cosine on stored vectors), (b) keyword search (e.g. SQLite FTS query), and (c) graph query (find nodes/edges related to query terms). Create a function `retrieve(query)` that returns top-`n` candidate chunks from each method. Commit `feat: hybrid retrieval (vector+BM25)`.

9. **Answer Generation**: Add `lazarus/answer.py`. Write a prompt template for the answerer LLM: it takes a query and the retrieved evidence snippets, and asks for an explanation. Implement the call (using OpenAI Chat or an agent). Ensure the output includes citations (you may enforce a format like `[DocID:Page]`). Test by mocking retrieval results. Commit `feat: LLM answer composition`.

10. **Humanization**: Implement a post-processing function that cleans up the LLM’s output. For example, replace “AI model said” with natural phrasing, remove hyphenated words like “state-of-the-art” if needed for UK style. Apply this function to the answer. Commit `chore: integrate humanizer style pass`.

11. **API Endpoints**: Create `lazarus/api.py` with FastAPI (or Flask) app. Define endpoints:
    - `POST /upload`: Accepts file or URL. On receive, start background task to index it (from step 7) and return a job ID.
    - `POST /query`: Takes JSON with a query text. Runs retrieval (step 8) and answer (step 9), returns JSON with answer, sources, and confidence.
    - `GET /explore`: Takes a topic parameter, returns data (e.g. list of matching entities or docs).
    - `GET /status`: Returns JSON of the current index stats (doc count, pending jobs).
Add auth guard (API key in header). Test each endpoint with dummy data. Commit `feat: REST API for Lazarus skills`.

12. **Observability**: Instrument logging and metrics. For simplicity, log to console: chosen models, dimensions of embeddings, query times, and retrieval scores. Optionally, add a `/metrics` endpoint or incorporate Prometheus client. Commit `chore: add logging and observability`.

13. **Testing & Cleanup**: Write tests for retrieval metrics (simulate queries with known answers). Ensure error handling (timeouts/retries) on API calls. Remove any unused code or packages. Make sure the code is well-structured (PEP8, type hints). Fix any lint issues. Commit `chore: tests and code cleanup`.

14. **Dockerization**: Write a `Dockerfile` for the Lazarus app, and a `docker-compose.yml` that runs it alongside the vector/graph databases. Include instructions in README. Test `docker-compose up`. Commit `chore: Docker support`.

15. **Documentation**: Finalize README with project purpose, setup, and API usage examples. Include a diagram or flowchart if helpful. Ensure the license is included and mention inspirations (LightRAG, RAG-Anything). Commit `docs: finalize README and license`.

Throughout development:
- **Plan Before Coding**: For each step above, first detail sub-tasks and review before coding.
- **Validate Incrementally**: After implementing each feature, run tests or simple checks. For example, after step 4, verify entity extraction on an example sentence.
- **No Fluff**: Do not create placeholder functions or files unless immediately used. Avoid adding code that does nothing.
- **Atomic Commits**: After each bullet above, commit with a clear message (e.g. `feat: <description>` or `chore: <description>`).
- **Transparency**: If you draw on external knowledge (e.g. patterns from LightRAG), mention it in comments or commit messages. Do not leave the history full of “AI-generated” or irrelevant code.

Implement each part of the plan carefully, verify before moving to the next, and keep the codebase small and maintainable. Good luck!