---
name: lazarus
description: Find out why machine-learning projects, methods or experiments fell short, using the Lazarus index of research papers (negative results, failed reproductions, generalisation failures). Use when the user asks why an approach failed or underperformed, what limitations or failure modes papers report, whether a result replicated, or wants cited evidence before designing an experiment.
---

# Lazarus

Lazarus answers "why did X fail?" from an index of ML papers, with citations to paper and
page. It is reached through the `lazarus` MCP server (tools below), which talks to a running
Lazarus API (`lazarus serve`, default http://localhost:8000, key in `LAZARUS_API_KEY`).

## Tools

- `search_papers(query, k=8)`: the best passages (vector + keyword + knowledge graph) with
  their paper's `label`, `title`, `authors`, `year`, `url` and `page`, plus related graph
  facts. No LLM cost. Prefer this when you will write the answer yourself.
- `ask_why(question, k=8)`: a written answer grounded only in retrieved passages, with a
  confidence score and the sources. Costs about $0.002 on the server's account.
- `explore_topic(topic)`: entities and relations about a topic (a model, dataset, method or
  issue), each relation marked stated by the authors or inferred.
- `index_status(job_id?)`: papers, chunks, entities and relations indexed; progress of an
  upload.
- `add_paper(url_or_path)`: index a paper from an arXiv/PDF URL or a local PDF, Markdown or
  text file (runs in the background).

## How to answer

1. Search first with the user's question in plain words, naming the method, model, dataset
   or benchmark. Run a second search with different wording if the first misses.
2. Base every claim on returned passages. Cite as (label, p. page), for example
   (Tran et al., 2026, p. 6), and list the papers with title and arXiv link at the end.
3. Treat relations with `stated: false` as the extraction model's inference, not the
   authors' words; say so if you rely on one.
4. If nothing relevant comes back, say the index has no evidence on it rather than
   answering from memory, and offer to add a paper with `add_paper`.

## When the tools are not available

If the MCP server is not connected, the same functions exist on the command line in a
Lazarus checkout: `lazarus query "Why did X fail?"`, `lazarus serve`, and the REST API
(`GET /search?q=...`, `POST /query`) with header `X-API-Key`. Setup:
https://github.com/Sochimazuru/Lazarus#use-it-from-ai-agents
