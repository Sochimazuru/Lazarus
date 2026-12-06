"""Evidence-grounded answer composition with enforced ``[DocID:Page]`` citations."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from lazarus.llm import OpenRouterClient
from lazarus.retrieval import Evidence, RetrievalResult

log = logging.getLogger(__name__)

CITATION = re.compile(r"\[([0-9a-f]{8}):(\d+)\]")
NO_EVIDENCE = "I could not find evidence about this in the indexed documents."

PROMPT = """You explain why machine-learning projects or experiments fell short of their targets.
Answer the question using ONLY the evidence below. Do not use outside knowledge.

Rules:
- Cite every factual sentence with its evidence tag, exactly as written, e.g. [1a2b3c4d:3].
- Separate causes the authors state from your own inference; mark inferences "(inferred)".
- Keep numbers exactly as they appear in the evidence.
- If the evidence does not answer the question, say so plainly.
- British English, plain prose, under 250 words.

Question: {query}

Evidence:
{evidence}

Knowledge-graph facts (stated = said by the authors; inferred = extracted guess):
{facts}"""


def tag(e: Evidence) -> str:
    return f"[{e.chunk.doc_id[:8]}:{e.chunk.page}]"


@dataclass
class Answer:
    text: str
    sources: list[dict]
    confidence: float


def build_prompt(result: RetrievalResult) -> str:
    evidence = "\n\n".join(
        f"{tag(e)} ({e.chunk.modality}) {e.chunk.content}" for e in result.evidence
    )
    by_chunk = {e.chunk.id: tag(e) for e in result.evidence}
    facts = "\n".join(
        f"- {t.source} --{t.relation}--> {t.target} "
        f"({'stated' if t.stated else 'inferred'}) {by_chunk[t.chunk_id]}"
        for t in result.triples[:30]
    )
    return PROMPT.format(query=result.query, evidence=evidence, facts=facts or "- none")


def confidence(result: RetrievalResult, cited: set[str]) -> float:
    """Heuristic in [0, 1]: how much distinct evidence the answer cites, and how many
    retrieval methods agreed on those chunks. Not a calibrated probability."""
    if not cited:
        return 0.0
    used = [e for e in result.evidence if tag(e) in cited]
    coverage = min(1.0, len(cited) / min(3, len(result.evidence)))
    agreement = sum(len(e.methods) for e in used) / (3 * len(used))
    return round(0.6 * coverage + 0.4 * agreement, 2)


def compose_answer(result: RetrievalResult, llm: OpenRouterClient, model: str) -> Answer:
    if not result.evidence:
        return Answer(NO_EVIDENCE, [], 0.0)
    raw = llm.chat(model, [{"role": "user", "content": build_prompt(result)}], max_tokens=1200)
    valid = {tag(e) for e in result.evidence}

    def keep_valid(m: re.Match) -> str:
        if m.group(0) in valid:
            return m.group(0)
        log.warning("dropping citation %s: not in retrieved evidence", m.group(0))
        return ""

    text = CITATION.sub(keep_valid, raw).strip()
    cited = set(CITATION.findall(text))
    cited_tags = {f"[{d}:{p}]" for d, p in cited}
    sources = [
        {
            "citation": tag(e),
            "doc_id": e.chunk.doc_id,
            "page": e.chunk.page,
            "modality": e.chunk.modality,
            "score": round(e.score, 4),
            "methods": e.methods,
            "cited": tag(e) in cited_tags,
            "snippet": e.chunk.content[:300],
        }
        for e in result.evidence
    ]
    return Answer(text, sources, confidence(result, cited_tags))


def with_papers(sources: list[dict], meta: dict[str, dict]) -> list[dict]:
    """Add each source's paper (title, authors, year, link, short label) for display."""
    return [{**src, "paper": meta.get(src["doc_id"], {})} for src in sources]
