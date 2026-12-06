"""Evaluation: retrieval metrics, answer quality and abstention, on a generated test set.

Test set: one question per sampled passage, written by an LLM so that the passage answers
it (with a reference answer), plus questions about invented models and benchmarks that
the index cannot answer. Each answerable question has a known source chunk and paper.

Retrieval (no LLM calls): for each method alone (vector, keyword, graph) and for the fused
hybrid ranking, Hit@k / Recall@k (one relevant chunk, so they coincide), Precision@k and
Hit@k at paper level, MRR and nDCG@10, plus retrieval latency.

Generation (LLM calls, budget-capped): faithfulness (share of the answer's claims supported
by the retrieved passages), correctness against the reference answer, relevance, citation
rate and whether the citations include the source paper, abstention on unanswerable
questions, and how well the confidence score tracks correctness. An LLM judge scores
faithfulness, correctness, relevance and abstention; it is the same small model that
answers, so treat those as indicative rather than definitive.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lazarus.embedding import Embedder
from lazarus.extraction import _load_json
from lazarus.indexer import wants_graph
from lazarus.retrieval import retrieve
from lazarus.storage import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Case:
    query: str
    relevant: frozenset[int]  # chunk ids that answer the query


def recall_at_k(ranked: list[int], relevant: frozenset[int], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: list[int], relevant: frozenset[int]) -> float:
    return next((1.0 / i for i, c in enumerate(ranked, start=1) if c in relevant), 0.0)


def ndcg_at_k(ranked: list[int], relevant: frozenset[int], k: int) -> float:
    """Binary-relevance nDCG@k."""
    dcg = sum(1 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(store: Store, embedder: Embedder, cases: list[Case], k: int = 5) -> dict:
    recalls, rrs = [], []
    for case in cases:
        ranked = [e.chunk.id for e in retrieve(store, embedder, case.query, k).evidence]
        recalls.append(recall_at_k(ranked, case.relevant, k))
        rrs.append(reciprocal_rank(ranked, case.relevant))
    n = len(cases) or 1
    return {
        f"recall@{k}": round(sum(recalls) / n, 3),
        "mrr": round(sum(rrs) / n, 3),
        "queries": len(cases),
    }


# ---- test set --------------------------------------------------------------------------

QUESTION_PROMPT = """Here is a passage from a machine-learning paper titled "{title}".

Write ONE question that this passage answers, as a researcher would ask it without having
seen the passage. Make it specific and self-contained: name the method, model, dataset or
benchmark involved, and never say "the passage", "this paper" or "the authors". Prefer
questions about results, shortfalls, failures, limitations or their causes. Then give the
answer in one or two sentences, using only the passage.

Return JSON only: {{"question": str, "answer": str}}

Passage:
\"\"\"{text}\"\"\""""

# Questions about things that do not exist: the index cannot answer them, so a good system
# says it found no evidence instead of inventing an explanation.
UNANSWERABLE = [
    "Why did the ZephyrNet-9B model fail to reach 70% on the HoloMath benchmark?",
    "What caused training instability in the Quillformer architecture on OrbitQA?",
    "Why did the Lanternfly distillation method underperform on the Cobalt-14 dataset?",
    "What limited the accuracy of the MarbleDiffusion model on the TideSeg benchmark?",
    "Why did the Paxton reward model collapse during RLHF on the Juniper-Chat corpus?",
    "Why could the Fernhill reproducibility study not replicate the GlintNet results?",
    "What made the Vireo-3 agent fail on the CopperCity navigation suite?",
    "Why did the Halcyon tokenizer degrade translation quality on the Basalt-200 corpus?",
    "What caused the Osprey-MoE model to overfit on the Saffron-QA training split?",
    "Why did the Trellis graph network miss its target on the Ember molecular benchmark?",
]


@dataclass
class TestCase:
    question: str
    reference: str = ""
    chunk_id: int | None = None
    doc_id: str | None = None
    answerable: bool = True


def sample_passages(store: Store, n: int, seed: int = 7) -> list[tuple[int, str, str, str]]:
    """One substantive text chunk per paper (id, doc id, title, text), up to ``n`` papers."""
    rows = store.conn.execute(
        "SELECT c.id, c.doc_id, d.title, c.content FROM chunks c JOIN documents d "
        "ON d.id = c.doc_id WHERE c.modality = 'text' AND length(c.content) BETWEEN 600 AND 2200"
    ).fetchall()
    rng = random.Random(seed)
    rng.shuffle(rows)
    picked, seen = [], set()
    for cid, doc, title, text in rows:
        mathy = text.count("\\") + text.count("$") > len(text) / 40
        if doc in seen or mathy or not wants_graph(text):
            continue
        seen.add(doc)
        picked.append((cid, doc, title, text))
        if len(picked) == n:
            break
    return picked


def build_testset(store: Store, llm, model: str, n: int, path: Path) -> list[TestCase]:
    """Generate (or load from ``path``) ``n`` answerable cases plus the unanswerable ones."""
    if path.exists():
        return [TestCase(**json.loads(line)) for line in path.read_text().splitlines()]
    cases = []
    for cid, doc, title, text in sample_passages(store, n):
        prompt = QUESTION_PROMPT.format(title=re.sub(r"<[^>]+>", "", title)[:160], text=text)
        raw = llm.chat(model, [{"role": "user", "content": prompt}], max_tokens=300, json_mode=True)
        data = _load_json(raw) or {}
        question, answer = str(data.get("question", "")).strip(), str(data.get("answer", ""))
        if len(question) > 15:
            cases.append(TestCase(question, answer.strip(), cid, doc, True))
    cases += [TestCase(q, answerable=False) for q in UNANSWERABLE]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(asdict(c)) for c in cases) + "\n")
    return cases


# ---- retrieval -------------------------------------------------------------------------

KS = (1, 3, 5, 8, 10)


def _ranking_metrics(ranked: list[int], gold: int, docs_of: dict[int, str], gold_doc: str):
    rel = frozenset({gold})
    out = {f"hit@{k}": recall_at_k(ranked, rel, k) for k in KS}
    out["mrr"] = reciprocal_rank(ranked, rel)
    out["ndcg@10"] = ndcg_at_k(ranked, rel, 10)
    for k in (1, 5, 8):
        top = ranked[:k]
        out[f"doc_hit@{k}"] = float(any(docs_of.get(c) == gold_doc for c in top))
        out[f"doc_precision@{k}"] = sum(docs_of.get(c) == gold_doc for c in top) / k if top else 0.0
    return out


def evaluate_retrieval(store: Store, embedder: Embedder, cases: list[TestCase]) -> dict:
    """Metrics per method and for the fused ranking; latency of the full retrieve()."""
    per: dict[str, list[dict]] = {m: [] for m in ("vector", "keyword", "graph", "hybrid")}
    latency = []
    for case in [c for c in cases if c.answerable]:
        start = time.perf_counter()
        result = retrieve(store, embedder, case.question, k=10)
        latency.append(time.perf_counter() - start)
        rankings = {m: [h.chunk_id for h in hits] for m, hits in result.hits.items()}
        rankings["hybrid"] = [e.chunk.id for e in result.evidence]
        ids = {c for r in rankings.values() for c in r}
        docs_of = {c.id: c.doc_id for c in store.chunks(ids).values()}
        for method, ranked in rankings.items():
            per[method].append(_ranking_metrics(ranked, case.chunk_id, docs_of, case.doc_id))
    report = {
        method: {k: round(statistics.mean(r[k] for r in rows), 3) for k in rows[0]}
        for method, rows in per.items()
        if rows
    }
    if latency:
        q = statistics.quantiles(latency, n=20) if len(latency) > 1 else latency * 19
        report["latency_s"] = {"p50": round(statistics.median(latency), 3), "p95": round(q[18], 3)}
    report["questions"] = len(per["hybrid"])
    return report


# ---- generation ------------------------------------------------------------------------

JUDGE_PROMPT = """You are grading an answer from a retrieval-augmented system.

Question: {question}
Reference answer (may be empty): {reference}

Retrieved passages the system could use:
{evidence}

System answer:
\"\"\"{answer}\"\"\"

Grade it. Return JSON only:
{{"claims": number of factual claims in the answer,
  "supported": how many of those claims the passages support,
  "correct": 1 if the answer agrees with the reference, 0.5 if partly, 0 if not
             (use null when the reference is empty),
  "relevant": true if the answer addresses the question,
  "declined": true if the answer says it found no or insufficient evidence}}"""


@dataclass
class GenerationRow:
    answerable: bool
    faithfulness: float | None
    correct: float | None
    relevant: bool
    declined: bool
    cited: bool
    cites_source_paper: bool | None
    confidence: float
    seconds: float
    claims: int = 0
    notes: list[str] = field(default_factory=list)


def evaluate_generation(
    store: Store, embedder: Embedder, cases: list[TestCase], llm, model: str, limit: int
) -> dict:
    from lazarus.answer import CITATION, compose_answer

    answerable = [c for c in cases if c.answerable][:limit]
    unanswerable = [c for c in cases if not c.answerable]
    rows: list[GenerationRow] = []
    for case in answerable + unanswerable:
        start = time.perf_counter()
        result = retrieve(store, embedder, case.question, k=8)
        answer = compose_answer(result, llm, model)
        seconds = time.perf_counter() - start
        evidence = "\n\n".join(
            f"[{e.chunk.doc_id[:8]}:{e.chunk.page}] {e.chunk.content[:900]}"
            for e in result.evidence
        )
        raw = llm.chat(
            model,
            [
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(
                        question=case.question,
                        reference=case.reference or "",
                        evidence=evidence,
                        answer=answer.text,
                    ),
                }
            ],
            max_tokens=200,
            json_mode=True,
        )
        grade = _load_json(raw) or {}
        claims = int(grade.get("claims") or 0)
        supported = int(grade.get("supported") or 0)
        cited_tags = set(CITATION.findall(answer.text))
        cited_docs = {s["citation"].strip("[]").split(":")[0] for s in answer.sources if s["cited"]}
        rows.append(
            GenerationRow(
                answerable=case.answerable,
                faithfulness=(min(supported, claims) / claims) if claims else None,
                correct=grade.get("correct") if case.answerable else None,
                relevant=bool(grade.get("relevant")),
                declined=bool(grade.get("declined")),
                cited=bool(cited_tags),
                cites_source_paper=(case.doc_id[:8] in cited_docs) if case.answerable else None,
                confidence=answer.confidence,
                seconds=round(seconds, 2),
                claims=claims,
            )
        )

    def mean(values):
        values = [float(v) for v in values if v is not None]
        return round(statistics.mean(values), 3) if values else None

    ans = [r for r in rows if r.answerable]
    una = [r for r in rows if not r.answerable]
    right = [r.confidence for r in ans if (r.correct or 0) >= 1]
    wrong = [r.confidence for r in ans if r.correct is not None and r.correct < 1]
    return {
        "answerable_questions": len(ans),
        "faithfulness": mean(r.faithfulness for r in ans),
        "answer_correctness": mean(r.correct for r in ans),
        "fully_correct_rate": mean(float((r.correct or 0) >= 1) for r in ans),
        "answer_relevance": mean(float(r.relevant) for r in ans),
        "citation_rate": mean(float(r.cited) for r in ans),
        "cites_source_paper": mean(float(bool(r.cites_source_paper)) for r in ans),
        "false_refusal_rate": mean(float(r.declined) for r in ans),
        "unanswerable_questions": len(una),
        "abstention_rate": mean(float(r.declined) for r in una),
        "hallucinated_on_unanswerable": mean(float(not r.declined) for r in una),
        "confidence_when_correct": mean(right),
        "confidence_when_not": mean(wrong),
        "answer_latency_s_p50": mean([statistics.median(r.seconds for r in rows)])
        if rows
        else None,
        "rows": [asdict(r) for r in rows],
    }


def markdown_report(retrieval: dict, generation: dict | None, meta: dict) -> str:
    lines = [
        "# Lazarus evaluation",
        "",
        f"Index: {meta['documents']} papers, {meta['chunks']:,} chunks, "
        f"{meta['relations']:,} relations. Test set: {meta['answerable']} generated "
        f"questions with a known source passage + {meta['unanswerable']} unanswerable.",
        "",
        "## Retrieval",
        "",
        "| Method | Hit@1 | Hit@3 | Hit@5 | Hit@8 | Hit@10 | MRR | nDCG@10 "
        "| Paper hit@5 | Paper precision@5 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for method in ("hybrid", "vector", "keyword", "graph"):
        r = retrieval.get(method)
        if r:
            lines.append(
                f"| {method} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['hit@5']:.2f} "
                f"| {r['hit@8']:.2f} | {r['hit@10']:.2f} | {r['mrr']:.2f} | {r['ndcg@10']:.2f} "
                f"| {r['doc_hit@5']:.2f} | {r['doc_precision@5']:.2f} |"
            )
    lat = retrieval.get("latency_s", {})
    lines += [
        "",
        f"Hit@k = the passage the question was written from is in the top k (equals "
        f"Recall@k: one relevant chunk per question). Retrieval latency: p50 "
        f"{lat.get('p50')} s, p95 {lat.get('p95')} s ({retrieval['questions']} questions).",
    ]
    if generation:
        g = generation
        lines += [
            "",
            "## Answers",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Faithfulness (claims supported by retrieved passages) | {g['faithfulness']} |",
            f"| Answer correctness vs reference (1 / 0.5 / 0) | {g['answer_correctness']} |",
            f"| Fully correct answers | {g['fully_correct_rate']} |",
            f"| Answer relevance | {g['answer_relevance']} |",
            f"| Answers with citations | {g['citation_rate']} |",
            f"| Citations include the source paper | {g['cites_source_paper']} |",
            f"| False refusals on answerable questions | {g['false_refusal_rate']} |",
            f"| Abstention on unanswerable questions | {g['abstention_rate']} |",
            f"| Hallucinated an answer to an unanswerable question | "
            f"{g['hallucinated_on_unanswerable']} |",
            f"| Mean confidence when correct / not | {g['confidence_when_correct']} / "
            f"{g['confidence_when_not']} |",
            f"| Answer latency p50 (retrieve + answer) | {g['answer_latency_s_p50']} s |",
            "",
            f"{g['answerable_questions']} answerable and {g['unanswerable_questions']} "
            "unanswerable questions. Faithfulness, correctness, relevance and abstention are "
            "judged by the same small model that answers, so read them as indicative.",
        ]
    return "\n".join(lines) + "\n"
