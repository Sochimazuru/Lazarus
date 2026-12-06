"""LLM entity/relation extraction for the knowledge graph.

The typed-entity + relation-triple output follows the general idea of LightRAG's
graph indexing (https://github.com/HKUDS/LightRAG); the prompt and schema here are our own,
narrowed to ML failure reports and with an explicit stated-vs-inferred flag.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from lazarus.llm import OpenRouterClient

log = logging.getLogger(__name__)

ENTITY_TYPES = ("Model", "Dataset", "Metric", "Value", "Method", "Hardware", "Issue", "Other")

PROMPT = """Extract a knowledge graph from this excerpt of a machine-learning paper.
Focus on what was attempted, the targets or baselines, the results achieved, and any
failure, shortfall or limitation.

Return JSON only:
{{"entities": [{{"name": str, "type": one of {types}, "description": str}}],
  "relations": [{{"source": str, "relation": str, "target": str,
                  "evidence": short quote from the excerpt,
                  "stated": true if the excerpt states it, false if you inferred it}}]}}

Rules:
- Metric values are entities of type Value, named with their unit and metric, using only
  numbers that appear in the excerpt. Never reuse wording from these instructions.
- A cause of failure is a relation "caused_by" from the Issue; mark stated=false unless the
  authors say so themselves.
- Use relation names in snake_case (achieved, targeted, evaluated_on, caused_by, ...).
- Every relation source/target must appear in entities. Return empty lists if nothing fits.
- At most 15 entities and 15 relations: keep the ones that matter most for what was
  attempted and what fell short. For a table, summarise the key comparisons instead of
  listing every cell.

Excerpt:
\"\"\"{text}\"\"\""""


@dataclass(frozen=True)
class Entity:
    name: str
    type: str
    description: str


@dataclass(frozen=True)
class Relation:
    source: str
    relation: str
    target: str
    evidence: str
    stated: bool


MAX_ITEMS = 15
MAX_INPUT_CHARS = 12_000  # keeps prompt + reply inside an 8k-token context

# Output contract, enforced token by token by servers that support structured output
# (vLLM): replies always parse, and the item caps make them end well within the budget.
# No string-length limits: they make the token constraint so costly that vLLM's throughput
# fell from hundreds to under 20 tokens/s.
GRAPH_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "maxItems": MAX_ITEMS,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {"type": "string", "enum": list(ENTITY_TYPES)},
                    "description": {"type": "string"},
                },
                "required": ["name", "type", "description"],
            },
        },
        "relations": {
            "type": "array",
            "maxItems": MAX_ITEMS,
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "relation": {"type": "string"},
                    "target": {"type": "string"},
                    "evidence": {"type": "string"},
                    "stated": {"type": "boolean"},
                },
                "required": ["source", "relation", "target", "evidence", "stated"],
            },
        },
    },
    "required": ["entities", "relations"],
}


class ExtractionError(ValueError):
    """The model's reply was not a JSON object (often: cut off at the token limit)."""


def _load_json(raw: str) -> dict | None:
    raw = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    if fenced:
        raw = fenced.group(1)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_graph(raw: str) -> tuple[list[Entity], list[Relation]]:
    """Entities and relations from a reply; anything unparseable yields empty lists."""
    data = _load_json(raw) or {}
    entities: dict[str, Entity] = {}
    for e in data.get("entities") or []:
        name = str(e.get("name", "")).strip()
        if not name:
            continue
        etype = e.get("type") if e.get("type") in ENTITY_TYPES else "Other"
        entities.setdefault(name.lower(), Entity(name, etype, str(e.get("description", ""))))
    relations: list[Relation] = []
    for r in data.get("relations") or []:
        src, tgt = str(r.get("source", "")).strip(), str(r.get("target", "")).strip()
        rel = re.sub(r"\W+", "_", str(r.get("relation", "")).strip().lower()).strip("_")
        if not (src and tgt and rel):
            continue
        for name in (src, tgt):  # keep the graph closed: endpoints are always nodes
            entities.setdefault(name.lower(), Entity(name, "Other", ""))
        relations.append(
            Relation(
                entities[src.lower()].name,
                rel,
                entities[tgt.lower()].name,
                str(r.get("evidence", "")),
                r.get("stated") is True,
            )
        )
    return list(entities.values()), relations


def build_prompt(text: str) -> str:
    return PROMPT.format(types=", ".join(ENTITY_TYPES), text=text)


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def numbers_in(name: str) -> list[str]:
    """Multi-character numbers in an entity name (single digits are too common to check)."""
    return [n.replace(",", "") for n in _NUMBER.findall(name) if len(n) > 1]


def is_grounded(name: str, text: str) -> bool:
    """True unless ``name`` contains a number that does not occur in ``text``."""
    flat = text.replace(",", "")
    return all(n in flat for n in numbers_in(name))


def ground(relations: list[Relation], text: str) -> list[Relation]:
    """An edge whose endpoint quotes a number absent from the source text was not stated by
    the authors in those words: keep it, but as inferred (models sometimes paraphrase, or
    echo an example instead of reading the excerpt)."""
    return [
        r
        if not r.stated or (is_grounded(r.source, text) and is_grounded(r.target, text))
        else Relation(r.source, r.relation, r.target, r.evidence, False)
        for r in relations
    ]


def extract_graph(
    text: str, llm: OpenRouterClient, model: str, max_tokens: int = 1500
) -> tuple[list[Entity], list[Relation]]:
    """Raises ``ExtractionError`` on a reply that is not JSON, so the chunk is retried later
    instead of being recorded as having no entities."""
    raw = llm.chat(
        model,
        [{"role": "user", "content": build_prompt(text[:MAX_INPUT_CHARS])}],
        max_tokens=max_tokens,
        json_mode=True,
        **({"json_schema": GRAPH_SCHEMA} if getattr(llm, "structured_output", False) else {}),
    )
    if _load_json(raw) is None:
        raise ExtractionError(f"reply is not a JSON object ({len(raw)} chars)")
    entities, relations = parse_graph(raw)
    return entities, ground(relations, text)
