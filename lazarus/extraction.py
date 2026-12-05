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
- Metric values are entities of type Value, named with their unit, e.g. "71.2% top-1 accuracy".
- A cause of failure is a relation "caused_by" from the Issue; mark stated=false unless the
  authors say so themselves.
- Use relation names in snake_case (achieved, targeted, evaluated_on, caused_by, ...).
- Every relation source/target must appear in entities. Return empty lists if nothing fits.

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


def _load_json(raw: str) -> dict:
    raw = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    if fenced:
        raw = fenced.group(1)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        return json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        log.warning("extraction returned invalid JSON")
        return {}


def parse_graph(raw: str) -> tuple[list[Entity], list[Relation]]:
    data = _load_json(raw)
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


def extract_graph(
    text: str, llm: OpenRouterClient, model: str
) -> tuple[list[Entity], list[Relation]]:
    raw = llm.chat(
        model, [{"role": "user", "content": build_prompt(text)}], max_tokens=1500, json_mode=True
    )
    return parse_graph(raw)
