"""Deterministic style pass for answers: strips stock AI phrasing, moves to British
spelling and tidies punctuation. It never edits numbers or citation tags: those spans
are masked before any rule runs and restored afterwards.
"""

from __future__ import annotations

import re

PROTECTED = re.compile(r"\[[0-9a-f]{8}:\d+\]|\d[\d.,]*%?")

FILLER = [
    r"\bAs an AI (?:language )?model,?\s*",
    r"\bIt is (?:important|worth) (?:to note|noting) that\s+",
    r"\bIt's worth noting that\s+",
    r"\bNotably,\s*",
    r"\bIn conclusion,\s*",
    r"\bOverall,\s*",
    r"\bUltimately,\s*",
]

PHRASES = {
    r"\b(?:the )?AI model (?:said|says|stated)\b": "the evidence shows",
    r"\bstate-of-the-art\b": "leading",
    r"\bcutting-edge\b": "latest",
    r"\bdelve into\b": "look at",
    r"\bleverag(?:e|es|ed|ing)\b": "use",
    r"\butili[sz](?:e|es|ed|ing)\b": "use",
    r"\bin order to\b": "to",
}

UK_SPELLING = {
    "optimize": "optimise",
    "optimized": "optimised",
    "optimizing": "optimising",
    "optimization": "optimisation",
    "optimizer": "optimiser",
    "regularization": "regularisation",
    "normalization": "normalisation",
    "generalization": "generalisation",
    "generalize": "generalise",
    "tokenization": "tokenisation",
    "initialization": "initialisation",
    "analyze": "analyse",
    "analyzed": "analysed",
    "behavior": "behaviour",
    "modeling": "modelling",
    "labeled": "labelled",
    "labeling": "labelling",
    "center": "centre",
    "color": "colour",
    "favor": "favour",
}


def _match_case(word: str, replacement: str) -> str:
    if word.isupper():
        return replacement.upper()
    if word[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def humanize(text: str) -> str:
    saved: list[str] = []

    def mask(m: re.Match) -> str:
        saved.append(m.group(0))
        return f"\x00{len(saved) - 1}\x00"

    out = PROTECTED.sub(mask, text)
    for pattern in FILLER:
        out = re.sub(pattern, "", out, flags=re.I)
    for pattern, repl in PHRASES.items():
        out = re.sub(pattern, lambda m, r=repl: _match_case(m.group(0), r), out, flags=re.I)
    for us, uk in UK_SPELLING.items():
        out = re.sub(rf"\b{us}\b", lambda m, r=uk: _match_case(m.group(0), r), out, flags=re.I)
    out = re.sub(r"\s*[—–]\s*", ", ", out)  # em/en dashes used as clause breaks
    out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out)  # space left by a dropped citation
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)
    out = re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m.group(1))], out)
    return out.strip()
