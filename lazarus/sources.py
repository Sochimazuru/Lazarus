"""Find and download recent ML papers that report failures, from the arXiv API.

The arXiv query keeps only strong failure phrases in the title or abstract (broader ones
such as "falls short" match hundreds of ordinary papers a day), within ML categories and
a submission date window; ``score`` then ranks candidates by how
strongly the title and abstract signal a negative result, a failed reproduction or a
missed target. Requests are spaced out, as the arXiv API terms ask.
"""

from __future__ import annotations

import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

API = "https://export.arxiv.org/api/query"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
CATEGORIES = ["cs.LG", "cs.CL", "cs.CV", "cs.AI", "stat.ML"]
QUERY_PHRASES = [
    "negative result",
    "negative results",
    "failed to reproduce",
    "fail to reproduce",
    "could not reproduce",
    "unable to reproduce",
    "reproducibility study",
    "replication study",
    "fail to replicate",
    "failed to replicate",
    "does not replicate",
    "does not generalize",
    "fails to generalize",
    "fail to generalize",
    "lessons learned",
    "no significant improvement",
    "what did not work",
]
# (pattern, weight): strong signals that the paper is about something not working.
SIGNALS = [
    (r"negative results?", 4),
    (r"(fail(ed|s)?|unable|could not|cannot) to? ?(reproduce|replicate)", 4),
    (r"(reproducibility|replication) (study|report|challenge)", 4),
    (r"(does|do|did) not (replicate|hold|generali[sz]e|transfer|scale)", 3),
    (r"fail(s|ed)? to (generali[sz]e|match|improve|outperform|scale|converge)", 3),
    (r"(falls?|fell) short", 3),
    (r"what (didn'?t|did not|doesn'?t) work|lessons learned", 3),
    (r"no (significant|consistent|meaningful) (improvement|gain|benefit)", 3),
    (r"failure (modes?|cases?|analysis)", 2),
    (r"underperform|worse than|degrad|collapse|brittle|overestimat|inflated", 1),
    (r"limitation", 1),
]
USER_AGENT = "lazarus-research-indexer/0.1"


@dataclass
class Paper:
    arxiv_id: str
    title: str
    abstract: str
    published: str
    pdf_url: str
    score: int = 0


def build_query(since: date, until: date, phrases: list[str] = QUERY_PHRASES) -> str:
    cats = " OR ".join(f"cat:{c}" for c in CATEGORIES)
    text = " OR ".join(f'abs:"{p}" OR ti:"{p}"' for p in phrases)
    window = f"submittedDate:[{since:%Y%m%d}0000 TO {until:%Y%m%d}2359]"
    return f"({cats}) AND ({text}) AND {window}"


def parse_feed(xml: str) -> list[Paper]:
    root = ET.fromstring(xml)
    papers = []
    for entry in root.findall("a:entry", ATOM):
        raw_id = entry.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1]
        arxiv_id = re.sub(r"v\d+$", "", raw_id)
        pdf = next(
            (
                link.get("href")
                for link in entry.findall("a:link", ATOM)
                if link.get("title") == "pdf"
            ),
            f"https://arxiv.org/pdf/{arxiv_id}",
        )
        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=" ".join(entry.findtext("a:title", "", ATOM).split()),
                abstract=" ".join(entry.findtext("a:summary", "", ATOM).split()),
                published=entry.findtext("a:published", "", ATOM)[:10],
                pdf_url=pdf,
            )
        )
    return papers


def score(paper: Paper) -> int:
    text = f"{paper.title} {paper.abstract}".lower()
    return sum(weight for pattern, weight in SIGNALS if re.search(pattern, text))


def search(
    since: date,
    until: date,
    max_candidates: int = 1000,
    page_size: int = 200,
    http: httpx.Client | None = None,
    pause_s: float = 3.0,
) -> list[Paper]:
    """All candidates in the window, best-scoring first (ties: newest first)."""
    http = http or httpx.Client(timeout=120, headers={"User-Agent": USER_AGENT})
    query = build_query(since, until)
    found: dict[str, Paper] = {}
    for start in range(0, max_candidates, page_size):
        resp = http.get(
            API,
            params={
                "search_query": query,
                "start": start,
                "max_results": min(page_size, max_candidates - start),
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
        )
        resp.raise_for_status()
        page = parse_feed(resp.text)
        for p in page:
            p.score = score(p)
            found.setdefault(p.arxiv_id, p)
        log.info("arXiv page start=%d: %d papers (%d total)", start, len(page), len(found))
        if len(page) < page_size:
            break
        time.sleep(pause_s)
    return sorted(found.values(), key=lambda p: (p.score, p.published), reverse=True)


def download(
    papers: list[Paper],
    out_dir: Path,
    http: httpx.Client | None = None,
    pause_s: float = 3.0,
) -> list[Path]:
    """Save each PDF as ``<arxiv id>.pdf`` plus a ``manifest.jsonl``; existing files are kept."""
    http = http or httpx.Client(
        timeout=120, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with (out_dir / "manifest.jsonl").open("a", encoding="utf-8") as manifest:
        for paper in papers:
            path = out_dir / f"{paper.arxiv_id.replace('/', '_')}.pdf"
            if not path.exists():
                resp = http.get(paper.pdf_url)
                resp.raise_for_status()
                if not resp.content.startswith(b"%PDF"):
                    log.warning("skipping %s: not a PDF", paper.arxiv_id)
                    continue
                path.write_bytes(resp.content)
                manifest.write(json.dumps(asdict(paper)) + "\n")
                time.sleep(pause_s)
            paths.append(path)
    return paths
