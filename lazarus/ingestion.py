"""Document parsing.

PDFs go through MinerU (https://github.com/opendatalab/MinerU), either the local
``mineru`` CLI or a ``mineru-api`` server (for example one running on a RunPod GPU).
Both produce MinerU's ``content_list`` JSON, which we normalise into ``Block`` objects.
Markdown and plain-text files (such as Obsidian notes) are split on blank lines.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx

from lazarus.llm import BudgetExceededError, OpenRouterClient

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
MAX_IMAGE_BYTES = 4_000_000
IMAGE_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
CAPTION_PROMPT = (
    "You are reading a figure from a machine-learning paper. Describe what it shows in at "
    "most 120 words: axes, series, the key numbers you can read, and any sign of failure "
    "(divergence, plateau, gap to a target or baseline). Report only what is visible.\n"
    "Existing caption: {caption}"
)


class CaptionCache(Protocol):
    def cache_get(self, key: str) -> object | None: ...

    def cache_set(self, key: str, value: object) -> None: ...


@dataclass
class Block:
    kind: str  # text | image | table | equation
    text: str
    page: int
    image_path: Path | None = None
    heading_level: int = 0


@dataclass
class ParsedDocument:
    doc_id: str
    source: str
    title: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def figures(self) -> list[Block]:
        return [b for b in self.blocks if b.image_path is not None]


def doc_id_for(path: Path) -> str:
    """Stable id from file content, so re-uploading the same file is idempotent."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _join(parts: object) -> str:
    if isinstance(parts, list):
        return " ".join(str(p) for p in parts if p).strip()
    return str(parts or "").strip()


def blocks_from_content_list(items: list[dict], base_dir: Path) -> list[Block]:
    """Normalise MinerU content_list items into Blocks."""
    blocks: list[Block] = []
    for item in items:
        kind = item.get("type", "text")
        page = int(item.get("page_idx", 0)) + 1
        img = item.get("img_path")
        image_path = (base_dir / img) if img else None
        if kind == "image":
            text = _join(item.get("image_caption")) + " " + _join(item.get("image_footnote"))
        elif kind == "table":
            text = " ".join(
                [
                    _join(item.get("table_caption")),
                    item.get("table_body") or "",
                    _join(item.get("table_footnote")),
                ]
            )
        elif kind == "list":
            text = "\n".join(item.get("list_items") or []) or _join(item.get("text"))
        else:
            text = _join(item.get("text"))
            kind = "equation" if kind == "equation" else "text"
        text = text.strip()
        if not text and image_path is None:
            continue
        blocks.append(
            Block(
                kind=kind if kind in {"image", "table", "equation"} else "text",
                text=text,
                page=page,
                image_path=image_path,
                heading_level=int(item.get("text_level") or 0),
            )
        )
    return blocks


def _title(blocks: list[Block], fallback: str) -> str:
    for b in blocks:
        if b.kind == "text" and b.heading_level == 1:
            text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", b.text)).strip()
            return text[:200] or fallback
    return fallback


def _from_content_list(path: Path, content_list: Path) -> ParsedDocument:
    items = json.loads(content_list.read_text(encoding="utf-8"))
    blocks = blocks_from_content_list(items, content_list.parent)
    return ParsedDocument(doc_id_for(path), str(path), _title(blocks, path.stem), blocks)


def parse_cached(path: Path, out_dir: Path) -> ParsedDocument | None:
    """A previous MinerU result for ``path`` under ``out_dir``, if there is one.

    Parsing is the slow step, so PDFs are parsed once (for example in one GPU pod
    session) and every later index run reads the saved content_list.
    """
    stem_dir = out_dir / path.stem
    if not stem_dir.is_dir():
        return None
    matches = sorted(stem_dir.rglob(f"{path.stem}_content_list.json"))
    return _from_content_list(path, matches[0]) if matches else None


def parse_pdf_local(path: Path, out_dir: Path, backend: str = "pipeline") -> ParsedDocument:
    """Run the local ``mineru`` CLI and load its content_list output."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["mineru", "-p", str(path), "-o", str(out_dir), "-b", backend]
    log.info("running %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-1500:]
        raise RuntimeError(f"mineru exited with {proc.returncode}:\n{tail}")
    matches = sorted(out_dir.rglob(f"{path.stem}_content_list.json"))
    if not matches:
        raise RuntimeError(f"MinerU produced no content_list for {path}")
    return _from_content_list(path, matches[0])


def parse_pdf_remote(
    path: Path,
    api_url: str,
    out_dir: Path,
    backend: str = "pipeline",
    timeout: float = 1800,
    poll_s: float = 3,
) -> ParsedDocument:
    """Parse a PDF on a ``mineru-api`` server via its task API; save the output.

    The file is submitted to ``POST /tasks`` and the result polled from
    ``GET /tasks/{id}/result``, because proxies in front of a pod (RunPod's included)
    cut a single request after about 100 s, shorter than a long paper takes.
    The content_list and images land in ``out_dir/<stem>/``, where ``parse_cached`` finds them.
    """
    base = api_url.rstrip("/")
    with path.open("rb") as fh:
        resp = httpx.post(
            f"{base}/tasks",
            files={"files": (path.name, fh, "application/pdf")},
            data={
                "backend": backend,
                "return_content_list": "true",
                "return_images": "true",
                "return_md": "false",
            },
            timeout=300,
        )
    resp.raise_for_status()
    task_id = resp.json()["task_id"]
    deadline = time.monotonic() + timeout
    while True:
        resp = httpx.get(f"{base}/tasks/{task_id}/result", timeout=300)
        if resp.status_code == 409:
            raise RuntimeError(f"MinerU task failed: {resp.json().get('error')}")
        if resp.status_code != 202:
            resp.raise_for_status()
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"MinerU task {task_id} not done after {timeout:.0f}s")
        time.sleep(poll_s)
    results = resp.json()["results"]
    result = results.get(path.stem) or next(iter(results.values()))
    items = result["content_list"]
    if isinstance(items, str):
        items = json.loads(items)
    doc_dir = out_dir / path.stem
    (doc_dir / "images").mkdir(parents=True, exist_ok=True)
    for name, data_uri in (result.get("images") or {}).items():
        payload = data_uri.split(",", 1)[-1]
        (doc_dir / "images" / name).write_bytes(base64.b64decode(payload))
    content_list = doc_dir / f"{path.stem}_content_list.json"
    content_list.write_text(json.dumps(items), encoding="utf-8")
    return _from_content_list(path, content_list)


def parse_pdfs_remote(
    paths: list[Path],
    api_url: str,
    out_dir: Path,
    backend: str = "pipeline",
    workers: int = 4,
    deadline: float | None = None,
) -> dict[Path, str]:
    """Parse many PDFs on one ``mineru-api`` server, a few at a time.

    Returns the failures (path -> error); one bad PDF does not stop the batch.
    mineru-api runs 3 tasks at once by default; a fourth worker keeps an upload queued.
    No new PDF is sent after ``deadline`` (a ``time.monotonic()`` value); those are left
    unparsed, not failed, for the next pod.
    """

    def run(path: Path) -> ParsedDocument | None:
        if deadline is not None and time.monotonic() > deadline:
            return None
        return parse_pdf_remote(path, api_url, out_dir, backend)

    failures: dict[Path, str] = {}
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(run, p): p for p in paths}
        for done, future in enumerate(as_completed(futures), 1):
            path = futures[future]
            try:
                doc = future.result()
            except Exception as exc:  # reported per file; the batch continues
                failures[path] = f"{type(exc).__name__}: {exc}"
                log.warning("parse failed %d/%d %s: %s", done, len(paths), path.name, exc)
                continue
            if doc is not None:
                log.info("parsed %d/%d %s: %d blocks", done, len(paths), path.name, len(doc.blocks))
    return failures


def parse_text(path: Path) -> ParsedDocument:
    """Split a Markdown/text file into paragraph blocks; '#' lines become headings."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks: list[Block] = []
    for para in raw.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        level = len(para) - len(para.lstrip("#")) if para.startswith("#") else 0
        blocks.append(
            Block("text", para.lstrip("# ").strip() if level else para, 1, heading_level=level)
        )
    return ParsedDocument(doc_id_for(path), str(path), _title(blocks, path.stem), blocks)


def caption_figures(
    doc: ParsedDocument,
    llm: OpenRouterClient,
    model: str,
    max_figures: int,
    cache: CaptionCache | None = None,
) -> int:
    """Append a VLM description to each figure. Returns how many were captioned.

    Only images are sent: MinerU already turns tables into text. Descriptions are cached by
    model + image bytes, so re-indexing never pays twice. Stops quietly when the spend
    budget is reached: the MinerU caption is kept as is.
    """
    done = 0
    images = [b for b in doc.figures if b.kind == "image"]
    for block in images[:max_figures]:
        path = block.image_path
        if path is None or not path.exists() or path.stat().st_size > MAX_IMAGE_BYTES:
            continue
        raw = path.read_bytes()
        key = hashlib.sha256(f"caption\n{model}\n{block.text}\n".encode() + raw).hexdigest()
        cached = cache.cache_get(key) if cache is not None else None
        if isinstance(cached, str):
            block.text = f"{block.text}\n[Figure description] {cached}".strip()
            done += 1
            continue
        mime = IMAGE_MIME.get(path.suffix.lower(), "image/jpeg")
        data = base64.b64encode(raw).decode()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": CAPTION_PROMPT.format(caption=block.text or "none")},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
                ],
            }
        ]
        try:
            description = llm.chat(model, messages, max_tokens=300).strip()
        except BudgetExceededError as exc:
            log.warning("figure captioning stopped: %s", exc)
            break
        if description:
            if cache is not None:
                cache.cache_set(key, description)
            block.text = f"{block.text}\n[Figure description] {description}".strip()
            done += 1
    return done
