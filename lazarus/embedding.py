"""Local open-source text embeddings (sentence-transformers).

One model serves every stage: semantic chunking, indexing and query embedding, so all
vectors share a single space. The default, Qwen3-Embedding-0.6B (Apache-2.0, 1024-dim),
ships a "query" instruction prompt, which we apply to queries only, as the model card
recommends. Vectors are L2-normalised, so cosine similarity is a dot product.
"""

from __future__ import annotations

import logging
from typing import Protocol

import httpx
import numpy as np

log = logging.getLogger(__name__)


class SentenceModel(Protocol):
    prompts: dict[str, str]

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray: ...

    def get_embedding_dimension(self) -> int: ...


MAX_TOKENS = 1024  # chunks are ~400 tokens; this only trims giant tables, which on CPU
# would otherwise cost minutes each (attention is quadratic in length; the model allows 32k)


class Embedder:
    def __init__(
        self,
        model_name: str,
        model: SentenceModel | None = None,
        batch_size: int = 16,
        max_tokens: int = MAX_TOKENS,
    ):
        if model is None:
            from sentence_transformers import SentenceTransformer

            # float32: bfloat16 weights are much slower on most CPUs
            model = SentenceTransformer(model_name, device="cpu", model_kwargs={"dtype": "float32"})
        if hasattr(model, "max_seq_length"):
            model.max_seq_length = max_tokens
        self.model_name = model_name
        self.model = model
        self.batch_size = batch_size
        self.dim = int(model.get_embedding_dimension())
        log.info("embedding model=%s dim=%d", model_name, self.dim)

    def _encode(self, texts: list[str], prompt_name: str | None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        kwargs = {"batch_size": self.batch_size, "normalize_embeddings": True}
        if prompt_name and prompt_name in (self.model.prompts or {}):
            kwargs["prompt_name"] = prompt_name
        vectors = np.asarray(self.model.encode(texts, **kwargs), dtype=np.float32)
        return vectors.reshape(len(texts), self.dim)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, None)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text], "query")[0]


class RemoteModel:
    """The same embedding model served by vLLM (``/v1/embeddings``), e.g. on a GPU pod.

    Drop-in for the sentence-transformers model inside ``Embedder``: identical weights, so
    vectors land in the same space as local query embeddings. Inputs are truncated to
    ``max_tokens`` server-side, matching the local limit.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str,
        http: httpx.Client | None = None,
        max_tokens: int = MAX_TOKENS,
        prompts: dict[str, str] | None = None,
    ):
        self.url = f"{base_url.rstrip('/')}/v1/embeddings"
        self.model_name = model_name
        self.http = http or httpx.Client(timeout=90)
        self.max_tokens = max_tokens
        self.prompts = prompts or {}
        self._dim = len(self.encode(["dimension probe"])[0])

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, sentences: list[str], batch_size: int = 64, **kwargs) -> np.ndarray:
        prefix = self.prompts.get(kwargs.get("prompt_name") or "", "")
        out = []
        for i in range(0, len(sentences), max(batch_size, 64)):
            batch = [prefix + s for s in sentences[i : i + max(batch_size, 64)]]
            resp = self.http.post(
                self.url,
                json={
                    "model": self.model_name,
                    "input": batch,
                    "truncate_prompt_tokens": self.max_tokens,
                },
            )
            resp.raise_for_status()
            rows = sorted(resp.json()["data"], key=lambda d: d["index"])
            out += [r["embedding"] for r in rows]
        vectors = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)
