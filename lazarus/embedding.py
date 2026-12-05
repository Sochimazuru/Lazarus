"""Local open-source text embeddings (sentence-transformers).

One model serves every stage: semantic chunking, indexing and query embedding, so all
vectors share a single space. The default, Qwen3-Embedding-0.6B (Apache-2.0, 1024-dim),
ships a "query" instruction prompt, which we apply to queries only, as the model card
recommends. Vectors are L2-normalised, so cosine similarity is a dot product.
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class SentenceModel(Protocol):
    prompts: dict[str, str]

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray: ...

    def get_embedding_dimension(self) -> int: ...


class Embedder:
    def __init__(self, model_name: str, model: SentenceModel | None = None, batch_size: int = 16):
        if model is None:
            from sentence_transformers import SentenceTransformer

            # float32: bfloat16 weights are much slower on most CPUs
            model = SentenceTransformer(model_name, device="cpu", model_kwargs={"dtype": "float32"})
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
