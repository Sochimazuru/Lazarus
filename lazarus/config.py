"""Settings, read from the environment (and ``.env`` if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    openrouter_key: str
    runpod_key: str
    api_key: str
    database_url: str
    llm_model: str
    vision_model: str
    answer_model: str
    embedding_model: str
    # Spend guardrails (USD).
    max_spend_usd: float  # per process, across all OpenRouter calls
    min_credit_usd: float  # refuse calls when the account has less than this left
    runpod_max_usd_per_hr: float
    runpod_max_minutes: float
    runpod_min_balance_usd: float
    caption_figures: bool
    max_figures_per_doc: int
    mineru_api_url: str
    mineru_backend: str
    data_dir: str
    # Data directory of a local Postgres started without Docker (lazarus db); empty = none.
    local_pgdata: str = ""

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv(override=False)
        return cls(
            openrouter_key=os.getenv("OPENROUTER_KEY", "").strip(),
            runpod_key=os.getenv("RUNPOD_KEY", "").strip(),
            api_key=os.getenv("LAZARUS_API_KEY", "").strip(),
            database_url=os.getenv("DATABASE_URL", "").strip(),
            llm_model=os.getenv("LAZARUS_LLM_MODEL", "openai/gpt-5.4-nano"),
            vision_model=os.getenv("LAZARUS_VISION_MODEL", "openai/gpt-5.4-nano"),
            answer_model=os.getenv("LAZARUS_ANSWER_MODEL", "openai/gpt-5.4-nano"),
            embedding_model=os.getenv("LAZARUS_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"),
            max_spend_usd=_float("LAZARUS_MAX_SPEND_USD", 0.50),
            min_credit_usd=_float("LAZARUS_MIN_CREDIT_USD", 0.50),
            runpod_max_usd_per_hr=_float("LAZARUS_RUNPOD_MAX_USD_PER_HR", 0.40),
            runpod_max_minutes=_float("LAZARUS_RUNPOD_MAX_MINUTES", 45),
            runpod_min_balance_usd=_float("LAZARUS_RUNPOD_MIN_BALANCE_USD", 1.0),
            caption_figures=os.getenv("LAZARUS_CAPTION_FIGURES", "true").lower() == "true",
            max_figures_per_doc=int(os.getenv("LAZARUS_MAX_FIGURES_PER_DOC", "12")),
            mineru_api_url=os.getenv("LAZARUS_MINERU_API_URL", "").strip(),
            mineru_backend=os.getenv("LAZARUS_MINERU_BACKEND", "pipeline"),
            data_dir=os.getenv("LAZARUS_DATA_DIR", "data"),
            local_pgdata=os.getenv("LAZARUS_PGDATA", "").strip(),
        )
