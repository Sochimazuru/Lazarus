"""OpenRouter chat client with hard spend guardrails.

Every call is checked against two limits before it is sent:
* a per-process budget (``max_spend_usd``), using the model's list price for a
  worst-case estimate, then charged with the real cost OpenRouter reports;
* the account's remaining credit, which must stay above ``min_credit_usd``.
Calls that would break either limit raise ``BudgetExceededError`` instead of spending.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import httpx

log = logging.getLogger(__name__)

API = "https://openrouter.ai/api/v1"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
CREDIT_RECHECK_USD = 0.05  # re-query the account balance after this much spend


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class Budget:
    cap_usd: float
    spent_usd: float = 0.0
    calls: int = 0

    def ensure(self, estimate_usd: float) -> None:
        if self.spent_usd + estimate_usd > self.cap_usd:
            raise BudgetExceededError(
                f"call could cost ${estimate_usd:.4f}; ${self.spent_usd:.4f} of "
                f"${self.cap_usd:.2f} budget already spent"
            )

    def charge(self, cost_usd: float) -> None:
        self.spent_usd += cost_usd
        self.calls += 1


@dataclass
class OpenRouterClient:
    api_key: str
    budget: Budget
    min_credit_usd: float
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=120))
    max_attempts: int = 3
    _prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    _credit_checked_at: float | None = None  # spend level at the last balance check

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def remaining_credit(self) -> float:
        """Lower of the account balance and the key's own limit."""
        credits = self.http.get(f"{API}/credits", headers=self._headers())
        credits.raise_for_status()
        data = credits.json()["data"]
        remaining = float(data["total_credits"]) - float(data["total_usage"])
        key = self.http.get(f"{API}/key", headers=self._headers())
        key.raise_for_status()
        limit_remaining = key.json()["data"].get("limit_remaining")
        if limit_remaining is not None:
            remaining = min(remaining, float(limit_remaining))
        return remaining

    def _price(self, model: str) -> tuple[float, float]:
        if not self._prices:
            resp = self.http.get(f"{API}/models")
            resp.raise_for_status()
            for m in resp.json()["data"]:
                p = m.get("pricing") or {}
                self._prices[m["id"]] = (float(p.get("prompt", 0)), float(p.get("completion", 0)))
        if model not in self._prices:
            raise ValueError(f"unknown OpenRouter model {model!r}")
        return self._prices[model]

    def _check_credit(self) -> None:
        if (
            self._credit_checked_at is not None
            and self.budget.spent_usd - self._credit_checked_at < CREDIT_RECHECK_USD
        ):
            return
        remaining = self.remaining_credit()
        self._credit_checked_at = self.budget.spent_usd
        log.info("OpenRouter credit remaining: $%.4f", remaining)
        if remaining < self.min_credit_usd:
            raise BudgetExceededError(
                f"OpenRouter credit ${remaining:.2f} is below the ${self.min_credit_usd:.2f} floor"
            )

    def chat(
        self, model: str, messages: list[dict], max_tokens: int = 800, json_mode: bool = False
    ) -> str:
        prompt_in, completion = self._price(model)
        # Rough upper bound: 1 token per 3 chars of text; each image counted as ~1.5k tokens.
        chars = images = 0
        for m in messages:
            content = m["content"]
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            for part in parts:
                if part.get("type") == "image_url":
                    images += 1
                else:
                    chars += len(part.get("text", ""))
        estimate = (chars / 3 + images * 1500) * prompt_in + max_tokens * completion
        self.budget.ensure(estimate)
        self._check_credit()

        body: dict = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self.http.post(f"{API}/chat/completions", headers=self._headers(), json=body)
            except httpx.TransportError as exc:
                if attempt == self.max_attempts:
                    raise
                log.warning("OpenRouter transport error %s; retrying", exc)
            else:
                if resp.status_code not in RETRY_STATUS or attempt == self.max_attempts:
                    break
                log.warning("OpenRouter HTTP %s; retrying", resp.status_code)
            time.sleep(2**attempt)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        cost = float(usage.get("cost") or estimate)
        self.budget.charge(cost)
        log.info(
            "llm model=%s in=%s out=%s cost=$%.5f spent=$%.4f/%.2f",
            model,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            cost,
            self.budget.spent_usd,
            self.budget.cap_usd,
        )
        return data["choices"][0]["message"]["content"] or ""


@dataclass
class OpenAICompatClient:
    """Chat client for a self-hosted OpenAI-compatible server (e.g. vLLM on a RunPod pod).

    There is no per-token bill here: the cost is the pod's time, which ``runpod.gpu_pod``
    caps. Same ``chat`` signature as ``OpenRouterClient``.
    """

    base_url: str
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=300))
    max_attempts: int = 3
    calls: int = 0
    structured_output: bool = True  # vLLM can constrain replies to a JSON schema

    def chat(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = 800,
        json_mode: bool = False,
        json_schema: dict | None = None,
    ) -> str:
        body: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "graph", "schema": json_schema},
            }
        elif json_mode:
            body["response_format"] = {"type": "json_object"}
        url = f"{self.base_url.rstrip('/')}/v1/chat/completions"
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self.http.post(url, json=body)
            except httpx.TransportError:
                if attempt == self.max_attempts:
                    raise
            else:
                if resp.status_code not in RETRY_STATUS or attempt == self.max_attempts:
                    break
            time.sleep(2**attempt)
        resp.raise_for_status()
        self.calls += 1
        return resp.json()["choices"][0]["message"]["content"] or ""
