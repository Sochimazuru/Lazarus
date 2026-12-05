"""Ephemeral RunPod GPU pods (MinerU parsing, vLLM extraction), with spend guardrails.

A pod exists only inside ``gpu_pod()`` (``mineru_pod()`` / ``llm_pod()``). Guardrails:
1. refuse to start unless the account balance covers the worst case (hourly cap x time
   cap) and still leaves ``runpod_min_balance_usd``;
2. only GPU types from ``GPU_TYPES``, and delete the pod at once if its price is over the cap;
3. a dead-man switch inside the pod removes it after the time cap, even if this process dies;
4. ``finally`` always deletes the pod and confirms it is gone (SIGTERM is turned into an
   exception so this still runs);
5. ``lazarus pods --cleanup`` removes any leftover ``lazarus-`` pod.
"""

from __future__ import annotations

import logging
import secrets
import signal
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import httpx

from lazarus.config import Settings

log = logging.getLogger(__name__)

GRAPHQL = "https://api.runpod.io/graphql"
POD_PREFIX = "lazarus-"
# Ampere/Ada cards with 16 GB+ (Blackwell needs newer CUDA builds than the pods install).
# Pods are requested cheapest first, by RunPod's listed price, on Community or Secure
# cloud, and only where that price is within the cap.
GPU_TYPES = [
    "NVIDIA RTX A5000",
    "NVIDIA RTX A4000",
    "NVIDIA RTX A4500",
    "NVIDIA RTX 4000 Ada Generation",
    "NVIDIA RTX 2000 Ada Generation",
    "NVIDIA GeForce RTX 3090",
    "NVIDIA GeForce RTX 3090 Ti",
    "NVIDIA GeForce RTX 4080",
    "NVIDIA GeForce RTX 4080 SUPER",
    "NVIDIA RTX A6000",
    "NVIDIA GeForce RTX 4090",
]
CLOUD_TYPES = ["COMMUNITY", "SECURE"]
PRICES = "query { gpuTypes { id communityPrice securePrice communityCloud secureCloud } }"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
PORT = 8000
LOG_PORT = 8001  # the pod serves its setup and service logs here, for debugging
EMBED_PORT = 8002  # vLLM pods also serve the embedding model here
START_MARK = "=== container start"
FATAL_LOG_SIGNS = (
    "command not found",
    "Traceback (most recent call last)",
    "error: unrecognized arguments",
    "error: argument",
)
# Open model for graph extraction on a pod; with the embedder it fits a 16 GB card.
LLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"  # must match the index's pinned embedding model
EMBED_DIM = 1024


@dataclass(frozen=True)
class PodRecipe:
    """What a pod installs and serves, and how to tell that the service is ready."""

    label: str
    setup: str  # shell commands; output goes to /logs/setup.log
    serve: str  # foreground command; output goes to /logs/service.log
    ready_path: str
    ready: Callable[[httpx.Response], bool]


# uv resolves these sets in seconds where pip backtracks for 10+ minutes. vLLM 0.11 does not
# cap transformers, so it is pinned below 5. torch is pinned to
# CUDA 12 builds: PyPI's default wheels target CUDA 13, which needs a newer driver than many
# community hosts have. libgl1/libglib2.0 are needed by OpenCV, which MinerU imports.
UV = "pip install -q uv && uv pip install --system --break-system-packages"
MINERU = PodRecipe(
    label="MinerU",
    setup=(
        "apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0; "
        f'{UV} "mineru[core]==3.4.5" six torch==2.8.0 torchvision==0.23.0 '
        "--extra-index-url https://download.pytorch.org/whl/cu126 "
        "--index-strategy unsafe-best-match"
    ),
    serve=f"MINERU_MODEL_SOURCE=huggingface mineru-api --host 0.0.0.0 --port {PORT}",
    ready_path="/health",  # 200 + "healthy" only once mineru-api's task manager runs
    ready=lambda r: r.status_code == 200 and r.json().get("status") == "healthy",
)
VLLM = PodRecipe(
    label="vLLM",
    setup=(
        "nvidia-smi; "
        f"{UV} vllm==0.11.0 torch==2.8.0 transformers==4.57.6 "
        "--extra-index-url https://download.pytorch.org/whl/cu128 "
        "--index-strategy unsafe-best-match"
    ),
    # The embedder starts first; the LLM then takes most of the memory still free.
    serve=(
        f"(vllm serve {EMBED_MODEL} --runner pooling --host 0.0.0.0 --port {EMBED_PORT} "
        "--max-model-len 2048 --gpu-memory-utilization 0.15 --enforce-eager &) ; "
        f"for i in $(seq 180); do curl -sf localhost:{EMBED_PORT}/health && break; sleep 5; done; "
        f"vllm serve {LLM_MODEL} --host 0.0.0.0 --port {PORT} --max-model-len 8192 "
        "--gpu-memory-utilization 0.70 --max-num-seqs 64"
    ),
    ready_path="/v1/models",
    ready=lambda r: r.status_code == 200 and LLM_MODEL in r.text,
)

DEPLOY = """mutation Deploy($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) { id name costPerHr desiredStatus }
}"""
TERMINATE = "mutation Terminate($id: String!) { podTerminate(input: {podId: $id}) }"
PODS = "query { myself { pods { id name desiredStatus costPerHr } } }"
BALANCE = "query { myself { clientBalance } }"


class PodGuardError(RuntimeError):
    pass


class NoCapacityError(RuntimeError):
    pass


class OverPriceError(NoCapacityError, PodGuardError):
    """A pod came up above the price cap; it is deleted at once and retried later."""


@dataclass
class RunPodClient:
    """Minimal RunPod GraphQL client: balance, list, deploy and terminate pods."""

    api_key: str
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=60))

    def _gql(self, query: str, variables: dict | None = None) -> dict:
        resp = self.http.post(
            GRAPHQL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"query": query, "variables": variables or {}},
        )
        resp.raise_for_status()
        body = resp.json()
        if body.get("errors"):
            raise RuntimeError("; ".join(e.get("message", "?") for e in body["errors"]))
        return body["data"]

    def balance(self) -> float:
        return float(self._gql(BALANCE)["myself"]["clientBalance"])

    def list_pods(self) -> list[dict]:
        return self._gql(PODS)["myself"]["pods"] or []

    def offers(self, max_usd_per_hr: float) -> list[tuple[float, str, str]]:
        """(listed price, cloud, GPU type) within the cap, cheapest first."""
        try:
            listing = {g["id"]: g for g in self._gql(PRICES)["gpuTypes"]}
        except (httpx.HTTPError, RuntimeError, KeyError) as exc:
            log.warning("price list unavailable (%s); trying GPU types in order", exc)
            return [(0.0, c, g) for c in CLOUD_TYPES for g in GPU_TYPES]
        offers = []
        for gpu in GPU_TYPES:
            g = listing.get(gpu) or {}
            for cloud, available, price in (
                ("COMMUNITY", g.get("communityCloud"), g.get("communityPrice")),
                ("SECURE", g.get("secureCloud"), g.get("securePrice")),
            ):
                if available and price and float(price) <= max_usd_per_hr:
                    offers.append((float(price), cloud, gpu))
        return sorted(offers)

    def create_pod(self, spec: dict, max_usd_per_hr: float = float("inf")) -> dict:
        """Deploy the cheapest listed offer within the cap that has free capacity."""
        errors = []
        for price, cloud, gpu in self.offers(max_usd_per_hr):
            try:
                pod = self._gql(DEPLOY, {"input": {**spec, "gpuTypeId": gpu, "cloudType": cloud}})
            except RuntimeError as exc:
                errors.append(f"{cloud} {gpu} ${price:.2f}: {str(exc)[:60]}")
                continue
            if pod["podFindAndDeployOnDemand"]:
                return pod["podFindAndDeployOnDemand"]
        raise NoCapacityError("no GPU capacity within the cap: " + " | ".join(errors))

    def delete_pod(self, pod_id: str) -> None:
        try:
            self._gql(TERMINATE, {"id": pod_id})
        except RuntimeError as exc:
            if "not found" not in str(exc):  # already gone counts as terminated
                raise

    def pod_exists(self, pod_id: str) -> bool:
        return any(p.get("id") == pod_id for p in self.list_pods())


def pod_spec(name: str, max_minutes: float, recipe: PodRecipe = MINERU) -> dict:
    # The dead-man switch uses the pod-scoped key RunPod injects as RUNPOD_API_KEY.
    # Logs are appended and every container start is marked, so a restart loop shows up
    # and only the latest attempt is judged.
    script = (
        "mkdir -p /logs; "
        f'echo "{START_MARK} $(date -u +%T)" | tee -a /logs/setup.log >> /logs/service.log; '
        f"(python -m http.server {LOG_PORT} -d /logs >/dev/null 2>&1 &); "
        f"(sleep {int(max_minutes * 60)}; runpodctl remove pod $RUNPOD_POD_ID) & "
        f"{{ {recipe.setup}; }} >> /logs/setup.log 2>&1; "
        'echo "setup exit $? at $(date -u +%T)" >> /logs/setup.log; '
        f"{{ {recipe.serve}; }} >> /logs/service.log 2>&1"
    )
    return {
        "name": name,
        "imageName": IMAGE,
        "cloudType": "COMMUNITY",
        "gpuCount": 1,
        "containerDiskInGb": 40,
        "volumeInGb": 0,
        "ports": f"{PORT}/http,{LOG_PORT}/http,{EMBED_PORT}/http",
        "startSsh": False,
        "dockerArgs": f"bash -lc '{script}'",
    }


def pod_logs(http: httpx.Client, pod_id: str, tail: int = 3000) -> str:
    """The pod's setup and service logs for its latest container start (empty if unreachable).

    Earlier starts are summarised by count: a restart loop means setup keeps failing.
    """
    out = []
    for name in ("setup.log", "service.log"):
        try:
            resp = http.get(f"https://{pod_id}-{LOG_PORT}.proxy.runpod.net/{name}", timeout=10)
        except httpx.HTTPError:
            continue
        if resp.status_code != 200:
            continue
        starts = resp.text.split(START_MARK)
        latest = starts[-1][-tail:]
        if name == "setup.log" and len(starts) > 2:
            first = starts[1][-tail:]
            out.append(f"--- setup.log, first of {len(starts) - 1} starts ---\n{first}")
        out.append(f"--- {name}, latest start ---\n{latest}")
    return "\n".join(out)


def _latest_service_log(logs: str) -> str:
    marker = "--- service.log, latest start ---"
    return logs.split(marker)[-1] if marker in logs else ""


def teardown(client: RunPodClient, pod_id: str, attempts: int = 5) -> None:
    for attempt in range(1, attempts + 1):
        try:
            client.delete_pod(pod_id)
            if not client.pod_exists(pod_id):
                log.info("pod %s terminated", pod_id)
                return
        except (httpx.HTTPError, RuntimeError) as exc:
            log.warning("delete pod %s failed (%s), attempt %d", pod_id, exc, attempt)
        time.sleep(2 * attempt)
    log.error("POD %s MAY STILL BE RUNNING: run `lazarus pods --cleanup` now", pod_id)


def _raise_on_sigterm(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


@contextmanager
def gpu_pod(
    client: RunPodClient,
    settings: Settings,
    recipe: PodRecipe,
    ready_timeout_s: float = 1200,
    poll_s: float = 10,
) -> Iterator[str]:
    """Start a pod for ``recipe``, yield its base URL, and always terminate it afterwards."""
    cap_hr, max_min = settings.runpod_max_usd_per_hr, settings.runpod_max_minutes
    worst_case = cap_hr * max_min / 60
    balance = client.balance()
    if balance - worst_case < settings.runpod_min_balance_usd:
        raise PodGuardError(
            f"RunPod balance ${balance:.2f} cannot cover the worst case ${worst_case:.2f} "
            f"and keep ${settings.runpod_min_balance_usd:.2f} in reserve"
        )

    on_main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _raise_on_sigterm) if on_main else None
    pod_id = None
    started = time.monotonic()
    cost_hr = cap_hr
    try:
        pod = client.create_pod(
            pod_spec(POD_PREFIX + secrets.token_hex(3), max_min, recipe), max_usd_per_hr=cap_hr
        )
        pod_id = pod["id"]
        cost_hr = float(pod.get("costPerHr") or cap_hr)
        log.info("%s pod %s created at $%.3f/hr (cap $%.2f)", recipe.label, pod_id, cost_hr, cap_hr)
        if cost_hr > cap_hr:  # listed and actual price can differ; never keep an over-cap pod
            raise OverPriceError(f"pod price ${cost_hr:.3f}/hr is over the ${cap_hr:.2f} cap")

        url = f"https://{pod_id}-{PORT}.proxy.runpod.net"
        deadline = started + min(ready_timeout_s, max_min * 60)
        last_log_check = started
        while True:
            try:
                if recipe.ready(client.http.get(f"{url}{recipe.ready_path}", timeout=10)):
                    break
            except (httpx.HTTPError, ValueError):
                pass
            if time.monotonic() > deadline:
                logs = pod_logs(client.http, pod_id)
                raise PodGuardError(f"{recipe.label} pod did not become ready in time\n{logs}")
            if time.monotonic() - last_log_check > 60:  # stop paying for a pod that broke
                last_log_check = time.monotonic()
                logs = pod_logs(client.http, pod_id)
                if any(sign in _latest_service_log(logs) for sign in FATAL_LOG_SIGNS):
                    raise PodGuardError(f"{recipe.label} failed to start on the pod\n{logs}")
            time.sleep(poll_s)
        log.info("%s ready at %s after %.0fs", recipe.label, url, time.monotonic() - started)
        yield url
    finally:
        if pod_id:
            teardown(client, pod_id)
            hours = (time.monotonic() - started) / 3600
            log.info("pod %s ran %.1f min, about $%.3f", pod_id, hours * 60, hours * cost_hr)
        if on_main:
            signal.signal(signal.SIGTERM, previous)


def mineru_pod(client: RunPodClient, settings: Settings, **kwargs):
    """A MinerU API pod (``mineru-api``); yields its base URL."""
    return gpu_pod(client, settings, MINERU, **kwargs)


def llm_pod(client: RunPodClient, settings: Settings, **kwargs):
    """vLLM servers for ``LLM_MODEL`` and ``EMBED_MODEL``; yields the LLM's base URL.

    Installing vLLM and downloading ~9 GB of weights takes longer than MinerU, so the
    readiness wait is longer; the pod's time cap still applies.
    """
    kwargs.setdefault("ready_timeout_s", 1800)
    return gpu_pod(client, settings, VLLM, **kwargs)


def port_url(url: str, port: int) -> str:
    """The proxy URL of another port on the same pod."""
    return url.replace(f"-{PORT}.proxy", f"-{port}.proxy")


def cleanup_pods(client: RunPodClient) -> list[str]:
    """Terminate every pod whose name starts with ``lazarus-``."""
    removed = []
    for pod in client.list_pods():
        if str(pod.get("name", "")).startswith(POD_PREFIX):
            teardown(client, pod["id"])
            removed.append(pod["id"])
    return removed
