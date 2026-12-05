"""Ephemeral RunPod GPU pods for MinerU parsing, with spend guardrails.

A pod exists only inside ``mineru_pod()``. Guardrails, in order:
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
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import httpx

from lazarus.config import Settings

log = logging.getLogger(__name__)

GRAPHQL = "https://api.runpod.io/graphql"
POD_PREFIX = "lazarus-"
# Cheapest 16 GB+ cards (Dec 2026 community prices $0.16-0.22/hr), tried in this order.
GPU_TYPES = [
    "NVIDIA RTX A5000",
    "NVIDIA RTX A4000",
    "NVIDIA RTX A4500",
    "NVIDIA RTX 4000 Ada Generation",
    "NVIDIA GeForce RTX 3090",
]
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
PORT = 8000
PACKAGES = '"mineru[core]==3.4.5" six torch==2.8.0 torchvision==0.23.0'
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
LOG_PORT = 8001  # the pod serves its setup and MinerU logs here, for debugging
START_MARK = "=== container start"
FATAL_LOG_SIGNS = ("mineru-api: command not found", "Traceback (most recent call last)")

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

    def create_pod(self, spec: dict) -> dict:
        """Deploy on the first GPU type in ``GPU_TYPES`` that has capacity."""
        errors = []
        for gpu in GPU_TYPES:
            try:
                pod = self._gql(DEPLOY, {"input": {**spec, "gpuTypeId": gpu}})
            except RuntimeError as exc:
                errors.append(f"{gpu}: {exc}")
                continue
            if pod["podFindAndDeployOnDemand"]:
                return pod["podFindAndDeployOnDemand"]
        raise NoCapacityError("no GPU capacity: " + " | ".join(errors))

    def delete_pod(self, pod_id: str) -> None:
        try:
            self._gql(TERMINATE, {"id": pod_id})
        except RuntimeError as exc:
            if "not found" not in str(exc):  # already gone counts as terminated
                raise

    def pod_exists(self, pod_id: str) -> bool:
        return any(p.get("id") == pod_id for p in self.list_pods())


def pod_spec(name: str, max_minutes: float) -> dict:
    # The dead-man switch uses the pod-scoped key RunPod injects as RUNPOD_API_KEY.
    # libgl1/libglib2.0 are needed by OpenCV, which MinerU imports. uv resolves MinerU's
    # dependencies in seconds where pip backtracks for 10+ minutes; torch is pinned to a
    # CUDA 12.6 build because PyPI's default wheel targets CUDA 13, which needs a newer
    # driver than many community hosts have.
    # Logs are appended and every container start is marked, so a restart loop shows up
    # and only the latest attempt is judged.
    script = (
        "mkdir -p /logs; "
        f'echo "{START_MARK} $(date -u +%T)" | tee -a /logs/setup.log >> /logs/mineru.log; '
        f"(python -m http.server {LOG_PORT} -d /logs >/dev/null 2>&1 &); "
        f"(sleep {int(max_minutes * 60)}; runpodctl remove pod $RUNPOD_POD_ID) & "
        "{ apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0; "
        f"pip install -q uv && uv pip install --system --break-system-packages {PACKAGES} "
        f"--extra-index-url {TORCH_INDEX} --index-strategy unsafe-best-match; "
        '} >> /logs/setup.log 2>&1; echo "setup exit $?" >> /logs/setup.log; '
        f"MINERU_MODEL_SOURCE=huggingface mineru-api --host 0.0.0.0 --port {PORT} "
        ">> /logs/mineru.log 2>&1"
    )
    return {
        "name": name,
        "imageName": IMAGE,
        "cloudType": "COMMUNITY",
        "gpuCount": 1,
        "containerDiskInGb": 40,
        "volumeInGb": 0,
        "ports": f"{PORT}/http,{LOG_PORT}/http",
        "startSsh": False,
        "dockerArgs": f"bash -lc '{script}'",
    }


def pod_logs(http: httpx.Client, pod_id: str, tail: int = 3000) -> str:
    """The pod's setup and MinerU logs for its latest container start (empty if unreachable).

    Earlier starts are summarised by count: a restart loop means setup keeps failing.
    """
    out = []
    for name in ("setup.log", "mineru.log"):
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


def _latest_mineru_log(logs: str) -> str:
    return logs.split("--- mineru.log, latest start ---")[-1] if "mineru.log" in logs else ""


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
def mineru_pod(
    client: RunPodClient,
    settings: Settings,
    ready_timeout_s: float = 1200,
    poll_s: float = 10,
) -> Iterator[str]:
    """Start a MinerU API pod, yield its base URL, and always terminate it afterwards."""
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
        pod = client.create_pod(pod_spec(POD_PREFIX + secrets.token_hex(3), max_min))
        pod_id = pod["id"]
        cost_hr = float(pod.get("costPerHr") or cap_hr)
        log.info("pod %s created at $%.3f/hr (cap $%.2f)", pod_id, cost_hr, cap_hr)
        if cost_hr > cap_hr:
            raise PodGuardError(f"pod price ${cost_hr:.3f}/hr is over the ${cap_hr:.2f} cap")

        url = f"https://{pod_id}-{PORT}.proxy.runpod.net"
        deadline = started + min(ready_timeout_s, max_min * 60)
        last_log_check = started
        while True:
            try:  # /health is 200 + "healthy" only once mineru-api's task manager runs
                health = client.http.get(f"{url}/health", timeout=10)
                if health.status_code == 200 and health.json().get("status") == "healthy":
                    break
            except (httpx.HTTPError, ValueError):
                pass
            if time.monotonic() > deadline:
                logs = pod_logs(client.http, pod_id)
                raise PodGuardError(f"MinerU pod did not become ready in time\n{logs}")
            if time.monotonic() - last_log_check > 60:  # stop paying for a pod that broke
                last_log_check = time.monotonic()
                logs = pod_logs(client.http, pod_id)
                if any(sign in _latest_mineru_log(logs) for sign in FATAL_LOG_SIGNS):
                    raise PodGuardError(f"MinerU failed to start on the pod\n{logs}")
            time.sleep(poll_s)
        log.info("MinerU API ready at %s after %.0fs", url, time.monotonic() - started)
        yield url
    finally:
        if pod_id:
            teardown(client, pod_id)
            hours = (time.monotonic() - started) / 3600
            log.info("pod %s ran %.1f min, about $%.3f", pod_id, hours * 60, hours * cost_hr)
        if on_main:
            signal.signal(signal.SIGTERM, previous)


def cleanup_pods(client: RunPodClient) -> list[str]:
    """Terminate every pod whose name starts with ``lazarus-``."""
    removed = []
    for pod in client.list_pods():
        if str(pod.get("name", "")).startswith(POD_PREFIX):
            teardown(client, pod["id"])
            removed.append(pod["id"])
    return removed
