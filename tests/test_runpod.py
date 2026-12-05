import dataclasses
import json

import httpx
import pytest

from lazarus import runpod
from lazarus.runpod import PodGuardError, RunPodClient, cleanup_pods, mineru_pod


class FakeRunPod:
    """Fake RunPod GraphQL API plus the pod's MinerU /docs endpoint."""

    def __init__(self, balance=5.54, cost=0.16, ready_after=1, capacity=None):
        self.balance = balance
        self.cost = cost
        self.ready_after = ready_after
        self.capacity = capacity  # GPU types with free capacity; None means all
        self.pods: dict[str, dict] = {}
        self.created: list[dict] = []
        self.deleted: list[str] = []
        self.pod_log = "installing"

    def handler(self, request: httpx.Request) -> httpx.Response:
        if "-8001." in str(request.url):
            return httpx.Response(200, text=self.pod_log)
        if str(request.url).endswith("/health"):
            self.ready_after -= 1
            if self.ready_after > 0:  # proxy answers before mineru-api is up
                return httpx.Response(200, text="<html>starting</html>")
            return httpx.Response(200, json={"status": "healthy"})
        body = json.loads(request.content)
        query, variables = body["query"], body.get("variables") or {}
        if "gpuTypes" in query:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "gpuTypes": [
                            {
                                "id": g,
                                "communityPrice": 0.16 + 0.01 * i,
                                "securePrice": 0.25 + 0.3 * i,
                                "communityCloud": True,
                                "secureCloud": True,
                            }
                            for i, g in enumerate(runpod.GPU_TYPES)
                        ]
                    }
                },
            )
        if "clientBalance" in query:
            return httpx.Response(200, json={"data": {"myself": {"clientBalance": self.balance}}})
        if "podFindAndDeployOnDemand" in query:
            spec = variables["input"]
            if self.capacity is not None and spec["gpuTypeId"] not in self.capacity:
                return httpx.Response(200, json={"errors": [{"message": "no instances"}]})
            self.created.append(spec)
            pod = {
                "id": f"pod{len(self.created)}",
                "name": spec["name"],
                "costPerHr": self.cost,
                "desiredStatus": "RUNNING",
            }
            self.pods[pod["id"]] = pod
            return httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": pod}})
        if "podTerminate" in query:
            pod_id = variables["id"]
            self.deleted.append(pod_id)
            if self.pods.pop(pod_id, None) is None:
                return httpx.Response(200, json={"errors": [{"message": "pod not found"}]})
            return httpx.Response(200, json={"data": {"podTerminate": None}})
        return httpx.Response(200, json={"data": {"myself": {"pods": list(self.pods.values())}}})


@pytest.fixture
def fake():
    return FakeRunPod(ready_after=3)


@pytest.fixture
def client(fake, monkeypatch):
    monkeypatch.setattr(runpod.time, "sleep", lambda s: None)
    return RunPodClient("test", httpx.Client(transport=httpx.MockTransport(fake.handler)))


@pytest.fixture
def pod_settings(settings):
    return dataclasses.replace(
        settings, runpod_max_usd_per_hr=0.40, runpod_max_minutes=45, runpod_min_balance_usd=1.0
    )


def test_pod_is_terminated_after_use(fake, client, pod_settings):
    with mineru_pod(client, pod_settings) as url:
        assert url == "https://pod1-8000.proxy.runpod.net"
        assert "pod1" in fake.pods
    assert fake.deleted == ["pod1"] and fake.pods == {}
    spec = fake.created[0]
    assert spec["name"].startswith("lazarus-") and spec["gpuTypeId"] == runpod.GPU_TYPES[0]
    assert "runpodctl remove pod" in spec["dockerArgs"]  # dead-man switch


def test_falls_back_to_next_gpu_type(fake, client, pod_settings):
    fake.capacity = {runpod.GPU_TYPES[2]}
    with mineru_pod(client, pod_settings):
        pass
    assert [s["gpuTypeId"] for s in fake.created] == [runpod.GPU_TYPES[2]]
    assert fake.pods == {}


def test_teardown_treats_missing_pod_as_gone(fake, client):
    runpod.teardown(client, "never-existed")
    assert fake.deleted == ["never-existed"]


def test_pod_is_terminated_when_work_fails(fake, client, pod_settings):
    with pytest.raises(ValueError), mineru_pod(client, pod_settings):
        raise ValueError("parse failed")
    assert fake.pods == {}


def test_overpriced_pod_is_deleted_immediately(fake, client, pod_settings):
    fake.cost = 0.89
    with pytest.raises(PodGuardError, match="over"), mineru_pod(client, pod_settings):
        pass
    assert fake.deleted == ["pod1"] and fake.pods == {}


def test_low_balance_refuses_to_create(fake, client, pod_settings):
    fake.balance = 1.10  # worst case 0.40 * 0.75h = $0.30 would leave less than $1 reserve
    with pytest.raises(PodGuardError, match="balance"), mineru_pod(client, pod_settings):
        pass
    assert fake.created == []


def test_cleanup_removes_only_lazarus_pods(fake, client):
    fake.pods = {"a": {"id": "a", "name": "lazarus-x"}, "b": {"id": "b", "name": "other"}}
    assert cleanup_pods(client) == ["a"]
    assert list(fake.pods) == ["b"]


def test_pod_pins_the_mineru_version_the_client_speaks():
    # Newer MinerU releases replaced /file_parse with an async /v1/tasks API.
    args = runpod.pod_spec("lazarus-x", 45)["dockerArgs"]
    assert '"mineru[core]==3.4.5"' in args and "mineru-api" in args
    # uv, not pip (pip's resolver backtracked for 10+ minutes), and a CUDA 12 torch build.
    assert "uv pip install" in args and "torch==2.8.0" in args and "whl/cu126" in args


def test_pod_serves_its_logs_and_installs_opencv_deps():
    spec = runpod.pod_spec("lazarus-x", 45)
    assert spec["ports"] == "8000/http,8001/http,8002/http"
    assert "libgl1" in spec["dockerArgs"] and "/logs/setup.log" in spec["dockerArgs"]


def test_vllm_pod_serves_the_extraction_model_with_a_cuda12_torch():
    args = runpod.pod_spec("lazarus-x", 45, runpod.VLLM)["dockerArgs"]
    assert f"vllm serve {runpod.LLM_MODEL}" in args and "whl/cu128" in args
    assert f"vllm serve {runpod.EMBED_MODEL} --runner pooling" in args
    assert "transformers==4.57.6" in args  # vLLM 0.11 breaks on transformers 5
    # Both servers' output goes to the served log, not just the last command's.
    assert args.rstrip("'").endswith("; } >> /logs/service.log 2>&1")
    assert args.index(runpod.EMBED_MODEL) < args.index(runpod.LLM_MODEL)  # embedder first
    url = "https://abc-8000.proxy.runpod.net"
    assert runpod.port_url(url, runpod.EMBED_PORT) == "https://abc-8002.proxy.runpod.net"
    assert "mineru" not in args


def test_broken_pod_is_dropped_as_soon_as_its_log_shows_it(fake, client, pod_settings, monkeypatch):
    clock = iter(range(0, 10_000, 61))
    monkeypatch.setattr(runpod.time, "monotonic", lambda: next(clock))
    fake.ready_after = 10**6
    fake.pod_log = "=== container start 10:00\nbash: line 1: mineru-api: command not found"
    with pytest.raises(PodGuardError, match="failed to start"), mineru_pod(client, pod_settings):
        pass
    assert fake.pods == {} and fake.deleted == ["pod1"]


def test_stale_failure_from_an_earlier_container_start_is_ignored(fake, client, pod_settings):
    # First start failed; the second is still installing and then becomes healthy.
    fake.pod_log = (
        "=== container start 10:00\nbash: mineru-api: command not found\n"
        "=== container start 10:02\n"
    )
    with mineru_pod(client, pod_settings) as url:
        assert url.endswith(".proxy.runpod.net")
    logs = runpod.pod_logs(client.http, "pod1")
    assert "first of 2 starts" in logs


def test_secure_cloud_is_tried_when_community_is_full(fake, client, pod_settings):
    seen = []
    handler = fake.handler

    def community_full(request):
        if request.method != "POST":
            return handler(request)
        body = json.loads(request.content)
        spec = (body.get("variables") or {}).get("input")
        if spec and "podFindAndDeployOnDemand" in body["query"]:
            seen.append((spec["cloudType"], spec["gpuTypeId"]))
            if spec["cloudType"] == "COMMUNITY":
                return httpx.Response(200, json={"errors": [{"message": "no instances"}]})
        return handler(request)

    client.http = httpx.Client(transport=httpx.MockTransport(community_full))
    with mineru_pod(client, pod_settings):
        pass
    assert ("SECURE", runpod.GPU_TYPES[0]) in seen and fake.pods == {}


def test_only_offers_within_the_cap_are_requested(client):
    offers = client.offers(0.30)
    assert offers == sorted(offers) and all(price <= 0.30 for price, _, _ in offers)
    assert ("SECURE", runpod.GPU_TYPES[1]) not in [(c, g) for _, c, g in offers]  # $0.55
