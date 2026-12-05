import httpx
import pytest

from lazarus.llm import Budget, BudgetExceededError, OpenRouterClient

MODEL = "openai/gpt-5.4-nano"


def test_chat_charges_reported_cost(llm, fake_openrouter):
    fake_openrouter.replies.append("hello")
    assert llm.chat(MODEL, [{"role": "user", "content": "hi"}]) == "hello"
    assert llm.budget.spent_usd == pytest.approx(0.0001)
    assert llm.budget.calls == 1


def test_budget_cap_blocks_call_before_sending(llm, fake_openrouter):
    llm.budget.spent_usd = 0.0999
    with pytest.raises(BudgetExceededError):
        llm.chat(MODEL, [{"role": "user", "content": "hi"}], max_tokens=4000)
    assert fake_openrouter.requests == []


def test_low_account_credit_blocks_call(fake_openrouter):
    fake_openrouter.credit = 0.20
    client = OpenRouterClient(
        "test",
        Budget(1.0),
        min_credit_usd=0.50,
        http=httpx.Client(transport=httpx.MockTransport(fake_openrouter.handler)),
    )
    with pytest.raises(BudgetExceededError, match="below"):
        client.chat(MODEL, [{"role": "user", "content": "hi"}])
    assert fake_openrouter.requests == []


def test_retries_on_rate_limit(monkeypatch, fake_openrouter):
    monkeypatch.setattr("lazarus.llm.time.sleep", lambda s: None)
    fake_openrouter.replies.append("ok")
    limited = [True]

    def handler(request):
        if request.url.path.endswith("/chat/completions") and limited.pop() if limited else False:
            return httpx.Response(429)
        return fake_openrouter.handler(request)

    client = OpenRouterClient(
        "test", Budget(1.0), 0.5, http=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert client.chat(MODEL, [{"role": "user", "content": "hi"}]) == "ok"
    assert limited == []


def test_openai_compat_client_posts_to_v1_chat_completions():
    import httpx

    from lazarus.llm import OpenAICompatClient

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = OpenAICompatClient(
        "http://pod:8000/", httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert client.chat("m", [{"role": "user", "content": "hi"}], json_mode=True) == "{}"
    assert str(seen[0].url) == "http://pod:8000/v1/chat/completions"
    assert b'"json_object"' in seen[0].content and client.calls == 1


def test_openai_compat_client_sends_a_json_schema_when_given():
    import json

    import httpx

    from lazarus.extraction import GRAPH_SCHEMA, extract_graph
    from lazarus.llm import OpenAICompatClient

    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        reply = '{"entities": [], "relations": []}'
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatClient("http://pod:8000", http)
    assert extract_graph("x" * 20_000, client, "m") == ([], [])
    fmt = seen[0]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["schema"] == GRAPH_SCHEMA
    assert len(seen[0]["messages"][0]["content"]) < 14_000  # long chunks are trimmed
