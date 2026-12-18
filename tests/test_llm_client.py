import asyncio
import json
import time

import httpx
import pytest

from nimbus.llm import LLMError, OpenAICompatLLM, price

PARAMS = {"model": "m", "max_retries": 2, "retry_base_s": 0.01, "timeout_s": 2, "connect_timeout_s": 1,
          "max_output_tokens": 50}


def sse(*chunks, usage=None):
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    if usage:
        lines.append(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def ok_body():
    return sse({"choices": [{"delta": {"content": "При"}}]}, {"choices": [{"delta": {"content": "вет"},
                                                                            "finish_reason": "stop"}]},
               usage={"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0001})


def make(responses):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    return OpenAICompatLLM("http://llm", "k", transport=httpx.MockTransport(handler)), calls


def test_retry_after_429_then_success():
    llm, calls = make([httpx.Response(429, headers={"Retry-After": "0.05"}, text="slow down"),
                       httpx.Response(200, content=ok_body())])
    got = []

    async def on_text(t):
        got.append(t)

    res = asyncio.run(llm.chat([{"role": "user", "content": "x"}], [], PARAMS, on_text=on_text))
    assert res.content == "Привет" and "".join(got) == "Привет"
    assert [a["status"] for a in res.attempts] == ["error", "ok"]
    assert res.usage["cost"] == 0.0001
    assert calls[0]["stream"] is True and calls[0]["max_tokens"] == 50


def test_5xx_exhausts_retries():
    llm, calls = make([httpx.Response(503), httpx.Response(502), httpx.Response(500)])
    with pytest.raises(LLMError) as e:
        asyncio.run(llm.chat([{"role": "user", "content": "x"}], [], PARAMS))
    assert e.value.code == "http_500" and len(calls) == 3


def test_timeout_is_retryable_and_bounded():
    llm, calls = make([httpx.ReadTimeout("t"), httpx.ConnectTimeout("t"), httpx.ReadTimeout("t")])
    with pytest.raises(LLMError) as e:
        asyncio.run(llm.chat([{"role": "user", "content": "x"}], [], PARAMS))
    assert e.value.code == "transport" and len(calls) == 3


def test_non_retryable_400():
    llm, calls = make([httpx.Response(400, text="bad")])
    with pytest.raises(LLMError):
        asyncio.run(llm.chat([{"role": "user", "content": "x"}], [], PARAMS))
    assert len(calls) == 1


def test_mid_stream_error_is_not_retried_or_glued():
    broken = sse({"choices": [{"delta": {"content": "Начало"}}]}) .replace(b"data: [DONE]\n\n", b"") + \
        b'data: {"error": {"code": 502, "message": "upstream died"}}\n\n'
    llm, calls = make([httpx.Response(200, content=broken), httpx.Response(200, content=ok_body())])
    seen = []

    async def on_text(t):
        seen.append(t)

    with pytest.raises(LLMError) as e:
        asyncio.run(llm.chat([{"role": "user", "content": "x"}], [], PARAMS, on_text=on_text))
    assert e.value.code == "stream_interrupted" and len(calls) == 1 and seen == ["Начало"]


def test_deadline_stops_retries():
    llm, calls = make([httpx.Response(429, headers={"Retry-After": "5"}), httpx.Response(200, content=ok_body())])
    t0 = time.monotonic()
    with pytest.raises(LLMError) as e:
        asyncio.run(llm.chat([{"role": "user", "content": "x"}], [], PARAMS | {"retry_max_s": 10},
                             deadline=time.monotonic() + 2))
    assert e.value.code == "deadline" and time.monotonic() - t0 < 1.5


def test_tool_call_assembly():
    body = sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "get_",
                                                                                           "arguments": ""}}]}}]},
               {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "account",
                                                                               "arguments": "{}"}}]},
                             "finish_reason": "tool_calls"}]})
    llm, _ = make([httpx.Response(200, content=body)])
    res = asyncio.run(llm.chat([{"role": "user", "content": "x"}], [{"type": "function"}], PARAMS))
    assert res.tool_calls == [{"id": "c1", "name": "get_account", "arguments": "{}"}]


def test_price_sources():
    pricing = {"models": {"m": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}}
    assert price(pricing, "m", {"cost": 0.5}) == (0.5, "provider_reported")
    c, src = price(pricing, "m", {"prompt_tokens": 1000, "completion_tokens": 1000})
    assert abs(c - 0.003) < 1e-9 and src == "estimated_from_price_table"
    assert price(pricing, "x", {"prompt_tokens": 1})[1] == "no_price_or_usage"
