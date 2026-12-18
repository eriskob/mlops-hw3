import asyncio
import json
import random
import time
from dataclasses import dataclass, field

import httpx


class LLMError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False, status: int | None = None,
                 retry_after: float | None = None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after


@dataclass
class LLMResult:
    content: str = ""
    tool_calls: list = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    ttft_ms: float | None = None
    first_content_ms: float | None = None
    duration_ms: float = 0.0
    attempts: list = field(default_factory=list)
    model: str | None = None


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.2))


def messages_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += 4 + estimate_tokens(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            total += estimate_tokens(json.dumps(tc, ensure_ascii=False))
    return total


def price(pricing: dict, model: str, usage: dict) -> tuple[float | None, str]:
    if usage.get("cost") is not None:
        return float(usage["cost"]), "provider_reported"
    p = (pricing.get("models") or {}).get(model)
    if not p or usage.get("prompt_tokens") is None:
        return None, "no_price_or_usage"
    cost = usage["prompt_tokens"] * p["input_per_mtok"] / 1e6 + usage.get("completion_tokens", 0) * p["output_per_mtok"] / 1e6
    return cost, "estimated_from_price_table"


class OpenAICompatLLM:
    def __init__(self, base_url: str, api_key: str, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        headers = {"X-Title": "nimbus-support-hw"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.AsyncClient(transport=transport, headers=headers)

    async def close(self):
        await self.client.aclose()

    async def models(self) -> dict:
        r = await self.client.get(f"{self.base_url}/models", timeout=10)
        return {"status": r.status_code, "ids": [m.get("id") for m in (r.json().get("data") or [])] if r.is_success else []}

    async def chat(self, messages, tools, params: dict, on_text=None, deadline: float | None = None,
                   on_attempt=None) -> LLMResult:
        cfg = params
        if not self.api_key:
            raise LLMError("not_configured", "LLM_API_KEY is empty")
        attempts = []
        last_exc = None
        for attempt in range(cfg.get("max_retries", 2) + 1):
            streamed = {"any": False}
            t0 = time.perf_counter()
            try:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.5:
                    raise LLMError("deadline", "request deadline reached before LLM call")
                timeout = cfg.get("timeout_s", 40) if remaining is None else min(cfg.get("timeout_s", 40), remaining)
                async with asyncio.timeout(timeout):
                    res = await self._once(messages, tools, cfg, on_text, streamed, t0)
                res.attempts = attempts + [{"attempt": attempt + 1, "status": "ok",
                                            "ms": round((time.perf_counter() - t0) * 1000, 1)}]
                return res
            except TimeoutError:
                last_exc = LLMError("timeout", "LLM call timed out", retryable=True)
            except LLMError as exc:
                last_exc = exc
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = LLMError("transport", f"{type(exc).__name__}: {exc}"[:300], retryable=True)
            info = {"attempt": attempt + 1, "status": "error", "code": last_exc.code, "http": last_exc.status,
                    "ms": round((time.perf_counter() - t0) * 1000, 1), "streamed": streamed["any"]}
            attempts.append(info)
            if on_attempt:
                await on_attempt(info)
            if streamed["any"]:
                last_exc.code = "stream_interrupted"
                break
            if not last_exc.retryable or attempt >= cfg.get("max_retries", 2):
                break
            wait = last_exc.retry_after if last_exc.retry_after is not None else \
                cfg.get("retry_base_s", 1.0) * (2 ** attempt) * (0.8 + random.random() * 0.4)
            wait = min(wait, cfg.get("retry_max_s", 10))
            if deadline is not None and time.monotonic() + wait >= deadline - 1:
                last_exc = LLMError("deadline", f"no time left for retry after {last_exc.code}")
                break
            await asyncio.sleep(wait)
        last_exc.attempts = attempts
        raise last_exc

    async def _once(self, messages, tools, cfg, on_text, streamed, t0) -> LLMResult:
        body = {"model": cfg["model"], "messages": messages, "stream": True,
                "temperature": cfg.get("temperature", 0.2), "top_p": cfg.get("top_p", 1.0),
                "max_tokens": cfg.get("max_output_tokens", 700),
                "stream_options": {"include_usage": True}}
        if cfg.get("seed") is not None:
            body["seed"] = cfg["seed"]
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(cfg.get("extra_body") or {})
        timeout = httpx.Timeout(cfg.get("timeout_s", 40), connect=cfg.get("connect_timeout_s", 5))
        res = LLMResult(model=cfg["model"])
        calls: dict[int, dict] = {}
        async with self.client.stream("POST", f"{self.base_url}/chat/completions", json=body, timeout=timeout) as r:
            if r.status_code != 200:
                text = (await r.aread()).decode("utf-8", "replace")[:300]
                ra = r.headers.get("retry-after")
                retry_after = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
                retryable = r.status_code in (408, 409, 425, 429) or r.status_code >= 500
                code = "rate_limited" if r.status_code == 429 else f"http_{r.status_code}"
                raise LLMError(code, text, retryable=retryable, status=r.status_code, retry_after=retry_after)
            async for line in r.aiter_lines():
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("error"):
                    err = obj["error"]
                    code = err.get("code")
                    raise LLMError(f"provider_{code}", str(err.get("message"))[:300],
                                   retryable=code in (429, 500, 502, 503, 504, "rate_limit_exceeded"),
                                   status=code if isinstance(code, int) else None)
                if obj.get("usage"):
                    res.usage = obj["usage"]
                if obj.get("model"):
                    res.model = obj["model"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if res.ttft_ms is None and (delta.get("content") or delta.get("tool_calls")):
                        res.ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
                    if delta.get("content"):
                        if res.first_content_ms is None:
                            res.first_content_ms = round((time.perf_counter() - t0) * 1000, 1)
                        res.content += delta["content"]
                        if on_text:
                            streamed["any"] = True
                            await on_text(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    if ch.get("finish_reason"):
                        res.finish_reason = ch["finish_reason"]
        res.tool_calls = [calls[i] | {"id": calls[i]["id"] or f"call_{i}"} for i in sorted(calls)]
        res.duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        return res


class ScriptedLLM:
    def __init__(self, script=None, delay: float = 0.0, chunk: int = 12):
        self.script = script
        self.delay = delay
        self.chunk = chunk
        self.calls = []

    async def close(self):
        pass

    async def models(self):
        return {"status": 200, "ids": ["scripted"]}

    async def chat(self, messages, tools, params, on_text=None, deadline=None, on_attempt=None) -> LLMResult:
        self.calls.append({"messages": messages, "tools": tools})
        t0 = time.perf_counter()
        spec = self.script(messages, tools, len(self.calls)) if callable(self.script) else self.script.pop(0)
        if isinstance(spec, Exception):
            raise spec
        res = LLMResult(model="scripted")
        text = spec.get("text", "")
        for i in range(0, len(text), self.chunk):
            if self.delay:
                await asyncio.sleep(self.delay)
            piece = text[i:i + self.chunk]
            if res.ttft_ms is None:
                res.ttft_ms = res.first_content_ms = round((time.perf_counter() - t0) * 1000, 1)
            res.content += piece
            if on_text:
                await on_text(piece)
        res.tool_calls = [{"id": f"call_{i}", "name": n, "arguments": json.dumps(a, ensure_ascii=False)
                           if not isinstance(a, str) else a} for i, (n, a) in enumerate(spec.get("tools", []))]
        res.finish_reason = "tool_calls" if res.tool_calls else "stop"
        pt = messages_tokens(messages)
        res.usage = {"prompt_tokens": pt, "completion_tokens": estimate_tokens(text) if text else 5}
        res.duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        res.attempts = [{"attempt": 1, "status": "ok"}]
        return res
