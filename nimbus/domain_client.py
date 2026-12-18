import asyncio
import time

import httpx


class ToolError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status = status

    def as_dict(self):
        return {"error": {"code": self.code, "message": str(self)}}


class DomainClient:
    def __init__(self, base_url: str, admin_token: str = "", transport=None):
        self.client = httpx.AsyncClient(base_url=base_url, transport=transport)
        self.admin_token = admin_token

    async def close(self):
        await self.client.aclose()

    async def _call(self, method, path, token, ns, timeout, json=None, headers=None):
        h = {"Authorization": f"Bearer {token}", "X-Namespace": ns}
        h.update(headers or {})
        try:
            r = await self.client.request(method, path, json=json, headers=h, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise ToolError("timeout", f"domain timeout: {type(exc).__name__}", retryable=True)
        except (httpx.TransportError, httpx.RemoteProtocolError) as exc:
            raise ToolError("connection_lost", f"domain connection error: {type(exc).__name__}", retryable=True)
        if r.status_code >= 500:
            raise ToolError("upstream_error", f"domain returned {r.status_code}", retryable=True, status=r.status_code)
        try:
            data = r.json()
        except ValueError:
            raise ToolError("bad_response", "domain returned non-json", status=r.status_code)
        if r.status_code >= 400:
            err = data.get("detail") if isinstance(data.get("detail"), dict) else {"code": "error", "message": str(data)}
            raise ToolError(err.get("code", "error"), err.get("message", ""), status=r.status_code)
        return data, r.headers

    async def call(self, method, path, token, ns, timeout=5.0, retries=2, deadline=None, json=None, headers=None,
                   attempts_log=None):
        last = None
        for attempt in range(retries + 1):
            t0 = time.perf_counter()
            if deadline is not None and time.monotonic() >= deadline:
                raise ToolError("deadline", "request deadline reached")
            t = timeout if deadline is None else max(0.5, min(timeout, deadline - time.monotonic()))
            try:
                data, hdrs = await self._call(method, path, token, ns, t, json=json, headers=headers)
                if attempts_log is not None:
                    attempts_log.append({"attempt": attempt + 1, "status": "ok",
                                         "ms": round((time.perf_counter() - t0) * 1000, 1),
                                         "replay": hdrs.get("idempotent-replay") == "true"})
                return data
            except ToolError as exc:
                last = exc
                if attempts_log is not None:
                    attempts_log.append({"attempt": attempt + 1, "status": "error", "code": exc.code,
                                         "http": exc.status, "ms": round((time.perf_counter() - t0) * 1000, 1)})
                if not exc.retryable or attempt >= retries:
                    raise
                await asyncio.sleep(min(0.3 * (2 ** attempt), 2.0))
        raise last

    async def me(self, token, ns):
        data, _ = await self._call("GET", "/v1/me", token, ns, 5.0)
        return data

    async def ping(self):
        r = await self.client.get("/health", timeout=3)
        return r.status_code == 200

    async def admin(self, method, path, json=None):
        r = await self.client.request(method, path, json=json, timeout=10,
                                      headers={"Authorization": f"Bearer {self.admin_token}"})
        r.raise_for_status()
        return r.json()
