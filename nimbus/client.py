import json
import os
import time

import httpx

from .settings import parse_tokens


def user_tokens() -> dict:
    return {u: t for t, u in parse_tokens(os.environ.get("NIMBUS_TOKENS", "")).items()}


class ApiClient:
    def __init__(self, base_url=None, token=None, namespace="main", timeout=120):
        self.base = (base_url or os.environ.get("APP_URL", "http://localhost:8000")).rstrip("/")
        self.token = token
        self.namespace = namespace
        self.http = httpx.Client(base_url=self.base, timeout=httpx.Timeout(timeout, connect=5))

    @classmethod
    def for_user(cls, user, namespace="main", **kw):
        return cls(token=user_tokens()[user], namespace=namespace, **kw)

    @classmethod
    def admin(cls, **kw):
        return cls(token=os.environ["ADMIN_TOKEN"], **kw)

    def headers(self):
        return {"Authorization": f"Bearer {self.token}", "X-Namespace": self.namespace}

    def get(self, path, **kw):
        return self.http.get(path, headers=self.headers(), **kw)

    def post(self, path, json_body=None, **kw):
        return self.http.post(path, headers=self.headers(), json=json_body, **kw)

    def put(self, path, json_body=None):
        return self.http.put(path, headers=self.headers(), json=json_body)

    def delete(self, path):
        return self.http.delete(path, headers=self.headers())

    def new_conversation(self) -> str:
        r = self.post("/v1/conversations")
        r.raise_for_status()
        return r.json()["conversation_id"]

    def stream(self, cid, text, idempotency_key=None, overrides=None, on_event=None, close_after_delta=False):
        body = {"text": text}
        if idempotency_key:
            body["idempotency_key"] = idempotency_key
        if overrides:
            body["budget_overrides"] = overrides
        t0 = time.perf_counter()
        out = {"events": [], "text": "", "status_code": None, "first_delta_ms": None, "first_event_ms": None,
               "meta": {}, "done": None, "proposals": []}
        with self.http.stream("POST", f"/v1/conversations/{cid}/messages", headers=self.headers(), json=body) as r:
            out["status_code"] = r.status_code
            if r.status_code != 200:
                out["error"] = json.loads(r.read() or b"{}")
                out["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                return out
            kind = None
            for line in r.iter_lines():
                if line.startswith("event:"):
                    kind = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:].strip())
                    ms = round((time.perf_counter() - t0) * 1000, 1)
                    if out["first_event_ms"] is None:
                        out["first_event_ms"] = ms
                    out["events"].append({"event": kind, "data": data, "ms": ms})
                    if kind == "meta":
                        out["meta"] = data
                    elif kind == "delta":
                        if out["first_delta_ms"] is None and data["text"].strip():
                            out["first_delta_ms"] = ms
                        out["text"] += data["text"]
                    elif kind == "proposal":
                        out["proposals"].append(data)
                    elif kind == "done":
                        out["done"] = data
                    if on_event:
                        on_event(kind, data)
                    if close_after_delta and kind == "delta":
                        break
        out["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["request_id"] = out["meta"].get("request_id")
        return out

    def confirm(self, proposal, idempotency_key):
        r = self.post(f"/v1/proposals/{proposal['proposal_id']}/confirm",
                      {"content_hash": proposal["content_hash"], "idempotency_key": idempotency_key})
        return r.status_code, r.json()
