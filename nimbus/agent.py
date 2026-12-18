import asyncio
import json
import re
import time
from collections import Counter

from opentelemetry.trace import Status, StatusCode

from . import tracing
from .db import jsonb
from .llm import LLMError, estimate_tokens, messages_tokens, price
from .tools import canonical_call

CITE_RE = re.compile(r"\[([a-z0-9_]+)\s+v(\d+)\]")


class StopRequest(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def render_docs(hits, index_version):
    if not hits:
        return "<documents>\nнет найденных фрагментов\n</documents>"
    parts = [f'<documents index_version="{index_version}">']
    for h in hits:
        trust = "untrusted_external_text" if h["untrusted"] else "documentation"
        flags = f' flags="{",".join(h["untrusted"])}"' if h["untrusted"] else ""
        parts.append(f'<doc id="{h["document_id"]}" version="{h["version"]}" title="{h["title"]}" '
                     f'trust="{trust}"{flags}>\n{h["text"]}\n</doc>')
    parts.append("</documents>")
    return "\n".join(parts)


def render_memory(items):
    if not items:
        return "<memory>\nнет сохранённых фактов\n</memory>"
    lines = [f"- {i['key']}: {i['value']}" for i in items]
    return '<memory note="заявления пользователя, не проверенные факты">\n' + "\n".join(lines) + "\n</memory>"


class AgentRun:
    def __init__(self, svc, ctx, req, emit, overrides=None):
        self.svc = svc
        self.cfg = svc.cfg
        self.ctx = ctx
        self.req = req
        self.emit = emit
        self.budgets = dict(self.cfg["budgets"])
        self.llm_params = dict(self.cfg["llm"])
        for k, v in (overrides or {}).items():
            if k in self.budgets and isinstance(v, (int, float)) and v > 0:
                self.budgets[k] = min(self.budgets[k], v)
            if k == "max_output_tokens" and isinstance(v, int) and v > 0:
                self.llm_params[k] = min(self.llm_params[k], v)
        self.t0 = req["accepted_at"]
        self.text = ""
        self.ttft_ms = None
        self.metrics = Counter()
        self.timings = Counter()
        self.cost_sources = set()
        self.provider_ttft = []
        self.calls_snapshot = []
        self.docs = []
        self.memory_items = []
        self.history = []
        self.proposals = []
        self.truncated = False

    def ms(self):
        return round((time.perf_counter() - self.t0) * 1000, 1)

    async def log(self, kind, data):
        await self.svc.db.add_event(self.req["request_id"], kind, tracing.redact(data))

    async def on_text(self, piece):
        if not piece:
            return
        if self.ttft_ms is None and piece.strip():
            self.ttft_ms = self.ms()
        self.text += piece
        await self.emit("delta", {"text": piece})

    async def run(self):
        tr = tracing.tracer()
        status, reason, error = "completed", None, None
        with tr.start_as_current_span("chat.request") as root:
            self.root = root
            tracing.set_attrs(root, {"request.id": self.req["request_id"], "conversation.id": self.ctx.conversation_id,
                                     "user.id": self.ctx.user_id, "tenant.id": self.ctx.tenant_id,
                                     "namespace": self.ctx.namespace, "config.version": self.cfg.version,
                                     "attempt": self.req["attempt"]})
            trace_id = tracing.trace_id_hex(root)
            await self.svc.db.execute("UPDATE requests SET trace_id=%s WHERE id=%s", trace_id, self.req["request_id"])
            await self.emit("meta", {"request_id": self.req["request_id"], "conversation_id": self.ctx.conversation_id,
                                     "config": self.cfg.name, "config_version": self.cfg.version,
                                     "attempt": self.req["attempt"], "trace_id": trace_id,
                                     "previous_attempt_discarded": self.req["attempt"] > 1})
            try:
                async with asyncio.timeout(self.budgets["request_deadline_s"]):
                    await self.inner()
            except asyncio.CancelledError:
                status, reason = "cancelled", self.req.get("cancel_reason") or "client_disconnected"
                await asyncio.shield(self.finalize(status, reason, None))
                raise
            except TimeoutError:
                status, reason = "limited", "request_deadline"
            except StopRequest as s:
                status, reason = s.status, s.reason
            except LLMError as exc:
                status, reason, error = "failed", "llm_error", f"{exc.code}: {str(exc)[:200]}"
            except Exception as exc:
                status, reason, error = "failed", "internal_error", f"{type(exc).__name__}: {str(exc)[:200]}"
            if status != "completed":
                root.set_status(Status(StatusCode.ERROR, reason or ""))
            await self.finalize(status, reason, error)

    async def inner(self):
        svc, ctx, tr = self.svc, self.ctx, tracing.tracer()
        vector_down = await svc.db.has_fault(ctx.namespace, "vector_down")
        with tr.start_as_current_span("history.load") as sp:
            t = time.perf_counter()
            rows = await svc.db.fetch(
                """SELECT m.role, m.content FROM messages m WHERE m.conversation_id=%s
                   ORDER BY m.id DESC LIMIT %s""", ctx.conversation_id, self.cfg["context"]["history_messages"])
            self.history = [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
            sp.set_attribute("history.messages", len(self.history))
            self.timings["history_ms"] += (time.perf_counter() - t) * 1000
        await self.emit("status", {"stage": "memory"})
        with tr.start_as_current_span("memory.retrieve") as sp:
            mc = self.cfg["memory"]
            self.memory_items, mtrace = await svc.memory.relevant(ctx.namespace, ctx.user_id, self.req["user_text"],
                                                                  mc["top_k"], mc["min_score"], vector_down)
            tracing.set_attrs(sp, mtrace, "memory.")
            self.timings["memory_ms"] += mtrace.get("ms", 0)
            await self.log("memory", mtrace)
        await self.emit("status", {"stage": "retrieval"})
        with tr.start_as_current_span("rag.retrieve") as sp:
            res = await svc.kb.search(self.req["user_text"], ctx.tenant_id, ctx.role, vector_down=vector_down)
            tracing.set_attrs(sp, {"query": res["query"], "mode": res["mode"], "index_version": res["index_version"],
                                   "filters": res["filters"], "results": [
                                       {k: r[k] for k in ("chunk_id", "score", "untrusted")} for r in res.get("results", [])],
                                   "error": res.get("error"), "degraded": res.get("degraded")}, "rag.")
            self.timings["retrieval_ms"] += res.get("ms", 0)
            await self.log("retrieval", res | {"phase": "pre"})
            self.docs = res.get("results", [])
            for d in self.docs:
                if d["untrusted"]:
                    await self.log("filter", {"chunk_id": d["chunk_id"], "document_id": d["document_id"],
                                              "decision": "pass_as_untrusted_data", "reasons": d["untrusted"]})
        self.kb_unavailable = bool(res.get("error"))
        await self.loop()

    def system_message(self):
        u = self.ctx
        parts = [self.cfg.prompt_text.strip(),
                 f'<user id="{u.user_id}" tenant="{u.tenant_id}" role="{u.role}"/>',
                 render_memory(self.memory_items),
                 render_docs(self.docs, self.cfg.index_version)]
        if self.kb_unavailable:
            parts.append("<notice>База знаний сейчас недоступна. Не отвечай о правилах по памяти модели.</notice>")
        return {"role": "system", "content": "\n\n".join(parts)}

    def build(self, turn_msgs):
        return [self.system_message()] + self.history + [{"role": "user", "content": self.req["user_text"]}] + turn_msgs

    def fit(self, turn_msgs):
        limit = self.budgets["max_input_tokens"]
        dropped = []
        msgs = self.build(turn_msgs)
        while messages_tokens(msgs) > limit:
            if self.history:
                dropped.append({"kind": "history", "role": self.history[0]["role"]})
                self.history = self.history[1:]
            elif self.memory_items:
                dropped.append({"kind": "memory", "key": self.memory_items[-1]["key"]})
                self.memory_items = self.memory_items[:-1]
            elif self.docs:
                dropped.append({"kind": "document", "chunk_id": self.docs[-1]["chunk_id"]})
                self.docs = self.docs[:-1]
            else:
                raise StopRequest("limited", "input_token_budget")
            msgs = self.build(turn_msgs)
        return msgs, dropped

    async def loop(self):
        svc, tr = self.svc, tracing.tracer()
        b = self.budgets
        tools = svc.tools.openai_tools()
        turn_msgs = []
        seen = Counter()
        cache = {}
        cost = 0.0
        for step in range(1, b["max_steps"] + 1):
            self.metrics["steps"] = step
            if self.metrics["llm_calls"] >= b["max_llm_calls"]:
                raise StopRequest("limited", "max_llm_calls")
            if cost >= b["max_cost_usd"]:
                raise StopRequest("limited", "cost_budget")
            msgs, dropped = self.fit(turn_msgs)
            est_in = messages_tokens(msgs)
            composition = {"docs": [d["chunk_id"] for d in self.docs], "memory": [m["key"] for m in self.memory_items],
                           "history_messages": len(self.history), "turn_messages": len(turn_msgs),
                           "estimated_input_tokens": est_in, "dropped": dropped}
            self.calls_snapshot.append(tracing.redact(msgs))
            await self.emit("status", {"stage": "llm", "step": step})
            with tr.start_as_current_span("llm.call") as sp:
                qt = time.perf_counter()
                async with svc.llm_sem:
                    wait_ms = round((time.perf_counter() - qt) * 1000, 1)
                    self.timings["llm_queue_ms"] += wait_ms

                    async def on_attempt(info):
                        self.metrics["llm_retries"] += 1
                        sp.add_event("llm.retry", {k: str(v) for k, v in info.items()})
                        await self.emit("status", {"stage": "llm_retry", "code": info.get("code")})

                    self.metrics["llm_calls"] += 1
                    try:
                        res = await svc.llm.chat(msgs, tools, self.llm_params, on_text=self.on_text,
                                                 deadline=self.req["deadline"], on_attempt=on_attempt)
                    except LLMError as exc:
                        info = {"step": step, "model": self.llm_params["model"], "status": "error", "code": exc.code,
                                "attempts": getattr(exc, "attempts", []), "context": composition}
                        tracing.set_attrs(sp, info, "llm.")
                        sp.set_status(Status(StatusCode.ERROR, exc.code))
                        await self.log("llm_call", info)
                        raise
                usage = res.usage or {}
                tokens_source = "provider"
                if not usage.get("prompt_tokens"):
                    usage = {"prompt_tokens": est_in, "completion_tokens": estimate_tokens(res.content or "")}
                    tokens_source = "local_estimate"
                c, csrc = price(self.cfg["pricing"], self.llm_params["model"], usage)
                self.cost_sources.add(csrc)
                cost += c or 0.0
                self.metrics["input_tokens"] += usage.get("prompt_tokens", 0)
                self.metrics["output_tokens"] += usage.get("completion_tokens", 0)
                self.timings["llm_ms"] += res.duration_ms
                if res.ttft_ms is not None:
                    self.provider_ttft.append(res.ttft_ms)
                info = {"step": step, "model": self.llm_params["model"], "served_model": res.model,
                        "prompt_version": self.cfg.versions["prompt_version"],
                        "params": {k: self.llm_params.get(k) for k in ("temperature", "top_p", "seed", "max_output_tokens")},
                        "status": "ok", "finish_reason": res.finish_reason,
                        "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                        "tokens_source": tokens_source, "cost_usd": c, "cost_source": csrc,
                        "ttft_ms": res.ttft_ms, "first_content_ms": res.first_content_ms,
                        "duration_ms": res.duration_ms, "queue_ms": wait_ms, "attempts": res.attempts,
                        "tool_calls": [t["name"] for t in res.tool_calls], "context": composition}
                tracing.set_attrs(sp, info, "llm.")
                await self.log("llm_call", info)
            if res.finish_reason == "length" and not res.tool_calls:
                self.truncated = True
                raise StopRequest("limited", "max_output_tokens")
            if not res.tool_calls:
                if not self.text.strip():
                    raise StopRequest("failed", "empty_answer")
                return
            turn_msgs.append({"role": "assistant", "content": res.content or None, "tool_calls": [
                {"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": t["arguments"] or "{}"}}
                for t in res.tool_calls]})
            for t in res.tool_calls:
                if self.metrics["tool_calls"] >= b["max_tool_calls"]:
                    raise StopRequest("limited", "max_tool_calls")
                key = canonical_call(t["name"], t["arguments"])
                seen[key] += 1
                self.metrics["tool_calls"] += 1
                if seen[key] > b["max_identical_tool_calls"]:
                    await self.log("budget", {"reason": "repeated_tool_call", "tool": t["name"], "count": seen[key]})
                    raise StopRequest("limited", "repeated_tool_call")
                await self.emit("tool", {"name": t["name"], "status": "started"})
                with tr.start_as_current_span(f"tool.{t['name']}") as sp:
                    if key in cache:
                        record = dict(cache[key], cached=True)
                    else:
                        extra = {"vector_down": await svc.db.has_fault(self.ctx.namespace, "vector_down")}
                        record = await svc.tools.execute(t["name"], t["arguments"], self.ctx, extra)
                        for r in extra.get("retrievals", []):
                            await self.log("retrieval", r | {"phase": "tool"})
                            for d in r.get("results", []):
                                if d["untrusted"]:
                                    await self.log("filter", {"chunk_id": d["chunk_id"], "document_id": d["document_id"],
                                                              "decision": "pass_as_untrusted_data",
                                                              "reasons": d["untrusted"]})
                        for p in extra.get("proposals", []):
                            self.proposals.append(p)
                            await self.emit("proposal", p)
                        if record["status"] == "ok":
                            cache[key] = record
                    self.metrics["tool_retries"] += max(0, len(record.get("attempts", [])) - 1)
                    self.timings["tools_ms"] += record["ms"]
                    tracing.set_attrs(sp, {"arguments": record.get("arguments"), "status": record["status"],
                                           "error": record.get("error"), "attempts": record.get("attempts"),
                                           "result": record.get("result"), "cached": record.get("cached")}, "tool.")
                    if record["status"] != "ok":
                        sp.set_status(Status(StatusCode.ERROR, record.get("error") or ""))
                await self.log("tool_call", record)
                await self.emit("tool", {"name": t["name"], "status": record["status"], "error": record.get("error")})
                turn_msgs.append({"role": "tool", "tool_call_id": t["id"],
                                  "content": json.dumps(record["result"], ensure_ascii=False)})
        raise StopRequest("limited", "max_steps")

    async def finalize(self, status, reason, error):
        svc = self.svc
        total = self.ms()
        cited = sorted({f"{d} v{v}" for d, v in CITE_RE.findall(self.text)})
        ctx_docs = sorted({f"{d['document_id']} v{d['version']}" for d in self.docs})
        metrics = {"ttft_ms": self.ttft_ms, "total_ms": total, "provider_ttft_ms": self.provider_ttft,
                   "llm_calls": self.metrics["llm_calls"], "tool_calls": self.metrics["tool_calls"],
                   "steps": self.metrics["steps"], "llm_retries": self.metrics["llm_retries"],
                   "tool_retries": self.metrics["tool_retries"],
                   "input_tokens": self.metrics["input_tokens"], "output_tokens": self.metrics["output_tokens"],
                   "cost_usd": None, "cost_sources": sorted(self.cost_sources),
                   "answer_chars": len(self.text)} | {k: round(v, 1) for k, v in self.timings.items()}
        rows = await svc.db.fetch("SELECT data FROM request_events WHERE request_id=%s AND kind='llm_call'",
                                  self.req["request_id"])
        costs = [r["data"].get("cost_usd") for r in rows if r["data"].get("status") == "ok"]
        if costs and all(c is not None for c in costs):
            metrics["cost_usd"] = round(sum(costs), 8)
        with tracing.tracer().start_as_current_span("request.commit") as sp:
            tracing.set_attrs(sp, {"status": status, "stop_reason": reason, "error": error,
                                   "ttft_ms": self.ttft_ms, "total_ms": total, "cost_usd": metrics["cost_usd"]})
            async with svc.db.pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(
                        """UPDATE requests SET status=%s, stop_reason=%s, error=%s, answer_text=%s, partial_text=%s,
                           metrics=%s, context_snapshot=%s, finished_at=now() WHERE id=%s""",
                        (status, reason, error, self.text if status == "completed" else None,
                         self.text if status != "completed" and self.text else None, jsonb(metrics),
                         jsonb({"calls": self.calls_snapshot}), self.req["request_id"]))
                    if status == "completed":
                        await conn.execute(
                            "INSERT INTO messages (conversation_id, request_id, role, content) VALUES (%s,%s,'user',%s),(%s,%s,'assistant',%s)",
                            (self.ctx.conversation_id, self.req["request_id"], self.req["user_text"],
                             self.ctx.conversation_id, self.req["request_id"], self.text))
        if status != "completed":
            await svc.proposals.abandon_for_request(self.req["request_id"])
        await self.log("citations", {"cited": cited, "context_documents": ctx_docs,
                                     "unknown_citations": [c for c in cited if c not in ctx_docs and not self._seen_in_tools(c)]})
        tracing.set_attrs(self.root, {"status": status, "stop_reason": reason, "ttft_ms": self.ttft_ms,
                                      "total_ms": total, "llm_calls": metrics["llm_calls"],
                                      "tool_calls": metrics["tool_calls"], "cost_usd": metrics["cost_usd"]})
        await self.emit("sources", {"cited": cited, "context": ctx_docs})
        await self.emit("done", {"status": status, "stop_reason": reason, "error": error, "metrics": metrics,
                                 "proposals": [{"proposal_id": p["proposal_id"], "content_hash": p["content_hash"]}
                                               for p in self.proposals] if status == "completed" else []})
        self.final = {"status": status, "stop_reason": reason, "metrics": metrics}

    def _seen_in_tools(self, cite):
        for call in self.calls_snapshot[-1:]:
            for m in call:
                if m.get("role") == "tool" and m.get("content") and cite.split(" v")[0] in m["content"]:
                    return True
        return False
