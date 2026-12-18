import asyncio
import contextlib
import json
import os
import time
import uuid
from dataclasses import dataclass

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from psycopg.errors import UniqueViolation
from pydantic import BaseModel, Field

from . import tracing
from .agent import AgentRun
from .db import Database, jsonb
from .domain_client import DomainClient, ToolError
from .embeddings import get_embedder
from .knowledge import KnowledgeBase, read_jsonl
from .llm import OpenAICompatLLM
from .memory import MemoryError_, MemoryStore
from .proposals import ConfirmError, Proposals
from .settings import NAMESPACE_RE, Env, load_config, sha
from .tools import RequestContext, ToolRegistry
from .vectorstore import VectorStore

BOOT_ID = str(uuid.uuid4())


@dataclass
class Services:
    cfg: object
    env: Env
    db: Database
    vs: VectorStore
    kb: KnowledgeBase
    memory: MemoryStore
    domain: DomainClient
    proposals: Proposals
    tools: ToolRegistry
    llm: object
    llm_sem: asyncio.Semaphore
    req_sem: asyncio.Semaphore


class MessageIn(BaseModel):
    text: str = Field(min_length=1)
    idempotency_key: str | None = Field(default=None, min_length=4, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    budget_overrides: dict | None = None


class MemoryIn(BaseModel):
    key: str
    value: str


class MemoryUpdate(BaseModel):
    value: str


class ConfirmIn(BaseModel):
    content_hash: str
    idempotency_key: str


class FaultIn(BaseModel):
    kind: str
    count: int = 1


def err(status, code, message, **extra):
    return HTTPException(status, {"code": code, "message": message} | extra)


async def build_services(cfg=None, env=None, llm=None) -> Services:
    env = env or Env.from_os()
    cfg = cfg or load_config(os.environ.get("APP_CONFIG", "baseline"))
    tracing.setup("nimbus-agent", env.otlp_endpoint)
    db = Database(env.database_url)
    await db.open()
    embedder = get_embedder(cfg["retrieval"]["embed_model"])
    dim = await asyncio.to_thread(embedder.warmup)
    vs = VectorStore(env.qdrant_url, env.collection_prefix)
    try:
        await vs.ensure(dim)
    except Exception:
        pass
    kb = KnowledgeBase(db, vs, embedder, cfg["retrieval"], cfg.index_version)
    memory = MemoryStore(db, vs, embedder)
    domain = DomainClient(env.domain_url, env.admin_token)
    proposals = Proposals(db, domain, cfg)
    tools = ToolRegistry(cfg.tools_spec, cfg, kb, domain, proposals)
    llm = llm or OpenAICompatLLM(env.llm_base_url, env.llm_api_key)
    b = cfg["budgets"]
    return Services(cfg, env, db, vs, kb, memory, domain, proposals, tools, llm,
                    asyncio.Semaphore(b["max_concurrent_llm"]), asyncio.Semaphore(b["max_concurrent_requests"]))


async def recover_interrupted(db) -> int:
    n = await db.execute(
        """UPDATE requests SET status='failed', stop_reason='interrupted_by_restart', finished_at=now()
           WHERE status='running'""")
    await db.execute(
        """UPDATE proposals SET status='abandoned' WHERE status='pending' AND request_id IN
           (SELECT id FROM requests WHERE stop_reason='interrupted_by_restart')""")
    return n


def create_app(services_factory=None) -> FastAPI:
    running: dict[str, asyncio.Task] = {}
    cancel_reasons: dict[str, str] = {}

    @contextlib.asynccontextmanager
    async def lifespan(app):
        app.state.svc = await (services_factory() if services_factory else build_services())
        svc = app.state.svc
        app.state.recovered = await recover_interrupted(svc.db)
        yield
        for t in list(running.values()):
            t.cancel()
        tracing.shutdown()
        await svc.llm.close()
        await svc.domain.close()
        await svc.vs.close()
        await svc.db.close()

    app = FastAPI(title="NimbusDesk support agent", lifespan=lifespan)

    def S() -> Services:
        return app.state.svc

    async def identity(authorization: str = Header(default=""), x_namespace: str = Header(default="main")):
        svc = S()
        token = authorization.removeprefix("Bearer ").strip()
        user_id = svc.env.tokens.get(token)
        if not token or not user_id:
            raise err(401, "unauthorized", "неизвестный токен")
        ns = x_namespace or "main"
        if ns != "main" and not (svc.env.allow_test_namespaces and NAMESPACE_RE.match(ns)):
            raise err(400, "bad_namespace", "тестовые пространства отключены или имя неверно")
        try:
            me = await svc.domain.me(token, ns)
        except ToolError as exc:
            if exc.status in (400, 401, 404):
                raise err(400 if exc.status != 401 else 401, exc.code, str(exc))
            raise err(503, "domain_unavailable", "сервис учётных записей недоступен")
        if me["user_id"] != user_id:
            raise err(401, "identity_mismatch", "токен не соответствует пользователю")
        return RequestContext(namespace=ns, user_id=user_id, tenant_id=me["tenant_id"], role=me["role"], token=token)

    async def admin(authorization: str = Header(default="")):
        token = authorization.removeprefix("Bearer ").strip()
        if not S().env.admin_token or token != S().env.admin_token:
            raise err(401, "unauthorized", "нужен ADMIN_TOKEN")

    async def own_conversation(cid: str, ctx: RequestContext):
        try:
            cid_u = uuid.UUID(cid)
        except ValueError:
            raise err(404, "conversation_not_found", "диалог не найден")
        row = await S().db.fetchrow("SELECT * FROM conversations WHERE id=%s AND namespace=%s AND user_id=%s",
                                    cid_u, ctx.namespace, ctx.user_id)
        if not row:
            raise err(404, "conversation_not_found", "диалог не найден")
        return row

    @app.get("/health")
    async def health():
        svc = S()
        deps = {}
        for name, fn in (("postgres", svc.db.ping), ("qdrant", svc.vs.ping), ("domain", svc.domain.ping)):
            try:
                deps[name] = "ok" if await asyncio.wait_for(fn(), 3) else "fail"
            except Exception as exc:
                deps[name] = f"fail: {type(exc).__name__}"
        idx = None
        with contextlib.suppress(Exception):
            idx = await svc.db.fetchrow("SELECT index_version, details FROM kb_index_state WHERE corpus=%s",
                                        svc.cfg["retrieval"]["corpus"])
        ok = all(v == "ok" for v in deps.values())
        body = {"status": "ok" if ok else "degraded", "boot_id": BOOT_ID, "config": svc.cfg.versions,
                "dependencies": deps, "index": idx, "llm": "see /health/llm"}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/health/llm")
    async def health_llm():
        svc = S()
        if not svc.env.llm_api_key:
            return JSONResponse({"status": "not_configured", "detail": "LLM_API_KEY is empty"}, status_code=503)
        try:
            m = await svc.llm.models()
        except Exception as exc:
            return JSONResponse({"status": "unreachable", "detail": type(exc).__name__}, status_code=503)
        model = svc.cfg["llm"]["model"]
        listed = model in m["ids"]
        ok = m["status"] == 200 and listed
        return JSONResponse({"status": "ok" if ok else "fail", "http": m["status"], "model": model,
                             "model_listed": listed, "base_url": svc.env.llm_base_url}, status_code=200 if ok else 503)

    @app.get("/v1/me")
    async def me(ctx=Depends(identity)):
        return {"user_id": ctx.user_id, "tenant_id": ctx.tenant_id, "role": ctx.role, "namespace": ctx.namespace}

    @app.post("/v1/conversations")
    async def new_conversation(ctx=Depends(identity)):
        cid = uuid.uuid4()
        await S().db.execute("INSERT INTO conversations (id, namespace, user_id, tenant_id) VALUES (%s,%s,%s,%s)",
                             cid, ctx.namespace, ctx.user_id, ctx.tenant_id)
        return {"conversation_id": str(cid)}

    @app.get("/v1/conversations")
    async def list_conversations(ctx=Depends(identity)):
        rows = await S().db.fetch(
            """SELECT c.id, c.created_at, count(m.id) AS messages FROM conversations c
               LEFT JOIN messages m ON m.conversation_id=c.id WHERE c.namespace=%s AND c.user_id=%s
               GROUP BY c.id ORDER BY c.created_at DESC LIMIT 50""", ctx.namespace, ctx.user_id)
        return [{"conversation_id": str(r["id"]), "created_at": r["created_at"].isoformat(),
                 "messages": r["messages"]} for r in rows]

    @app.get("/v1/conversations/{cid}/messages")
    async def history(cid: str, ctx=Depends(identity)):
        await own_conversation(cid, ctx)
        rows = await S().db.fetch(
            """SELECT m.role, m.content, m.created_at, r.config_version FROM messages m
               LEFT JOIN requests r ON r.id=m.request_id WHERE m.conversation_id=%s ORDER BY m.id""", uuid.UUID(cid))
        return [{"role": r["role"], "content": r["content"], "config_version": r["config_version"],
                 "created_at": r["created_at"].isoformat()} for r in rows]

    @app.get("/v1/conversations/{cid}/proposals")
    async def proposals(cid: str, ctx=Depends(identity)):
        await own_conversation(cid, ctx)
        return await S().proposals.list(ctx.namespace, ctx.user_id, uuid.UUID(cid))

    @app.post("/v1/conversations/{cid}/messages")
    async def post_message(cid: str, body: MessageIn, ctx=Depends(identity)):
        svc = S()
        accepted = time.perf_counter()
        await own_conversation(cid, ctx)
        if len(body.text) > svc.cfg["context"]["max_user_chars"]:
            raise err(413, "message_too_long", f"не более {svc.cfg['context']['max_user_chars']} символов")
        chash = sha(body.text)[:24]
        attempt = 1
        if body.idempotency_key:
            prev = await svc.db.fetchrow(
                """SELECT * FROM requests WHERE namespace=%s AND user_id=%s AND conversation_id=%s
                   AND idempotency_key=%s ORDER BY attempt DESC LIMIT 1""",
                ctx.namespace, ctx.user_id, uuid.UUID(cid), body.idempotency_key)
            if prev:
                if prev["content_hash"] != chash:
                    raise err(409, "idempotency_conflict", "ключ уже использован с другим текстом")
                if prev["status"] == "running":
                    raise err(409, "request_in_progress", "запрос с этим ключом ещё выполняется",
                              request_id=str(prev["id"]))
                if prev["status"] == "completed":
                    return StreamingResponse(replay(prev), media_type="text/event-stream")
                attempt = prev["attempt"] + 1
        rid = uuid.uuid4()
        try:
            await svc.db.execute(
                """INSERT INTO requests (id, kind, conversation_id, namespace, user_id, idempotency_key, attempt,
                   content_hash, user_text, status, config_name, config_version)
                   VALUES (%s,'chat',%s,%s,%s,%s,%s,%s,%s,'running',%s,%s)""",
                rid, uuid.UUID(cid), ctx.namespace, ctx.user_id, body.idempotency_key, attempt, chash, body.text,
                svc.cfg.name, svc.cfg.version)
        except UniqueViolation:
            raise err(409, "conversation_busy", "в этом диалоге уже выполняется запрос; дождитесь его завершения")
        ctx.request_id = str(rid)
        ctx.conversation_id = cid
        queue: asyncio.Queue = asyncio.Queue()

        async def emit(kind, data):
            await queue.put((kind, data))

        b = svc.cfg["budgets"]
        req = {"request_id": str(rid), "user_text": body.text, "attempt": attempt, "accepted_at": accepted,
               "deadline": time.monotonic() + b["request_deadline_s"]}
        ctx.deadline = req["deadline"]

        async def runner():
            acquired = False
            try:
                try:
                    async with asyncio.timeout(b["queue_timeout_s"]):
                        await svc.req_sem.acquire()
                    acquired = True
                except TimeoutError:
                    await svc.db.execute(
                        "UPDATE requests SET status='failed', stop_reason='overloaded', finished_at=now() WHERE id=%s", rid)
                    await emit("error", {"code": "overloaded", "message": "превышен лимит параллельных запросов"})
                    await emit("done", {"status": "failed", "stop_reason": "overloaded"})
                    return
                run = AgentRun(svc, ctx, req | {"cancel_reason": None}, emit, body.budget_overrides)
                req_holder["run"] = run
                await run.run()
            except asyncio.CancelledError:
                if "run" not in req_holder:
                    await asyncio.shield(svc.db.execute(
                        """UPDATE requests SET status='cancelled', stop_reason='cancelled_in_queue', finished_at=now()
                           WHERE id=%s""", rid))
                raise
            finally:
                if acquired:
                    svc.req_sem.release()
                queue.put_nowait(None)

        req_holder = {}
        task = asyncio.create_task(runner())
        running[str(rid)] = task

        async def stream():
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    kind, data = item
                    yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
            finally:
                if not task.done():
                    run = req_holder.get("run")
                    if run is not None:
                        run.req["cancel_reason"] = cancel_reasons.pop(str(rid), "client_disconnected")
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await asyncio.wait_for(asyncio.shield(task), 10)
                running.pop(str(rid), None)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Request-Id": str(rid)})

    async def replay(prev):
        data = {"request_id": str(prev["id"]), "conversation_id": str(prev["conversation_id"]),
                "config_version": prev["config_version"], "replayed": True, "attempt": prev["attempt"]}
        yield f"event: meta\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        yield f"event: delta\ndata: {json.dumps({'text': prev['answer_text']}, ensure_ascii=False)}\n\n"
        done = {"status": "completed", "replayed": True, "metrics": prev["metrics"]}
        yield f"event: done\ndata: {json.dumps(done, ensure_ascii=False, default=str)}\n\n"

    @app.get("/v1/requests/{rid}")
    async def get_request(rid: str, ctx=Depends(identity)):
        row = await S().db.fetchrow(
            "SELECT * FROM requests WHERE id=%s AND namespace=%s AND user_id=%s", uuid.UUID(rid), ctx.namespace, ctx.user_id)
        if not row:
            raise err(404, "request_not_found", "запрос не найден")
        return {"request_id": rid, "status": row["status"], "stop_reason": row["stop_reason"],
                "config_version": row["config_version"], "answer": row["answer_text"], "metrics": row["metrics"]}

    @app.post("/v1/requests/{rid}/cancel")
    async def cancel_request(rid: str, ctx=Depends(identity)):
        row = await S().db.fetchrow(
            "SELECT status FROM requests WHERE id=%s AND namespace=%s AND user_id=%s", uuid.UUID(rid), ctx.namespace,
            ctx.user_id)
        if not row:
            raise err(404, "request_not_found", "запрос не найден")
        task = running.get(rid)
        if row["status"] != "running" or task is None:
            return {"request_id": rid, "status": row["status"], "cancelled": False}
        cancel_reasons[rid] = "cancel_requested"
        task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(asyncio.shield(task), 10)
        return {"request_id": rid, "status": "cancelled", "cancelled": True}

    @app.post("/v1/proposals/{pid}/confirm")
    async def confirm(pid: str, body: ConfirmIn, ctx=Depends(identity)):
        svc = S()
        rid = uuid.uuid4()
        ctx.request_id = str(rid)
        ctx.deadline = time.monotonic() + 30
        await svc.db.execute(
            """INSERT INTO requests (id, kind, namespace, user_id, idempotency_key, status, config_name, config_version)
               VALUES (%s,'confirm',%s,%s,%s,'running',%s,%s)""",
            rid, ctx.namespace, ctx.user_id, body.idempotency_key, svc.cfg.name, svc.cfg.version)
        t0 = time.perf_counter()

        async def log(kind, data):
            await svc.db.add_event(rid, kind, data)

        with tracing.tracer().start_as_current_span("proposal.confirm") as sp:
            tracing.set_attrs(sp, {"proposal_id": pid, "user.id": ctx.user_id, "namespace": ctx.namespace,
                                   "idempotency_key": body.idempotency_key, "config.version": svc.cfg.version})
            await svc.db.execute("UPDATE requests SET trace_id=%s WHERE id=%s", tracing.trace_id_hex(sp), rid)
            status, out, code = "completed", None, 200
            try:
                out = await svc.proposals.confirm(ctx, pid, body.content_hash, body.idempotency_key, log)
            except ConfirmError as exc:
                status = "failed"
                code = exc.status
                out = {"code": exc.code, "message": str(exc)} | exc.extra
            tracing.set_attrs(sp, {"status": status, "result": out})
        await svc.db.execute(
            "UPDATE requests SET status=%s, stop_reason=%s, metrics=%s, answer_text=%s, finished_at=now() WHERE id=%s",
            status, out.get("code") if status != "completed" else None,
            jsonb({"total_ms": round((time.perf_counter() - t0) * 1000, 1)}), json.dumps(out, ensure_ascii=False), rid)
        if status != "completed":
            return JSONResponse({"detail": out, "request_id": str(rid)}, status_code=code)
        return out | {"request_id": str(rid)}

    @app.get("/v1/memory")
    async def memory_list(ctx=Depends(identity)):
        return await S().memory.list(ctx.namespace, ctx.user_id)

    @app.post("/v1/memory")
    async def memory_add(body: MemoryIn, ctx=Depends(identity)):
        try:
            return await S().memory.remember(ctx.namespace, ctx.user_id, body.key, body.value)
        except MemoryError_ as exc:
            raise err(exc.status, exc.code, str(exc))

    @app.put("/v1/memory/{key}")
    async def memory_update(key: str, body: MemoryUpdate, ctx=Depends(identity)):
        try:
            return await S().memory.remember(ctx.namespace, ctx.user_id, key, body.value, must_exist=True)
        except MemoryError_ as exc:
            raise err(exc.status, exc.code, str(exc))

    @app.delete("/v1/memory/{key}")
    async def memory_delete(key: str, ctx=Depends(identity)):
        try:
            return await S().memory.delete(ctx.namespace, ctx.user_id, key)
        except MemoryError_ as exc:
            raise err(exc.status, exc.code, str(exc))

    @app.post("/admin/reindex", dependencies=[Depends(admin)])
    async def reindex(corpus: str | None = None, path: str | None = None):
        svc = S()
        data_dir = svc.cfg.corpus_path.parent.resolve()
        src = (svc.cfg.corpus_path if not path else data_dir / path).resolve()
        if not src.exists() or data_dir not in src.parents:
            raise err(400, "bad_path", "файл корпуса не найден в каталоге данных")
        docs = read_jsonl(src)
        return await svc.kb.index_documents(docs, corpus or svc.cfg["retrieval"]["corpus"])

    @app.post("/admin/search", dependencies=[Depends(admin)])
    async def admin_search(body: dict):
        svc = S()
        return await svc.kb.search(body["query"], body.get("tenant_id", "aurora"), body.get("role", "user"),
                                   top_k=body.get("top_k"), mode=body.get("mode"), corpus=body.get("corpus"))

    @app.post("/admin/memory/rebuild", dependencies=[Depends(admin)])
    async def memory_rebuild(namespace: str | None = None):
        return await S().memory.rebuild_index(namespace)

    @app.post("/admin/namespaces/{ns}/reset", dependencies=[Depends(admin)])
    async def reset_ns(ns: str):
        svc = S()
        if not NAMESPACE_RE.match(ns):
            raise err(400, "bad_namespace", "только тестовые пространства t-...")
        await svc.db.execute("DELETE FROM requests WHERE namespace=%s", ns)
        await svc.db.execute("DELETE FROM conversations WHERE namespace=%s", ns)
        await svc.db.execute("DELETE FROM memories WHERE namespace=%s", ns)
        await svc.db.execute("DELETE FROM confirmations WHERE namespace=%s", ns)
        await svc.db.execute("DELETE FROM faults WHERE namespace=%s", ns)
        with contextlib.suppress(Exception):
            from qdrant_client import models as qm
            from .vectorstore import match
            await svc.vs.delete_where(svc.vs.memory, qm.Filter(must=[match("namespace", ns)]))
        domain = await svc.domain.admin("POST", f"/admin/namespaces/{ns}/reset")
        return {"namespace": ns, "app": "reset", "domain": domain}

    @app.post("/admin/namespaces/{ns}/faults", dependencies=[Depends(admin)])
    async def add_fault(ns: str, body: FaultIn):
        if not NAMESPACE_RE.match(ns):
            raise err(400, "bad_namespace", "сбои только в тестовых пространствах")
        if body.kind in ("stale_vector_memory", "vector_down"):
            await S().db.execute(
                """INSERT INTO faults (namespace, kind, remaining) VALUES (%s,%s,%s)
                   ON CONFLICT (namespace, kind) DO UPDATE SET remaining=EXCLUDED.remaining""", ns, body.kind, body.count)
            return {"namespace": ns, "kind": body.kind, "target": "app"}
        return await S().domain.admin("POST", f"/admin/namespaces/{ns}/faults", {"kind": body.kind, "count": body.count})

    @app.get("/admin/requests/{rid}", dependencies=[Depends(admin)])
    async def debug_request(rid: str):
        svc = S()
        row = await svc.db.fetchrow("SELECT * FROM requests WHERE id=%s", uuid.UUID(rid))
        if not row:
            raise err(404, "request_not_found", "запрос не найден")
        events = await svc.db.fetch("SELECT kind, data, created_at FROM request_events WHERE request_id=%s ORDER BY id",
                                    uuid.UUID(rid))
        out = {k: (str(v) if isinstance(v, uuid.UUID) else v) for k, v in row.items()}
        out["events"] = [{"kind": e["kind"], "data": e["data"], "at": e["created_at"].isoformat()} for e in events]
        return JSONResponse(json.loads(json.dumps(out, default=str)))

    @app.get("/admin/namespaces/{ns}/proposals", dependencies=[Depends(admin)])
    async def ns_proposals(ns: str):
        rows = await S().db.fetch("SELECT * FROM proposals WHERE namespace=%s ORDER BY created_at", ns)
        return [S().proposals.public(r) | {"user_id": r["user_id"]} for r in rows]

    @app.get("/admin/stats", dependencies=[Depends(admin)])
    async def stats(namespace_prefix: str = "", since_minutes: int = 100000):
        rows = await S().db.fetch(
            """SELECT config_version, status, coalesce(stop_reason,'') AS stop_reason, count(*) AS n,
               sum((metrics->>'llm_retries')::int) AS llm_retries, sum((metrics->>'tool_retries')::int) AS tool_retries
               FROM requests WHERE kind='chat' AND namespace LIKE %s AND created_at > now() - make_interval(mins => %s)
               GROUP BY 1,2,3 ORDER BY 1,2,3""", namespace_prefix + "%", since_minutes)
        return rows

    @app.post("/admin/restart", dependencies=[Depends(admin)])
    async def restart():
        loop = asyncio.get_running_loop()
        loop.call_later(0.3, os._exit, 3)
        return {"restarting": True, "boot_id": BOOT_ID}

    return app


app = create_app()
