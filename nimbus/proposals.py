import re
import time
import uuid

from .db import jsonb
from .domain_client import ToolError
from .settings import sha

IDEM_RE = re.compile(r"^[A-Za-z0-9_.:-]{4,100}$")
FIELDS = ("service_id", "subject", "description", "priority")


class ConfirmError(Exception):
    def __init__(self, status, code, message, extra=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.extra = extra or {}


def content_hash(payload: dict) -> str:
    return sha({k: payload[k] for k in FIELDS})[:24]


class Proposals:
    def __init__(self, db, domain, cfg):
        self.db = db
        self.domain = domain
        self.cfg = cfg

    async def create(self, ctx, args: dict) -> dict:
        payload = {k: args[k] for k in FIELDS}
        h = content_hash(payload)
        await self.db.execute(
            """UPDATE proposals SET status='superseded', updated_at=now()
               WHERE conversation_id=%s AND user_id=%s AND namespace=%s AND status='pending'""",
            ctx.conversation_id, ctx.user_id, ctx.namespace)
        pid = uuid.uuid4()
        await self.db.execute(
            """INSERT INTO proposals (id, namespace, user_id, tenant_id, conversation_id, request_id, payload,
               content_hash, status) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'pending')""",
            pid, ctx.namespace, ctx.user_id, ctx.tenant_id, ctx.conversation_id, ctx.request_id, jsonb(payload), h)
        return {"proposal_id": str(pid), "content_hash": h, "status": "pending", "ticket": payload}

    async def abandon_for_request(self, request_id):
        await self.db.execute(
            "UPDATE proposals SET status='abandoned', updated_at=now() WHERE request_id=%s AND status='pending'",
            request_id)

    async def list(self, ns, user_id, conversation_id):
        rows = await self.db.fetch(
            """SELECT * FROM proposals WHERE namespace=%s AND user_id=%s AND conversation_id=%s
               ORDER BY created_at""", ns, user_id, conversation_id)
        return [self.public(r) for r in rows]

    @staticmethod
    def public(r):
        return {"proposal_id": str(r["id"]), "content_hash": r["content_hash"], "status": r["status"],
                "ticket_id": r["ticket_id"], "ticket": r["payload"], "conversation_id": str(r["conversation_id"]),
                "created_at": r["created_at"].isoformat()}

    async def confirm(self, ctx, proposal_id: str, given_hash: str, idem_key: str, log) -> dict:
        if not IDEM_RE.match(idem_key or ""):
            raise ConfirmError(422, "invalid_idempotency_key", "idempotency_key: 4-100 символов [A-Za-z0-9_.:-]")
        try:
            pid = uuid.UUID(proposal_id)
        except ValueError:
            raise ConfirmError(404, "proposal_not_found", "предложение не найдено")
        prev = await self.db.fetchrow(
            "SELECT * FROM confirmations WHERE namespace=%s AND user_id=%s AND idempotency_key=%s",
            ctx.namespace, ctx.user_id, idem_key)
        if prev:
            if str(prev["proposal_id"]) != str(pid) or prev["content_hash"] != given_hash:
                raise ConfirmError(409, "idempotency_key_reused",
                                   "ключ уже использован для другого подтверждения")
            if prev["status"] == "done":
                await log("confirm_replay", {"idempotency_key": idem_key, "result": prev["result"]})
                return prev["result"] | {"replayed": True}
        p = await self.db.fetchrow(
            "SELECT * FROM proposals WHERE id=%s AND namespace=%s AND user_id=%s", pid, ctx.namespace, ctx.user_id)
        if not p:
            raise ConfirmError(404, "proposal_not_found", "предложение не найдено")
        if p["content_hash"] != given_hash:
            raise ConfirmError(409, "content_mismatch", "содержимое предложения изменилось, нужно новое подтверждение")
        if p["status"] == "executed":
            result = {"ticket_id": p["ticket_id"], "proposal_id": str(pid), "status": "created"}
            await self._store(ctx, idem_key, pid, given_hash, "done", result)
            return result | {"replayed": True}
        if p["status"] in ("superseded", "abandoned"):
            raise ConfirmError(409, "proposal_stale", f"предложение в статусе {p['status']}, подтвердите актуальное")
        if p["status"] not in ("pending", "executing"):
            raise ConfirmError(409, "proposal_state", f"статус {p['status']}")
        await self._store(ctx, idem_key, pid, given_hash, "in_progress", None)
        await self.db.execute("UPDATE proposals SET status='executing', updated_at=now() WHERE id=%s", pid)
        attempts = []
        t0 = time.perf_counter()
        b = self.cfg["budgets"]
        try:
            data = await self.domain.call(
                "POST", "/v1/tickets", ctx.token, ctx.namespace, timeout=b["tool_timeout_s"],
                retries=b["tool_max_retries"], deadline=ctx.deadline, json=p["payload"],
                headers={"Idempotency-Key": f"proposal-{pid}"}, attempts_log=attempts)
        except ToolError as exc:
            await log("tool_call", {"tool": "create_ticket", "status": "error", "error": exc.code,
                                    "arguments": p["payload"], "attempts": attempts,
                                    "ms": round((time.perf_counter() - t0) * 1000, 1)})
            if exc.retryable or exc.code in ("deadline",):
                raise ConfirmError(502, "outcome_unknown",
                                   "результат записи неизвестен, повторите подтверждение с тем же idempotency_key",
                                   {"attempts": attempts})
            await self.db.execute("UPDATE proposals SET status='failed', updated_at=now() WHERE id=%s", pid)
            await self._store(ctx, idem_key, pid, given_hash, "failed", {"error": exc.code})
            raise ConfirmError(exc.status or 400, exc.code, str(exc))
        await log("tool_call", {"tool": "create_ticket", "status": "ok", "arguments": p["payload"],
                                "result": data, "attempts": attempts,
                                "ms": round((time.perf_counter() - t0) * 1000, 1)})
        await self.db.execute("UPDATE proposals SET status='executed', ticket_id=%s, updated_at=now() WHERE id=%s",
                              data["ticket_id"], pid)
        result = {"ticket_id": data["ticket_id"], "proposal_id": str(pid), "status": "created",
                  "domain_replay": any(a.get("replay") for a in attempts),
                  "domain_attempts": len(attempts)}
        await self._store(ctx, idem_key, pid, given_hash, "done", result)
        return result | {"replayed": False}

    async def _store(self, ctx, key, pid, h, status, result):
        await self.db.execute(
            """INSERT INTO confirmations (namespace, user_id, idempotency_key, proposal_id, content_hash, request_id,
               status, result) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (namespace, user_id, idempotency_key) DO UPDATE SET status=EXCLUDED.status,
               result=EXCLUDED.result, updated_at=now()""",
            ctx.namespace, ctx.user_id, key, pid, h, ctx.request_id, status, jsonb(result) if result else None)
