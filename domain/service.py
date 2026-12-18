import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

STATE_PATH = Path(os.environ.get("DOMAIN_STATE", "/srv/data/service_state.json"))
DB_PATH = Path(os.environ.get("DOMAIN_DB", "/data/domain.db"))
NS_RE = re.compile(r"^(main|t-[a-z0-9-]{1,80})$")
SERVICE_RE = re.compile(r"^[a-z_]{2,32}$")
TICKET_RE = re.compile(r"^T[0-9]{1,6}$")
FAULTS = {"lost_write_response_once", "http_500_once", "slow_once"}


def tokens():
    out = {}
    for item in os.environ.get("NIMBUS_TOKENS", "").split(","):
        if "=" in item:
            user, tok = item.split("=", 1)
            if tok.strip():
                out[tok.strip()] = user.strip()
    return out


SCHEMA = """
CREATE TABLE IF NOT EXISTS namespaces (ns TEXT PRIMARY KEY, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS identities (ns TEXT, user_id TEXT, tenant_id TEXT, role TEXT, PRIMARY KEY (ns, user_id));
CREATE TABLE IF NOT EXISTS accounts (ns TEXT, tenant_id TEXT, data TEXT, PRIMARY KEY (ns, tenant_id));
CREATE TABLE IF NOT EXISTS service_statuses (ns TEXT, service_id TEXT, region TEXT, data TEXT,
  PRIMARY KEY (ns, service_id, region));
CREATE TABLE IF NOT EXISTS tickets (ns TEXT, ticket_id TEXT, user_id TEXT, tenant_id TEXT, service_id TEXT,
  subject TEXT, description TEXT, priority TEXT, status TEXT, created_at REAL, origin TEXT,
  PRIMARY KEY (ns, ticket_id));
CREATE TABLE IF NOT EXISTS idempotency (ns TEXT, user_id TEXT, key TEXT, body_hash TEXT, response TEXT,
  created_at REAL, PRIMARY KEY (ns, user_id, key));
CREATE TABLE IF NOT EXISTS counters (ns TEXT PRIMARY KEY, next_ticket INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS faults (ns TEXT, kind TEXT, remaining INTEGER, PRIMARY KEY (ns, kind));
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.lock = threading.RLock()

    def q(self, sql, *args):
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    def one(self, sql, *args):
        rows = self.q(sql, *args)
        return rows[0] if rows else None

    def load_state(self, ns: str, replace: bool) -> dict:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
        with self.lock:
            c = self.conn
            c.execute("BEGIN IMMEDIATE")
            try:
                if replace:
                    for t in ("identities", "accounts", "service_statuses", "tickets", "idempotency", "counters",
                              "faults"):
                        c.execute(f"DELETE FROM {t} WHERE ns=?", (ns,))
                c.execute("INSERT OR IGNORE INTO namespaces VALUES (?, ?)", (ns, time.time()))
                for i in state["identities"]:
                    c.execute(f"{verb} INTO identities VALUES (?,?,?,?)", (ns, i["user_id"], i["tenant_id"], i["role"]))
                for a in state["accounts"]:
                    c.execute(f"{verb} INTO accounts VALUES (?,?,?)", (ns, a["tenant_id"], json.dumps(a)))
                for s in state["service_statuses"]:
                    c.execute(f"{verb} INTO service_statuses VALUES (?,?,?,?)",
                              (ns, s["service_id"], s["region"], json.dumps(s)))
                seeded = 0
                for t in state["tickets"]:
                    cur = c.execute("INSERT OR IGNORE INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                    (ns, t["ticket_id"], t["user_id"], t["tenant_id"], t["service_id"], t["subject"],
                                     t["description"], t["priority"], t["status"], time.time(), "seed"))
                    seeded += cur.rowcount
                c.execute("INSERT OR IGNORE INTO counters VALUES (?, 1000)", (ns,))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        total = self.one("SELECT count(*) AS n FROM tickets WHERE ns=?", ns)["n"]
        created = self.one("SELECT count(*) AS n FROM tickets WHERE ns=? AND origin='api'", ns)["n"]
        return {"namespace": ns, "seed_tickets_inserted": seeded, "tickets_total": total, "api_tickets_kept": created}

    def take_fault(self, ns, kind) -> bool:
        with self.lock:
            cur = self.conn.execute("UPDATE faults SET remaining=remaining-1 WHERE ns=? AND kind=? AND remaining>0",
                                    (ns, kind))
            return cur.rowcount > 0


store: Store | None = None


def get_store() -> Store:
    global store
    if store is None:
        store = Store(DB_PATH)
    return store


def fail(status, code, message):
    raise HTTPException(status, {"code": code, "message": message})


class Caller(BaseModel):
    ns: str
    user_id: str
    tenant_id: str
    role: str
    region: str


def caller(authorization: str = Header(default=""), x_namespace: str = Header(default="main")) -> Caller:
    s = get_store()
    tok = authorization.removeprefix("Bearer ").strip()
    user = tokens().get(tok)
    if not tok or not user:
        fail(401, "unauthorized", "unknown token")
    ns = x_namespace or "main"
    if not NS_RE.match(ns) or not s.one("SELECT 1 FROM namespaces WHERE ns=?", ns):
        fail(404, "namespace_not_found", "namespace is not initialised")
    ident = s.one("SELECT * FROM identities WHERE ns=? AND user_id=?", ns, user)
    if not ident:
        fail(401, "unknown_identity", "identity not found")
    acc = s.one("SELECT data FROM accounts WHERE ns=? AND tenant_id=?", ns, ident["tenant_id"])
    region = json.loads(acc["data"])["region"] if acc else ""
    return Caller(ns=ns, user_id=user, tenant_id=ident["tenant_id"], role=ident["role"], region=region)


def admin(authorization: str = Header(default="")):
    tok = authorization.removeprefix("Bearer ").strip()
    if not os.environ.get("ADMIN_TOKEN") or tok != os.environ["ADMIN_TOKEN"]:
        fail(401, "unauthorized", "admin token required")


def maybe_fault(ns):
    s = get_store()
    if s.take_fault(ns, "http_500_once"):
        fail(500, "injected_failure", "injected 500")
    if s.take_fault(ns, "slow_once"):
        time.sleep(float(os.environ.get("DOMAIN_SLOW_S", "8")))


class TicketIn(BaseModel):
    service_id: str = Field(pattern=r"^[a-z_]{2,32}$")
    subject: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=2000)
    priority: str = Field(pattern=r"^P[123]$")


def ticket_view(r):
    return {k: r[k] for k in ("ticket_id", "service_id", "subject", "description", "priority", "status")}


class LostResponse:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/v1/tickets":
            return await self.app(scope, receive, send)
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        ns = headers.get("x-namespace", "main")
        held = {}

        async def capture(message):
            if message["type"] == "http.response.start":
                held["start"] = message
            elif message["type"] == "http.response.body":
                held.setdefault("body", b"")
                held["body"] += message.get("body", b"")
                if not message.get("more_body"):
                    status = held["start"]["status"]
                    if status in (200, 201) and NS_RE.match(ns) and get_store().take_fault(ns, "lost_write_response_once"):
                        await send(held["start"])
                        raise ConnectionAbortedError("injected: response lost after commit")
                    await send(held["start"])
                    await send({"type": "http.response.body", "body": held["body"]})

        await self.app(scope, receive, capture)


api = FastAPI(title="NimbusDesk domain service")


@api.get("/health")
def health():
    s = get_store()
    return {"status": "ok", "namespaces": s.one("SELECT count(*) AS n FROM namespaces")["n"]}


@api.get("/v1/me")
def me(c: Caller = Depends(caller)):
    return c.model_dump()


@api.get("/v1/account")
def account(c: Caller = Depends(caller)):
    maybe_fault(c.ns)
    row = get_store().one("SELECT data FROM accounts WHERE ns=? AND tenant_id=?", c.ns, c.tenant_id)
    if not row:
        fail(404, "not_found", "account not found")
    return json.loads(row["data"])


@api.get("/v1/services/{service_id}/status")
def service_status(service_id: str, c: Caller = Depends(caller)):
    if not SERVICE_RE.match(service_id):
        fail(422, "invalid_service_id", "service_id format")
    maybe_fault(c.ns)
    row = get_store().one("SELECT data FROM service_statuses WHERE ns=? AND service_id=? AND region=?",
                          c.ns, service_id, c.region)
    if not row:
        fail(404, "unknown_service", "service not found in caller region")
    return json.loads(row["data"])


@api.get("/v1/tickets/{ticket_id}")
def get_ticket(ticket_id: str, c: Caller = Depends(caller)):
    if not TICKET_RE.match(ticket_id):
        fail(422, "invalid_ticket_id", "ticket_id format")
    maybe_fault(c.ns)
    r = get_store().one("SELECT * FROM tickets WHERE ns=? AND ticket_id=?", c.ns, ticket_id)
    visible = r is not None and r["tenant_id"] == c.tenant_id and r["user_id"] == c.user_id
    if not visible:
        fail(404, "not_found", "ticket not found or not accessible")
    return ticket_view(r)


@api.get("/v1/tickets")
def list_tickets(c: Caller = Depends(caller)):
    s = get_store()
    rows = s.q("SELECT * FROM tickets WHERE ns=? AND tenant_id=? AND user_id=? ORDER BY ticket_id",
               c.ns, c.tenant_id, c.user_id)
    return [ticket_view(r) for r in rows]


@api.post("/v1/tickets", status_code=201)
def create_ticket(body: TicketIn, c: Caller = Depends(caller), idempotency_key: str = Header(default="")):
    from fastapi.responses import JSONResponse
    if not re.match(r"^[A-Za-z0-9_.:-]{4,120}$", idempotency_key):
        fail(400, "idempotency_key_required", "Idempotency-Key header is required")
    s = get_store()
    if not s.one("SELECT 1 FROM service_statuses WHERE ns=? AND service_id=?", c.ns, body.service_id):
        fail(422, "unknown_service", "unknown service_id")
    body_hash = hashlib.sha256(json.dumps(body.model_dump(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    with s.lock:
        conn = s.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            prev = conn.execute("SELECT * FROM idempotency WHERE ns=? AND user_id=? AND key=?",
                                (c.ns, c.user_id, idempotency_key)).fetchone()
            if prev:
                conn.execute("COMMIT")
                if prev["body_hash"] != body_hash:
                    fail(409, "idempotency_conflict", "key reused with different body")
                return JSONResponse(json.loads(prev["response"]), status_code=200,
                                    headers={"Idempotent-Replay": "true"})
            n = conn.execute("SELECT next_ticket FROM counters WHERE ns=?", (c.ns,)).fetchone()["next_ticket"]
            conn.execute("UPDATE counters SET next_ticket=? WHERE ns=?", (n + 1, c.ns))
            tid = f"T{n}"
            conn.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (c.ns, tid, c.user_id, c.tenant_id, body.service_id, body.subject, body.description,
                          body.priority, "open", time.time(), "api"))
            resp = {"ticket_id": tid, "status": "open", "service_id": body.service_id, "priority": body.priority}
            conn.execute("INSERT INTO idempotency VALUES (?,?,?,?,?,?)",
                         (c.ns, c.user_id, idempotency_key, body_hash, json.dumps(resp), time.time()))
            conn.execute("COMMIT")
        except HTTPException:
            raise
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return JSONResponse(resp, status_code=201, headers={"Idempotent-Replay": "false"})


@api.post("/admin/seed", dependencies=[Depends(admin)])
def seed():
    return get_store().load_state("main", replace=False)


@api.post("/admin/namespaces/{ns}/reset", dependencies=[Depends(admin)])
def reset(ns: str):
    if not ns.startswith("t-") or not NS_RE.match(ns):
        fail(400, "bad_namespace", "only test namespaces t-... can be reset")
    return get_store().load_state(ns, replace=True)


class FaultIn(BaseModel):
    kind: str
    count: int = 1


@api.post("/admin/namespaces/{ns}/faults", dependencies=[Depends(admin)])
def add_fault(ns: str, body: FaultIn):
    if not ns.startswith("t-") or body.kind not in FAULTS:
        fail(400, "bad_fault", f"faults only for t-* namespaces; kinds: {sorted(FAULTS)}")
    get_store().q("INSERT OR REPLACE INTO faults VALUES (?,?,?)", ns, body.kind, body.count)
    return {"namespace": ns, "kind": body.kind, "count": body.count, "target": "domain"}


@api.get("/admin/namespaces/{ns}/tickets", dependencies=[Depends(admin)])
def ns_tickets(ns: str):
    rows = get_store().q("SELECT * FROM tickets WHERE ns=? ORDER BY created_at", ns)
    return [dict(r) for r in rows]


app = LostResponse(api)
