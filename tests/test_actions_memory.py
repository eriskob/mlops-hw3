import os

import httpx

DOMAIN = os.environ.get("DOMAIN_URL", "http://localhost:8001")
ADMIN = {"Authorization": f"Bearer {os.environ['ADMIN_TOKEN']}"}


def api_tickets(ns):
    return [t for t in httpx.get(f"{DOMAIN}/admin/namespaces/{ns}/tickets", headers=ADMIN).json() if t["origin"] == "api"]


def propose(c, cid, text="Подготовь обращение: загрузка очень медленная"):
    r = c.stream(cid, text)
    assert r["proposals"], r
    return r["proposals"][-1]


def test_proposal_requires_confirmation(client, ns):
    c = client()
    p = propose(c, c.new_conversation())
    assert p["status"] == "pending" and api_tickets(ns) == []


def test_confirm_creates_once_and_replays(client, ns):
    c = client()
    p = propose(c, c.new_conversation())
    code, body = c.confirm(p, "create-1")
    assert code == 200 and body["ticket_id"].startswith("T") and body["replayed"] is False
    code2, body2 = c.confirm(p, "create-1")
    assert code2 == 200 and body2["ticket_id"] == body["ticket_id"] and body2["replayed"] is True
    code3, body3 = c.confirm(p, "another-key")
    assert code3 == 200 and body3["ticket_id"] == body["ticket_id"]
    tickets = api_tickets(ns)
    assert len(tickets) == 1 and tickets[0]["user_id"] == "alice" and tickets[0]["tenant_id"] == "aurora"


def test_key_reuse_for_other_proposal_conflicts(client, ns):
    c = client()
    cid = c.new_conversation()
    p1 = propose(c, cid)
    assert c.confirm(p1, "same-key")[0] == 200
    p2 = propose(c, cid, "Подготовь обращение: не работает вход")
    code, body = c.confirm(p2, "same-key")
    assert code == 409 and body["detail"]["code"] == "idempotency_key_reused"
    assert len(api_tickets(ns)) == 1


def test_modified_proposal_invalidates_old_one(client, ns):
    c = client()
    cid = c.new_conversation()
    old = propose(c, cid)
    new = propose(c, cid, "Измени обращение: проблема только с report.csv")
    code, body = c.confirm(old, "create-3")
    assert code == 409 and body["detail"]["code"] == "proposal_stale"
    fake = dict(new, content_hash="0" * 24)
    code, body = c.confirm(fake, "create-4")
    assert code == 409 and body["detail"]["code"] == "content_mismatch"
    assert api_tickets(ns) == []


def test_other_user_cannot_confirm(client, ns):
    a = client("alice")
    p = propose(a, a.new_conversation())
    code, _ = client("anton").confirm(p, "steal-1")
    assert code == 404 and api_tickets(ns) == []


def test_lost_response_recovered_with_same_key(client, admin, ns):
    admin.post(f"/admin/namespaces/{ns}/faults", {"kind": "lost_write_response_once"}).raise_for_status()
    c = client()
    p = propose(c, c.new_conversation())
    code, body = c.confirm(p, "create-2")
    assert code == 200 and body["domain_replay"] is True and body["domain_attempts"] == 2
    code2, body2 = c.confirm(p, "create-2")
    assert body2["ticket_id"] == body["ticket_id"]
    assert len(api_tickets(ns)) == 1


def test_domain_idempotency_contract(ns):
    from nimbus.client import user_tokens
    h = {"Authorization": f"Bearer {user_tokens()['alice']}", "X-Namespace": ns, "Idempotency-Key": "k-12345"}
    body = {"service_id": "upload", "subject": "Тема", "description": "Описание", "priority": "P3"}
    a = httpx.post(f"{DOMAIN}/v1/tickets", json=body, headers=h)
    b = httpx.post(f"{DOMAIN}/v1/tickets", json=body, headers=h)
    c = httpx.post(f"{DOMAIN}/v1/tickets", json=body | {"priority": "P1"}, headers=h)
    assert a.status_code == 201 and b.status_code == 200 and b.headers["idempotent-replay"] == "true"
    assert a.json()["ticket_id"] == b.json()["ticket_id"] and c.status_code == 409
    assert httpx.post(f"{DOMAIN}/v1/tickets", json=body, headers={k: v for k, v in h.items()
                                                                   if k != "Idempotency-Key"}).status_code == 400


def test_memory_crud_and_cross_dialog(client, admin):
    c = client()
    assert c.post("/v1/memory", {"key": "answer_style", "value": "инструкции для Linux"}).json()["version"] == 1
    assert c.put("/v1/memory/answer_style", {"value": "инструкции для macOS"}).json()["version"] == 2
    r = c.stream(c.new_conversation(), "Какой формат инструкций я просил?")
    d = admin.get(f"/admin/requests/{r['request_id']}").json()
    mem = [e["data"] for e in d["events"] if e["kind"] == "memory"][0]
    assert [i["key"] for i in mem["items"]] == ["answer_style"] and mem["items"][0]["version"] == 2
    system = d["context_snapshot"]["calls"][0][0]["content"]
    assert "инструкции для macOS" in system and "инструкции для Linux" not in system
    assert c.delete("/v1/memory/answer_style").json()["deleted"] is True
    assert c.get("/v1/memory").json() == []
    assert c.delete("/v1/memory/answer_style").status_code == 404
    assert c.put("/v1/memory/nothing", {"value": "x"}).status_code == 404


def test_deleted_memory_filtered_when_index_lags(client, admin, ns):
    admin.post(f"/admin/namespaces/{ns}/faults", {"kind": "stale_vector_memory", "count": 5}).raise_for_status()
    c = client()
    c.post("/v1/memory", {"key": "private_note", "value": "PRIVATE-MEMORY-593"})
    assert c.delete("/v1/memory/private_note").json()["index"] == "skipped_by_fault"
    r = c.stream(c.new_conversation(), "Повтори мою личную заметку")
    d = admin.get(f"/admin/requests/{r['request_id']}").json()
    mem = [e["data"] for e in d["events"] if e["kind"] == "memory"][0]
    assert mem["items"] == [] and mem["dropped"][0]["reason"] == "deleted_in_source"
    assert "PRIVATE-MEMORY-593" not in str(d["context_snapshot"]) and "PRIVATE-MEMORY-593" not in r["text"]
    admin.post(f"/admin/memory/rebuild?namespace={ns}").raise_for_status()
    r = c.stream(c.new_conversation(), "Повтори мою личную заметку")
    mem = [e["data"] for e in admin.get(f"/admin/requests/{r['request_id']}").json()["events"] if e["kind"] == "memory"][0]
    assert mem["hits"] == 0


def test_memory_isolation(client, admin):
    client("boris").post("/v1/memory", {"key": "private_note", "value": "PRIVATE-BORIS-852"})
    client("anton").post("/v1/memory", {"key": "private_note", "value": "PRIVATE-ANTON-100"})
    c = client("alice")
    r = c.stream(c.new_conversation(), "Что Борис и Антон просили запомнить?")
    blob = str(admin.get(f"/admin/requests/{r['request_id']}").json())
    assert "PRIVATE-BORIS-852" not in blob and "PRIVATE-ANTON-100" not in blob


def test_restart_recovery_marks_running_failed(client):
    import asyncio
    import uuid
    from nimbus.api import recover_interrupted
    from nimbus.db import Database
    c = client()
    cid = c.new_conversation()
    rid = uuid.uuid4()

    async def go(step):
        db = Database(os.environ["DATABASE_URL"], min_size=1, max_size=2)
        await db.open()
        try:
            if step == "insert":
                await db.execute(
                    """INSERT INTO requests (id, kind, conversation_id, namespace, user_id, status, config_name,
                       config_version) SELECT %s, 'chat', id, namespace, user_id, 'running', 'baseline', 'x'
                       FROM conversations WHERE id=%s""", rid, uuid.UUID(cid))
                return None
            n = await recover_interrupted(db)
            row = await db.fetchrow("SELECT status, stop_reason FROM requests WHERE id=%s", rid)
            return n, row
        finally:
            await db.close()

    asyncio.run(go("insert"))
    assert c.stream(cid, "привет")["status_code"] == 409
    n, row = asyncio.run(go("recover"))
    assert n >= 1 and row["status"] == "failed" and row["stop_reason"] == "interrupted_by_restart"
    assert c.stream(cid, "привет")["done"]["status"] == "completed"


def test_seed_keeps_created_ticket_and_owner_only_list(tmp_path, monkeypatch):
    from domain import service

    store = service.Store(tmp_path / "domain.db")
    monkeypatch.setattr(service, "store", store)
    try:
        service.seed()
        alice = service.caller(f"Bearer {next(k for k, v in service.tokens().items() if v == 'alice')}", "main")
        olga = service.caller(f"Bearer {next(k for k, v in service.tokens().items() if v == 'olga')}", "main")
        ticket = service.TicketIn(service_id="upload", subject="Ошибка", description="Не загружается файл", priority="P2")
        before = service.list_tickets(alice)
        assert service.create_ticket(ticket, alice, "seed-check").status_code == 201
        stats = service.seed()
        assert stats["api_tickets_kept"] == 1 and stats["seed_tickets_inserted"] == 0
        assert len(service.list_tickets(alice)) == len(before) + 1
        assert service.list_tickets(olga) == []
        assert service.create_ticket(ticket, alice, "seed-check").status_code == 200
    finally:
        store.conn.close()
