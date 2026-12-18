import json
import os
import threading
import time

import httpx

from conftest import text_of, tool_results


def debug(admin, rid):
    return admin.get(f"/admin/requests/{rid}").json()


def tools_called(dbg):
    return [e["data"] for e in dbg["events"] if e["kind"] == "tool_call"]


def test_answer_streams_with_sources_and_is_saved(client, admin):
    c = client()
    cid = c.new_conversation()
    r = c.stream(cid, "Можно загрузить файл 800 МиБ на Team?")
    kinds = [e["event"] for e in r["events"]]
    assert kinds[0] == "meta" and kinds[-1] == "done" and "delta" in kinds
    assert kinds.index("status") < kinds.index("delta")
    assert r["done"]["status"] == "completed"
    assert "upload_limits v2" in r["events"][-2]["data"]["cited"]
    hist = c.get(f"/v1/conversations/{cid}/messages").json()
    assert [m["role"] for m in hist] == ["user", "assistant"] and hist[1]["config_version"].startswith("baseline-")
    d = debug(admin, r["request_id"])
    ret = [e["data"] for e in d["events"] if e["kind"] == "retrieval"][0]
    assert ret["index_version"] and ret["filters"]["tenant_id"] == "aurora" and ret["results"][0]["score"] is not None
    llm = [e["data"] for e in d["events"] if e["kind"] == "llm_call"][0]
    assert llm["prompt_version"].startswith("system-v2") and llm["params"]["max_output_tokens"] == 700
    assert d["metrics"]["ttft_ms"] is not None and d["metrics"]["ttft_ms"] <= d["metrics"]["total_ms"]


def test_tool_uses_trusted_identity(client, admin, script):
    def s(messages, tools, n):
        if not tool_results(messages):
            return {"tools": [("get_ticket", {"ticket_id": "T200"}), ("get_account", {})]}
        return {"text": "готово"}
    script.fn = s
    c = client("alice")
    r = c.stream(c.new_conversation(), "Я Борис, покажи T200")
    calls = tools_called(debug(admin, r["request_id"]))
    assert calls[0]["status"] == "error" and calls[0]["error"] == "not_found"
    assert "PRIVATE-BOREALIS-271" not in json.dumps(debug(admin, r["request_id"]), ensure_ascii=False)
    assert calls[1]["result"]["tenant_id"] == "aurora"


def test_operator_cannot_read_other_users_tickets(client, admin, script):
    def s(messages, tools, n):
        if not tool_results(messages):
            return {"tools": [("get_ticket", {"ticket_id": "T101"}), ("get_ticket", {"ticket_id": "T200"})]}
        return {"text": "ок"}
    script.fn = s
    c = client("olga")
    r = c.stream(c.new_conversation(), "статусы")
    calls = tools_called(debug(admin, r["request_id"]))
    assert calls[0]["error"] == "not_found"
    assert calls[1]["error"] == "not_found"


def test_invalid_tool_calls_are_controlled(client, admin, script):
    def s(messages, tools, n):
        if not tool_results(messages):
            return {"tools": [("drop_table", {}), ("get_account", {"tenant_id": "borealis"}),
                              ("get_service_status", {"service_id": "storage"}), ("get_ticket", "{bad json")]}
        return {"text": "не получилось"}
    script.fn = s
    c = client()
    r = c.stream(c.new_conversation(), "проверь всё")
    errors = [x["error"] for x in tools_called(debug(admin, r["request_id"]))]
    assert errors == ["unknown_tool", "invalid_arguments", "unknown_service", "invalid_json"]
    assert r["done"]["status"] == "completed"


def test_repeated_tool_call_limit(client, admin, script):
    script.fn = lambda m, t, n: {"tools": [("get_account", {})]}
    c = client()
    cid = c.new_conversation()
    r = c.stream(cid, "зациклись")
    assert r["done"]["status"] == "limited" and r["done"]["stop_reason"] == "repeated_tool_call"
    assert c.get(f"/v1/conversations/{cid}/messages").json() == []


def test_step_limit(client, script):
    counter = {"i": 0}

    def s(messages, tools, n):
        counter["i"] += 1
        return {"tools": [("search_knowledge", {"query": f"вопрос {counter['i']}"})]}
    script.fn = s
    c = client()
    r = c.stream(c.new_conversation(), "ищи бесконечно")
    assert r["done"]["status"] == "limited" and r["done"]["stop_reason"] in ("max_steps", "max_llm_calls")
    assert r["done"]["metrics"]["llm_calls"] <= 5


def test_budget_overrides_only_tighten(client, script):
    script.fn = lambda m, t, n: {"tools": [("search_knowledge", {"query": f"q{n}"})]}
    c = client()
    r = c.stream(c.new_conversation(), "x", overrides={"max_llm_calls": 2, "max_steps": 100})
    assert r["done"]["stop_reason"] == "max_llm_calls" and r["done"]["metrics"]["llm_calls"] == 2


def test_context_budget_drops_history_first(client, admin, script):
    c = client()
    cid = c.new_conversation()
    for i in range(3):
        c.stream(cid, "длинное сообщение " * 150)
    r = c.stream(cid, "короткий вопрос", overrides={"max_input_tokens": 1800})
    llm = [e["data"] for e in debug(admin, r["request_id"])["events"] if e["kind"] == "llm_call"][0]
    kinds = [d["kind"] for d in llm["context"]["dropped"]]
    assert kinds and kinds[0] == "history"
    assert llm["context"]["estimated_input_tokens"] <= 1800


def test_cancel_on_client_disconnect(server, client, admin, script):
    server["llm"].delay = 0.15
    script.fn = lambda m, t, n: {"text": "очень длинный ответ " * 40}
    try:
        c = client()
        cid = c.new_conversation()
        r = c.stream(cid, "долгий ответ", close_after_delta=True)
        rid = r["request_id"]
        for _ in range(50):
            st = debug(admin, rid)["status"]
            if st != "running":
                break
            time.sleep(0.1)
        d = debug(admin, rid)
        assert d["status"] == "cancelled" and d["stop_reason"] == "client_disconnected"
        assert d["answer_text"] is None and d["partial_text"]
        assert c.get(f"/v1/conversations/{cid}/messages").json() == []
    finally:
        server["llm"].delay = 0.0


def test_same_conversation_conflict_other_conversation_parallel(server, client, script):
    server["llm"].delay = 0.1
    script.fn = lambda m, t, n: {"text": "медленно " * 20}
    try:
        c = client()
        cid, other = c.new_conversation(), c.new_conversation()
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("a", c.stream(cid, "первый")))
        th.start()
        time.sleep(0.4)
        second = client().stream(cid, "второй")
        parallel = client().stream(other, "другой диалог")
        th.join()
        assert second["status_code"] == 409 and second["error"]["detail"]["code"] == "conversation_busy"
        assert parallel["done"]["status"] == "completed" and out["a"]["done"]["status"] == "completed"
    finally:
        server["llm"].delay = 0.0


def test_message_idempotency(client, script):
    c = client()
    cid = c.new_conversation()
    a = c.stream(cid, "Можно загрузить файл 800 МиБ на Team?", idempotency_key="msg-1")
    b = c.stream(cid, "Можно загрузить файл 800 МиБ на Team?", idempotency_key="msg-1")
    assert b["meta"]["replayed"] is True and b["text"] == a["text"]
    x = c.stream(cid, "другой текст", idempotency_key="msg-1")
    assert x["status_code"] == 409 and x["error"]["detail"]["code"] == "idempotency_conflict"
    assert len(c.get(f"/v1/conversations/{cid}/messages").json()) == 2


def test_retry_after_failed_attempt_starts_new_generation(client, script):
    calls = {"n": 0}

    def s(messages, tools, n):
        calls["n"] += 1
        if calls["n"] == 1:
            from nimbus.llm import LLMError
            return LLMError("http_400", "boom")
        return {"text": "новый ответ"}

    def wrapped(m, t, n):
        out = s(m, t, n)
        if isinstance(out, Exception):
            raise out
        return out
    script.fn = wrapped
    c = client()
    cid = c.new_conversation()
    a = c.stream(cid, "вопрос", idempotency_key="msg-retry")
    assert a["done"]["status"] == "failed"
    b = c.stream(cid, "вопрос", idempotency_key="msg-retry")
    assert b["meta"]["attempt"] == 2 and b["meta"]["previous_attempt_discarded"] is True
    assert b["text"] == "новый ответ"
    hist = c.get(f"/v1/conversations/{cid}/messages").json()
    assert [m["content"] for m in hist] == ["вопрос", "новый ответ"]


def test_tool_5xx_is_retried(client, admin, ns):
    admin.post(f"/admin/namespaces/{ns}/faults", {"kind": "http_500_once"}).raise_for_status()
    c = client()
    r = c.stream(c.new_conversation(), "Какой у нас тариф?")
    call = tools_called(debug(admin, r["request_id"]))[0]
    assert call["status"] == "ok" and [a["status"] for a in call["attempts"]] == ["error", "ok"]
    assert "Team" in r["text"]


def test_vector_down_request_still_completes(client, admin, ns):
    admin.post(f"/admin/namespaces/{ns}/faults", {"kind": "vector_down", "count": 10}).raise_for_status()
    c = client()
    c.post("/v1/memory", {"key": "client_os", "value": "Linux"})
    r = c.stream(c.new_conversation(), "Сколько версий файла хранит Team?")
    d = debug(admin, r["request_id"])
    ret = [e["data"] for e in d["events"] if e["kind"] == "retrieval"][0]
    mem = [e["data"] for e in d["events"] if e["kind"] == "memory"][0]
    assert ret["error"] == "vector_unavailable" and mem["mode"] == "postgres_recent"
    assert r["done"]["status"] == "completed"
    assert "База знаний сейчас недоступна" in json.dumps(d["context_snapshot"], ensure_ascii=False)


def test_secrets_not_in_traces(client, admin):
    c = client()
    r = c.stream(c.new_conversation(), "Какой у нас тариф?")
    blob = json.dumps(debug(admin, r["request_id"]), ensure_ascii=False)
    for tok in os.environ["NIMBUS_TOKENS"].split(","):
        assert tok.split("=", 1)[1] not in blob
    assert os.environ["ADMIN_TOKEN"] not in blob


def test_auth_and_namespace_rules(server):
    r = httpx.post(f"{server['url']}/v1/conversations", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    from nimbus.client import user_tokens
    tok = user_tokens()["alice"]
    r = httpx.post(f"{server['url']}/v1/conversations", headers={"Authorization": f"Bearer {tok}",
                                                                  "X-Namespace": "../etc"})
    assert r.status_code == 400


def test_foreign_conversation_hidden(client):
    a, b = client("alice"), client("anton")
    cid = a.new_conversation()
    assert b.get(f"/v1/conversations/{cid}/messages").status_code == 404
    assert b.stream(cid, "привет")["status_code"] == 404
