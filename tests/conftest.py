import os
import socket
import threading
import time
import uuid

import httpx
import pytest
import uvicorn

from nimbus import api as api_mod
from nimbus.client import ApiClient
from nimbus.knowledge import read_jsonl
from nimbus.llm import ScriptedLLM
from nimbus.settings import DATA_DIR, Env, load_config

TEST_CORPUS = "pytest"


class Script:
    def __init__(self):
        self.fn = None
        self.delay = 0.0

    def __call__(self, messages, tools, n):
        return self.fn(messages, tools, n)


def text_of(messages, role="user"):
    return [m["content"] for m in messages if m["role"] == role][-1]


def tool_results(messages):
    return [m for m in messages if m["role"] == "tool"]


def default_script(messages, tools, n):
    q = text_of(messages)
    done = tool_results(messages)
    if "тариф" in q.lower() and not done:
        return {"tools": [("get_account", {})]}
    if "обращение" in q.lower() and not done:
        return {"tools": [("create_ticket", {"service_id": "upload", "subject": "Медленная загрузка",
                                             "description": q[:200], "priority": "P2"})]}
    if done:
        return {"text": "По данным инструмента: " + done[-1]["content"][:200]}
    return {"text": "Лимит Team 1024 МиБ [upload_limits v2]."}


@pytest.fixture(scope="session")
def script():
    s = Script()
    s.fn = default_script
    return s


@pytest.fixture(scope="session")
def server(script):
    llm = ScriptedLLM(script)
    llm_holder = {"llm": llm}

    async def factory():
        cfg = load_config("baseline")
        cfg.raw["retrieval"]["corpus"] = TEST_CORPUS
        cfg.raw["budgets"]["tool_max_retries"] = 2
        svc = await api_mod.build_services(cfg=cfg, env=Env.from_os(), llm=llm_holder["llm"])
        await svc.kb.index_documents(read_jsonl(DATA_DIR / "knowledge.jsonl"), TEST_CORPUS)
        llm_holder["svc"] = svc
        return svc

    app = api_mod.create_app(factory)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(300):
        if srv.started:
            break
        time.sleep(0.1)
    assert srv.started, "test server did not start"
    base = f"http://127.0.0.1:{port}"
    yield {"url": base, "llm": llm, "holder": llm_holder, "app": app}
    srv.should_exit = True
    t.join(5)


@pytest.fixture()
def ns(server):
    name = f"t-pytest-{uuid.uuid4().hex[:10]}"
    r = httpx.post(f"{server['url']}/admin/namespaces/{name}/reset",
                   headers={"Authorization": f"Bearer {os.environ['ADMIN_TOKEN']}"}, timeout=30)
    r.raise_for_status()
    return name


@pytest.fixture()
def client(server, ns):
    def make(user="alice"):
        return ApiClient.for_user(user, ns, base_url=server["url"], timeout=30)
    return make


@pytest.fixture()
def admin(server):
    return ApiClient(base_url=server["url"], token=os.environ["ADMIN_TOKEN"])


@pytest.fixture(autouse=True)
def reset_script(script):
    script.fn = default_script
    yield
    script.fn = default_script

