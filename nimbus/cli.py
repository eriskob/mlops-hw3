import argparse
import sys
import uuid

from .client import ApiClient

HELP = """команды:
  /new                      новый диалог
  /remember ключ значение   сохранить факт
  /update ключ значение     изменить факт
  /forget ключ              удалить факт
  /memory                   список фактов
  /proposals                предложения обращений в диалоге
  /confirm [id]             подтвердить последнее (или указанное) предложение
  /history                  история диалога
  /cancel                   отменить последний запрос
  /quit                     выход"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="alice")
    ap.add_argument("--namespace", default="main")
    ap.add_argument("--conversation")
    args = ap.parse_args()
    c = ApiClient.for_user(args.user, args.namespace)
    me = c.get("/v1/me").json()
    cid = args.conversation or c.new_conversation()
    last_req = None
    print(f"user={me['user_id']} tenant={me['tenant_id']} role={me['role']} conversation={cid}")
    print("/help - список команд")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line.startswith("/"):
            cmd, *rest = line.split(maxsplit=2)
            if cmd == "/quit":
                return
            if cmd == "/help":
                print(HELP)
            elif cmd == "/new":
                cid = c.new_conversation()
                print(f"conversation={cid}")
            elif cmd in ("/remember", "/update") and len(rest) == 2:
                r = c.post("/v1/memory", {"key": rest[0], "value": rest[1]}) if cmd == "/remember" else \
                    c.put(f"/v1/memory/{rest[0]}", {"value": rest[1]})
                print(r.status_code, r.json())
            elif cmd == "/forget" and rest:
                r = c.delete(f"/v1/memory/{rest[0]}")
                print(r.status_code, r.json())
            elif cmd == "/memory":
                for m in c.get("/v1/memory").json():
                    print(f"- {m['key']} = {m['value']} (v{m['version']})")
            elif cmd == "/proposals":
                for p in c.get(f"/v1/conversations/{cid}/proposals").json():
                    print(f"- {p['proposal_id']} {p['status']} {p['ticket']['priority']} {p['ticket']['subject']}"
                          + (f" -> {p['ticket_id']}" if p["ticket_id"] else ""))
            elif cmd == "/confirm":
                props = c.get(f"/v1/conversations/{cid}/proposals").json()
                pending = [p for p in props if (rest and p["proposal_id"] == rest[0]) or (not rest and p["status"] == "pending")]
                if not pending:
                    print("нет ожидающих предложений")
                    continue
                p = pending[-1]
                print(f"подтверждаю {p['proposal_id']}: [{p['ticket']['priority']}] {p['ticket']['subject']}")
                code, body = c.confirm(p, f"cli-{uuid.uuid4().hex[:12]}")
                print(code, body)
            elif cmd == "/history":
                for m in c.get(f"/v1/conversations/{cid}/messages").json():
                    print(f"[{m['role']}] {m['content']}")
            elif cmd == "/cancel" and last_req:
                print(c.post(f"/v1/requests/{last_req}/cancel").json())
            else:
                print(HELP)
            continue

        def show(kind, data):
            if kind == "delta":
                sys.stdout.write(data["text"])
                sys.stdout.flush()
            elif kind == "tool" and data["status"] != "started":
                sys.stdout.write(f"\n  [tool {data['name']}: {data['status']}]\n")
            elif kind == "proposal":
                t = data["ticket"]
                sys.stdout.write(f"\n  [предложение {data['proposal_id']}: {t['priority']} {t['service_id']} "
                                 f"'{t['subject']}' - подтвердите командой /confirm]\n")

        res = c.stream(cid, line, on_event=show)
        last_req = res.get("request_id")
        if res["status_code"] != 200:
            print(f"ошибка {res['status_code']}: {res.get('error')}")
            continue
        d = res["done"] or {}
        m = d.get("metrics") or {}
        print(f"\n  [{d.get('status')}{' ' + d['stop_reason'] if d.get('stop_reason') else ''}; "
              f"ttft {m.get('ttft_ms')} ms; total {m.get('total_ms')} ms; llm {m.get('llm_calls')}; "
              f"tools {m.get('tool_calls')}; cost {m.get('cost_usd')}]")


if __name__ == "__main__":
    main()
