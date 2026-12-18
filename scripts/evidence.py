import json

from evals.summarize import RESULTS, latest, load
from nimbus.client import ApiClient
from scripts.export_traces import export


def main():
    rows = {r["case_id"]: r for r in load(latest("baseline"))}
    first = rows["eval-01"]
    message = first["steps"][0]
    cid = message["debug"]["conversation_id"]
    client = ApiClient.for_user(message["user_id"], first["namespace"])
    history = client.get(f"/v1/conversations/{cid}/messages").raise_for_status().json()
    restart = rows["eval-11"]["steps"][1]["restart"]
    assert restart["before"] != restart["after"]
    assert [m["content"] for m in history] == [message["text"], message["answer"]]
    out = RESULTS / "traces"
    out.mkdir(exist_ok=True, parents=True)
    (out / "history.json").write_text(json.dumps(
        {"conversation_id": cid, "restart": restart, "history": history}, ensure_ascii=False, indent=2))
    selected = {"source": message["request_id"],
                "recovery": rows["eval-17"]["steps"][1]["response"]["request_id"]}
    (out / "selected.json").write_text(json.dumps(selected, indent=2))
    for name, rid in selected.items():
        export(ApiClient.admin(), rid, name, out)


if __name__ == "__main__":
    main()
