import datetime as dt
import json
import os
from pathlib import Path

from nimbus.client import ApiClient
from nimbus.settings import ROOT

RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
QUERY = "лимит синхронизации одной папки"


def search(admin, corpus, mode):
    r = admin.post("/admin/search", {"query": QUERY, "corpus": corpus, "mode": mode}).json()
    return [(h["document_id"], h["version"]) for h in r["results"]], " ".join(h["text"] for h in r["results"])


def main():
    admin = ApiClient.admin()
    corpus = "demo-" + dt.datetime.now().strftime("%m%d%H%M%S")
    log = {"corpus": corpus, "query": QUERY, "steps": []}

    def step(name, stats=None):
        found = {m: search(admin, corpus, m) for m in ("dense", "hybrid")}
        row = {"step": name, "index": stats, "dense": found["dense"][0], "hybrid": found["hybrid"][0],
               "old_text_visible": any("SYNC-OLD-1" in found[m][1] for m in found),
               "new_text_visible": any("SYNC-NEW-2" in found[m][1] for m in found)}
        log["steps"].append(row)
        s = stats or {}
        print(f"{name:<22} points_total={s.get('points_total')} current={s.get('points_current')} "
              f"embedded={s.get('embedded_chunks')} found={row['dense']} old={row['old_text_visible']} new={row['new_text_visible']}")

    step("index v1", admin.post(f"/admin/reindex?corpus={corpus}&path=experiments/update_v1.jsonl").json())
    step("reindex v1 again", admin.post(f"/admin/reindex?corpus={corpus}&path=experiments/update_v1.jsonl").json())
    step("index v2 (v1 obsolete)", admin.post(f"/admin/reindex?corpus={corpus}&path=experiments/update_v2.jsonl").json())
    step("reindex v2 again", admin.post(f"/admin/reindex?corpus={corpus}&path=experiments/update_v2.jsonl").json())
    ok = (log["steps"][1]["index"]["points_total"] == log["steps"][0]["index"]["points_total"]
          and log["steps"][2]["dense"] == [("demo_sync_limits", 2)] and not log["steps"][2]["old_text_visible"]
          and log["steps"][3]["index"]["embedded_chunks"] == 0)
    log["result"] = "ok" if ok else "FAIL"
    out = RESULTS / "demo"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"doc_update_{corpus}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(f"result {log['result']}  main corpus untouched, saved results/demo/doc_update_{corpus}.json")


if __name__ == "__main__":
    main()
