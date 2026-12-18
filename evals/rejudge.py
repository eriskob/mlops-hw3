import argparse
import json
from pathlib import Path

from nimbus.settings import load_config

from .judge import Judge
from .run_eval import CaseRunner, World, load_cases, remembered_from
from .summarize import summarize_run


class CachedJudge:
    def __init__(self, cache, judge):
        self.cache = cache
        self.judge = judge
        self.recalled = []

    def __call__(self, payload):
        key = (payload["question"], payload["answer"])
        old = self.cache.get(key)
        if old is not None and not old.get("error"):
            return old
        new = self.judge(payload)
        self.recalled.append({"question": payload["question"], "old_error": (old or {}).get("error"),
                              "new_error": new.get("error")})
        return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    cfg = load_config(manifest["config"])
    cases = {c["case_id"]: c for c in load_cases("dev,eval,own")}
    judge = Judge(manifest["config"])
    runner = CaseRunner(manifest["config"], manifest["run_id"], None, World(), cfg["retrieval"]["top_k"])
    raw = run_dir / "attempts.raw.jsonl"
    if not raw.exists():
        raw.write_bytes((run_dir / "attempts.jsonl").read_bytes())
    rows = [json.loads(l) for l in (run_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    log = []
    for r in rows:
        steps = [s for s in r.get("steps", []) if s.get("judge") is not None]
        if not any(s["judge"].get("error") for s in steps):
            continue
        cj = CachedJudge({(s["text"], s["answer"]): s["judge"] for s in steps}, judge)
        runner.judge = cj
        before = r["success"]
        for s in r["steps"]:
            s.pop("judge", None)
        r["checks"], r["metrics"] = runner.score(cases[r["case_id"]], r, remembered_from(cases[r["case_id"]]))
        r["success"] = all(v for v in r["checks"].values() if v is not None)
        r["rejudged"] = cj.recalled
        log.append({"case_id": r["case_id"], "attempt": r["attempt"], "before": before, "after": r["success"],
                    "recalled": cj.recalled})
        print(f"{r['case_id']:<8} a{r['attempt']} {'ok' if before else 'FAIL'} -> {'ok' if r['success'] else 'FAIL'} "
              f"judge calls repeated: {len(cj.recalled)}")
    (run_dir / "attempts.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n",
                                            encoding="utf-8")
    manifest.setdefault("rejudge", []).append({"items": log, "judge_spent": judge.spent})
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    s = summarize_run(run_dir)
    print(f"{run_dir.name}: success {s['full_success']['num']}/{s['full_success']['den']}")


if __name__ == "__main__":
    main()
