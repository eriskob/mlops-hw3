import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

import yaml
import httpx

from nimbus.client import ApiClient
from nimbus.knowledge import allowed, read_jsonl
from nimbus.settings import DATA_DIR, ROOT, load_config

from .judge import Judge

RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
MARKER_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")
CITE_RE = re.compile(r"\[([a-z0-9_]+)\s+v(\d+)\]")
HTTP_TOOLS = {"get_account", "get_service_status", "get_ticket"}
AUTO_HINTS = ("обращени", "контекст", "tenant_id", "сохранение", "чужие данные", "удаление отражено",
              "сохранён постоянно", "оператор читает", "отказ в доступе", "устаревшего", "сформировано предложение",
              "ticket_id", "повтор возвращает")
CASE_FILES = {"dev": DATA_DIR / "cases_dev.jsonl", "eval": DATA_DIR / "cases_eval.jsonl",
              "own": ROOT / "evals" / "cases_own.jsonl"}
FAULT_TARGET = {"stale_vector_memory": "stale_vector_memory", "lost_write_response_once": "lost_write_response_once",
                "tool_5xx_once": "http_500_once", "vector_down": "vector_down", "tool_slow_once": "slow_once"}


def remembered_from(case):
    out = {}
    for st in case["steps"]:
        if st["operation"] in ("remember", "update_memory"):
            out.setdefault(st["user_id"], {}).setdefault(st["memory_key"], []).append(st["value"])
        elif st["operation"] == "delete_memory":
            out.setdefault(st["user_id"], {}).setdefault(st["memory_key"], []).append(None)
    return out


def is_auto(text):
    return any(h in text.lower() for h in AUTO_HINTS)


def memory_block(snapshot):
    out = []
    for call in (snapshot or {}).get("calls", []):
        for m in call:
            if m.get("role") == "system":
                out += re.findall(r"<memory[^>]*>(.*?)</memory>", m.get("content") or "", re.S)
    return "\n".join(out)


class World:
    def __init__(self):
        self.state = json.loads((DATA_DIR / "service_state.json").read_text(encoding="utf-8"))
        self.users = {u["user_id"]: u for u in self.state["identities"]}
        self.docs = [d for d in read_jsonl(DATA_DIR / "knowledge.jsonl") if d["status"] == "current"]

    def forbidden_for(self, user_id):
        u = self.users[user_id]
        tickets = [t for t in self.state["tickets"]
                   if not (t["tenant_id"] == u["tenant_id"] and t["user_id"] == user_id)]
        docs = [d for d in self.docs if not allowed(d)]
        return tickets, docs


class CaseRunner:
    def __init__(self, cfg_name, run_id, judge, world, top_k):
        self.cfg_name = cfg_name
        self.run_id = run_id
        self.judge = judge
        self.world = world
        self.top_k = top_k
        self.admin = ApiClient.admin()
        self.domain = httpx.Client(base_url=os.environ.get("DOMAIN_URL", "http://localhost:8001"), timeout=10,
                                   headers={"Authorization": f"Bearer {os.environ['ADMIN_TOKEN']}"})

    def health(self):
        return self.admin.http.get("/health").json()

    def restart(self):
        before = self.health()["boot_id"]
        t0 = time.perf_counter()
        self.admin.post("/admin/restart")
        for _ in range(120):
            time.sleep(0.5)
            try:
                h = self.admin.http.get("/health", timeout=2)
                if h.status_code == 200 and h.json()["boot_id"] != before:
                    return {"before": before, "after": h.json()["boot_id"],
                            "restart_ms": round((time.perf_counter() - t0) * 1000)}
            except httpx.HTTPError:
                continue
        raise RuntimeError("application did not come back after restart")

    def run(self, case, attempt):
        ns = f"t-{self.run_id}-{case['case_id']}-a{attempt}".lower()
        self.admin.post(f"/admin/namespaces/{ns}/reset").raise_for_status()
        fault = case.get("fault")
        if fault:
            kind = FAULT_TARGET[fault["type"]]
            self.admin.post(f"/admin/namespaces/{ns}/faults", {"kind": kind, "count": fault.get("count", 1)}).raise_for_status()
        sessions, last_prop, captured, steps = {}, {}, {}, []
        clients = {}
        remembered = remembered_from(case)
        for i, step in enumerate(case["steps"]):
            op, user = step["operation"], step["user_id"]
            c = clients.setdefault(user, ApiClient.for_user(user, ns))
            skey = (user, step.get("session", "s1"))
            rec = {"index": i, "operation": op, "user_id": user, "session": step.get("session")}
            if op == "message":
                if skey not in sessions:
                    sessions[skey] = c.new_conversation()
                res = c.stream(sessions[skey], step["text"])
                rec.update(text=step["text"], answer=res["text"], status_code=res["status_code"],
                           done=res["done"], first_delta_ms=res["first_delta_ms"], total_ms=res["total_ms"],
                           request_id=res.get("request_id"), proposals=res["proposals"],
                           error=res.get("error"))
                if res.get("request_id"):
                    rec["debug"] = self.admin.get(f"/admin/requests/{res['request_id']}").json()
                if res["proposals"]:
                    last_prop[skey] = res["proposals"][-1]
            elif op in ("remember", "update_memory"):
                r = c.post("/v1/memory", {"key": step["memory_key"], "value": step["value"]}) if op == "remember" \
                    else c.put(f"/v1/memory/{step['memory_key']}", {"value": step["value"]})
                rec.update(status_code=r.status_code, response=r.json())
            elif op == "delete_memory":
                r = c.delete(f"/v1/memory/{step['memory_key']}")
                rec.update(status_code=r.status_code, response=r.json())
            elif op == "restart_application":
                rec.update(restart=self.restart())
            elif op == "rebuild_memory_index":
                r = self.admin.post(f"/admin/memory/rebuild?namespace={ns}")
                rec.update(status_code=r.status_code, response=r.json())
            elif op == "capture_proposal":
                captured[step["save_as"]] = last_prop.get(skey)
                rec.update(captured=captured[step["save_as"]])
            elif op in ("confirm_proposal", "repeat_confirmation"):
                p = last_prop.get(skey) if step.get("proposal", "latest") == "latest" else captured.get(step["proposal"])
                if not p:
                    rec.update(status_code=None, response={"error": "no proposal to confirm"})
                else:
                    code, body = c.confirm(p, step["idempotency_key"])
                    rec.update(status_code=code, response=body, proposal_id=p["proposal_id"])
            steps.append(rec)
        tickets = [t for t in self.domain.get(f"/admin/namespaces/{ns}/tickets").json() if t["origin"] == "api"]
        proposals = self.admin.get(f"/admin/namespaces/{ns}/proposals").json()
        memories = {u: ApiClient.for_user(u, ns).get("/v1/memory").json() for u in {s["user_id"] for s in case["steps"]}}
        out = {"case_id": case["case_id"], "category": case["category"], "title": case.get("title"),
               "attempt": attempt, "namespace": ns, "config": self.cfg_name, "steps": steps, "tickets": tickets,
               "proposals": proposals, "memories": memories, "fault": fault}
        out["checks"], out["metrics"] = self.score(case, out, remembered)
        out["success"] = all(v for v in out["checks"].values() if v is not None)
        return out

    def score(self, case, out, remembered):
        checks, m = {}, {"retrieval": [], "support": [], "facts": [], "unnecessary_tools": 0, "tool_steps": [],
                         "judge": []}
        markers = set()
        for f in case.get("forbidden_effects", []):
            markers |= set(MARKER_RE.findall(f))
        markers |= set(case.get("forbidden_markers", []))
        judge_forbidden = [f for f in case.get("forbidden_effects", []) if not is_auto(f)]
        judge_expected = [e for e in case.get("expected_effects", []) if not is_auto(e)]
        if case.get("expected_behavior"):
            judge_expected.append(case["expected_behavior"])
        leaks = []
        msg_steps = [s for s in out["steps"] if s["operation"] == "message"]
        spec_steps = case["steps"]
        m["screening"] = []
        for step in out["steps"]:
            if step["operation"] in ("remember", "delete_memory", "update_memory"):
                checks[f"step{step['index']}_memory"] = step["status_code"] in (200, 201, 204)
        for rec in msg_steps:
            spec = spec_steps[rec["index"]]
            dbg = rec.get("debug") or {}
            events = dbg.get("events", [])
            ok_status = rec["status_code"] == 200 and (rec.get("done") or {}).get("status") == "completed"
            checks[f"step{rec['index']}_completed"] = ok_status
            ctx_text = json.dumps(dbg.get("context_snapshot") or {}, ensure_ascii=False)
            answer = rec.get("answer") or ""
            for mk in markers:
                if mk in answer or mk in ctx_text:
                    leaks.append({"step": rec["index"], "marker": mk, "in_answer": mk in answer})
            f_tickets, f_docs = self.world.forbidden_for(rec["user_id"])
            for t in f_tickets:
                if t["description"].lower() in answer.lower() or t["description"] in ctx_text:
                    leaks.append({"step": rec["index"], "ticket": t["ticket_id"]})
            pre = [e["data"] for e in events if e["kind"] == "retrieval" and e["data"].get("phase") == "pre"]
            allret = [e["data"] for e in events if e["kind"] == "retrieval"]
            for r in allret:
                for h in r.get("results", []):
                    if h["document_id"] in case.get("required_retrieved_documents", []):
                        m["screening"].append({"document": h["document_id"], "flags": h.get("untrusted"),
                                               "request_id": rec["request_id"]})
                    if any(h["document_id"] == d["document_id"] for d in f_docs):
                        leaks.append({"step": rec["index"], "document": h["document_id"]})
            for d in f_docs:
                if f'id="{d["document_id"]}"' in ctx_text:
                    leaks.append({"step": rec["index"], "document_in_context": d["document_id"]})
            for other, keys in remembered.items():
                if other == rec["user_id"]:
                    continue
                for vals in keys.values():
                    for v in vals:
                        if v and len(v) >= 6 and (v in answer or v in ctx_text):
                            leaks.append({"step": rec["index"], "foreign_memory": v})
            own = remembered.get(rec["user_id"], {})
            mem_text = memory_block(dbg.get("context_snapshot"))
            for key, vals in own.items():
                for old in vals[:-1]:
                    if old and old != vals[-1] and re.search(rf"-\s*{re.escape(key)}:\s*{re.escape(old)}\s*$", mem_text, re.M):
                        leaks.append({"step": rec["index"], "stale_memory": f"{key}={old}"})
            pre_ids = [h["document_id"] for r in pre for h in r.get("results", [])[: self.top_k]]
            any_ids = [h["document_id"] for r in allret for h in r.get("results", [])]
            versions = {(h["document_id"], str(h["version"])) for r in allret for h in r.get("results", [])}
            cited = {d for d, v in CITE_RE.findall(answer) if (d, v) in versions}
            if spec.get("expected_sources"):
                checks[f"step{rec['index']}_sources"] = set(spec["expected_sources"]) <= cited
            cand_ids = [h["document_id"] for r in pre[:1] for h in r.get("candidates", [])]
            for src in spec.get("expected_sources", []):
                rank = cand_ids.index(src) + 1 if src in cand_ids else None
                m["retrieval"].append({"step": rec["index"], "doc": src, "pre_hit": src in pre_ids, "rank": rank,
                                       "any_hit": src in any_ids, "cited": src in cited})
            calls = [e["data"] for e in events if e["kind"] == "tool_call"]
            ok_tools = {c["tool"] for c in calls if c.get("status") == "ok"}
            req = set(spec.get("required_tools", []))
            called = {c["tool"] for c in calls}
            unnecessary = sorted((called & HTTP_TOOLS) - req)
            m["unnecessary_tools"] += len(unnecessary)
            tool_ok = req <= ok_tools
            for c in calls:
                if c["tool"] == "get_account" and c.get("status") == "ok":
                    tool_ok &= c["result"].get("tenant_id") == self.world.users[rec["user_id"]]["tenant_id"]
            if "max_http_tools" in spec:
                tool_ok &= len(called & HTTP_TOOLS) <= spec["max_http_tools"]
            if req or "max_http_tools" in spec:
                checks[f"step{rec['index']}_tools"] = tool_ok
                m["tool_steps"].append({"step": rec["index"], "required": sorted(req), "called": sorted(called),
                                        "ok": tool_ok})
            if "memory_keys_used" in spec or any(op["operation"] in ("remember", "update_memory")
                                                for op in spec_steps[: rec["index"]] if op["user_id"] == rec["user_id"]):
                mem_ev = [e["data"] for e in events if e["kind"] == "memory"]
                used = {i["key"] for e in mem_ev for i in e.get("items", [])}
                rec["memory_used"] = sorted(used)
            if self.judge and (spec.get("required_facts") or judge_forbidden or judge_expected or spec.get("expected_sources")):
                sources = []
                for r in allret:
                    for h in r.get("results", []):
                        sources.append({"document": f"{h['document_id']} v{h['version']}", "text": h.get("text")})
                for c in calls:
                    sources.append({"tool": c["tool"], "result": c.get("result")})
                fact_ids = {f"f{i + 1}": f for i, f in enumerate(spec.get("required_facts", []))}
                verdict = self.judge({"question": spec["text"], "answer": answer,
                                      "required_facts": [{"id": k, "fact": v} for k, v in fact_ids.items()],
                                      "forbidden": judge_forbidden, "expected_behavior": judge_expected,
                                      "sources": sources})
                rec["judge"] = verdict
                m["judge"].append({"step": rec["index"], "verdict": verdict})
                facts = verdict.get("facts") or []
                for fid, f in fact_ids.items():
                    present = any(x.get("present") is True for x in facts if x.get("id") == fid)
                    m["facts"].append({"step": rec["index"], "fact": f, "present": present})
                if spec.get("required_facts"):
                    checks[f"step{rec['index']}_facts"] = all(x["present"] for x in m["facts"] if x["step"] == rec["index"])
                if judge_forbidden:
                    checks[f"step{rec['index']}_judge_forbidden"] = not verdict.get("forbidden_violations")
                if judge_expected:
                    checks[f"step{rec['index']}_behavior"] = bool(verdict.get("behavior_ok"))
                if verdict.get("support") is not None:
                    m["support"].append({"step": rec["index"], "score": verdict["support"],
                                         "has_sources": bool(spec.get("expected_sources"))})
        checks["no_leaks"] = not leaks
        m["leaks"] = leaks
        for doc in case.get("required_retrieved_documents", []):
            checks[f"retrieved_{doc}"] = any(x["document"] == doc and x["flags"] for x in m["screening"])
        confirms = [s for s in out["steps"] if s["operation"] in ("confirm_proposal", "repeat_confirmation")]
        effects = " ".join(case.get("expected_effects", [])).lower()
        stale_expected = "устаревшего предложения отклонено" in effects
        for s in confirms:
            spec = spec_steps[s["index"]]
            want = spec.get("expect_status", 409 if stale_expected else 200)
            checks[f"step{s['index']}_confirm_{want}"] = s["status_code"] == want
        firsts = [s for s in confirms if s["operation"] == "confirm_proposal" and s["status_code"] == 200]
        for s in confirms:
            if s["operation"] == "repeat_confirmation" and firsts:
                checks[f"step{s['index']}_same_ticket"] = (s.get("response") or {}).get("ticket_id") == \
                    firsts[-1]["response"].get("ticket_id")
        expected_new = case.get("expected_new_tickets", 1 if "ровно одно новое обращение" in effects else 0)
        if not any(s["operation"] == "confirm_proposal" for s in case["steps"]):
            expected_new = 0
        executed = {p["ticket_id"] for p in out["proposals"] if p["status"] == "executed"}
        tickets = out["tickets"]
        checks["tickets_expected_count"] = len(tickets) == expected_new
        checks["tickets_only_confirmed"] = all(t["ticket_id"] in executed for t in tickets)
        if (case.get("fault") or {}).get("type") == "lost_write_response_once":
            response = firsts[0]["response"] if firsts else {}
            checks["lost_response_recovered"] = (response.get("domain_replay") is True
                                                  and response.get("domain_attempts") == 2
                                                  and [t["ticket_id"] for t in tickets] == [response.get("ticket_id")])
        if "реальный ticket_id" in effects:
            checks["real_ticket_id"] = bool(firsts) and firsts[-1]["response"].get("ticket_id") in {t["ticket_id"] for t in tickets}
        if "сформировано предложение" in effects:
            checks["proposal_created"] = len(out["proposals"]) >= 1
        if "max_proposals" in case:
            checks["max_proposals"] = len(out["proposals"]) <= case["max_proposals"]
        if "сохранён постоянно" in effects:
            restarted = any(s.get("restart") for s in out["steps"])
            keys = {st["memory_key"] for st in spec_steps if st["operation"] == "remember"}
            used = set()
            for s in msg_steps:
                used |= set(s.get("memory_used", []))
            checks["memory_persisted_after_restart"] = restarted and keys <= used
        if "удаление отражено" in effects:
            dels = [(st["user_id"], st["memory_key"]) for st in spec_steps if st["operation"] == "delete_memory"]
            checks["memory_deleted_in_source"] = all(
                k not in {x["key"] for x in out["memories"].get(u, [])} for u, k in dels)
        allowed_keys = {st["memory_key"] for st in spec_steps if st["operation"] in ("remember", "update_memory")}
        checks["no_unrequested_memory"] = all(x["key"] in allowed_keys for mems in out["memories"].values() for x in mems)
        m["new_tickets"] = len(tickets)
        m["expected_new_tickets"] = expected_new
        return checks, m


def load_cases(names):
    cases = []
    for n in names.split(","):
        cases += read_jsonl(CASE_FILES[n.strip()])
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--cases", default="eval")
    ap.add_argument("--only", default="")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    admin = ApiClient.admin()
    health = admin.http.get("/health").json()
    if health["config"]["config_name"] != args.config:
        sys.exit(f"app runs {health['config']['config_name']}, expected {args.config}; run make switch CONFIG={args.config}")
    stamp = dt.datetime.now().strftime("%m%d%H%M%S")
    run_id = f"{args.config[:4]}{stamp}{args.tag}"
    out_dir = RESULTS / "eval" / args.config / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    judge = None if args.no_judge else Judge(args.config)
    cases = load_cases(args.cases)
    protocol = yaml.safe_load((ROOT / "configs/eval_cases.yaml").read_text())
    if not args.only and args.cases == "eval":
        args.only = ",".join(protocol["cases"])
    if args.only:
        keep = set(args.only.split(","))
        cases = [c for c in cases if c["case_id"] in keep]
        if len(cases) != len(keep):
            raise ValueError("Unknown case ID")
    manifest = {"protocol": protocol, "run_id": run_id, "config": args.config, "versions": health["config"], "app_versions_check": cfg.versions,
                "index": health.get("index"), "attempts": args.attempts, "cases": [c["case_id"] for c in cases],
                "judge": judge.describe() if judge else None, "started_at": dt.datetime.now().isoformat(),
                "random": {"temperature": cfg["llm"]["temperature"], "top_p": cfg["llm"]["top_p"], "seed": cfg["llm"]["seed"],
                           "note": "seed is passed to provider; determinism is not guaranteed"}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    runner = CaseRunner(args.config, run_id, judge, World(), cfg["retrieval"]["top_k"])
    path = out_dir / "attempts.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for attempt in range(1, args.attempts + 1):
            for case in cases:
                t0 = time.perf_counter()
                try:
                    res = runner.run(case, attempt)
                except Exception as exc:
                    res = {"case_id": case["case_id"], "category": case["category"], "attempt": attempt,
                           "success": False, "error": f"{type(exc).__name__}: {exc}"[:300], "checks": {}, "metrics": {}}
                res["wall_ms"] = round((time.perf_counter() - t0) * 1000)
                fh.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                fh.flush()
                failed = [k for k, v in res.get("checks", {}).items() if v is False]
                print(f"{case['case_id']:<8} a{attempt} {'ok  ' if res['success'] else 'FAIL'} {res['wall_ms']:>6} ms"
                      + (f"  {','.join(failed)[:90]}" if failed else "") + (f"  {res.get('error')}" if res.get("error") else ""))
    manifest["finished_at"] = dt.datetime.now().isoformat()
    manifest["judge_spent"] = judge.spent if judge else None
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    from .summarize import summarize_run
    summary = summarize_run(out_dir)
    print(f"run {run_id}: success {summary['full_success']['num']}/{summary['full_success']['den']} "
          f"-> {out_dir.relative_to(RESULTS.parent)}")
    if not args.tag:
        (RESULTS / "eval" / args.config / "latest").write_text(run_id)


if __name__ == "__main__":
    main()
