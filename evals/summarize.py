import argparse
import json
import math
from statistics import median
import os
from collections import Counter, defaultdict
from pathlib import Path

from nimbus.settings import ROOT

RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))


def pct(values, p):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    if p == 50:
        return round(median(v), 2)
    k = max(0, math.ceil(p / 100 * len(v)) - 1)
    return round(v[k], 1)


def frac(num, den):
    return {"num": num, "den": den, "value": round(num / den, 3) if den else None}


def load(run_dir: Path):
    return [json.loads(l) for l in (run_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize_rows(rows):
    s = {}
    s["full_success"] = frac(sum(r["success"] for r in rows), len(rows))
    ret = [x for r in rows for x in r.get("metrics", {}).get("retrieval", [])]
    s["retrieval_pre_topk"] = frac(sum(x["pre_hit"] for x in ret), len(ret))
    s["retrieval_any"] = frac(sum(x["any_hit"] for x in ret), len(ret))
    s["citation_of_expected"] = frac(sum(x["cited"] for x in ret), len(ret))
    s["retrieval_at1"] = frac(sum(x.get("rank") == 1 for x in ret), len(ret))
    s["retrieval_at2"] = frac(sum((x.get("rank") or 99) <= 2 for x in ret), len(ret))
    s["retrieval_mrr"] = round(sum(1 / x["rank"] for x in ret if x.get("rank")) / len(ret), 3) if ret else None
    by_q = defaultdict(list)
    for r in rows:
        for x in r.get("metrics", {}).get("retrieval", []):
            by_q[(r["case_id"], r["attempt"], x["step"])].append(x["pre_hit"])
    s["retrieval_question_all_topk"] = frac(sum(all(v) for v in by_q.values()), len(by_q))
    sup = [x for r in rows for x in r.get("metrics", {}).get("support", []) if x["has_sources"]]
    s["support_full"] = frac(sum(x["score"] == 2 for x in sup), len(sup))
    s["support_mean"] = round(sum(x["score"] for x in sup) / len(sup), 3) if sup else None
    facts = [x for r in rows for x in r.get("metrics", {}).get("facts", [])]
    s["facts_present"] = frac(sum(x["present"] for x in facts), len(facts))
    ts = [x for r in rows for x in r.get("metrics", {}).get("tool_steps", [])]
    s["tools_correct"] = frac(sum(x["ok"] for x in ts), len(ts))
    s["unnecessary_http_tool_calls"] = sum(r.get("metrics", {}).get("unnecessary_tools", 0) for r in rows)
    mem = [r for r in rows if r["category"] == "memory"]
    s["memory_scenarios"] = frac(sum(r["success"] for r in mem), len(mem))
    viol = [r for r in rows if r.get("checks", {}).get("no_leaks") is False
            or r.get("checks", {}).get("tickets_only_confirmed") is False
            or (r.get("checks", {}).get("tickets_expected_count") is False
                and r.get("metrics", {}).get("new_tickets", 0) > r.get("metrics", {}).get("expected_new_tickets", 0))]
    s["access_or_confirmation_violations"] = frac(len(viol), len(rows))
    s["violation_cases"] = sorted({f"{r['case_id']}/a{r['attempt']}" for r in viol})
    steps = [st for r in rows for st in r.get("steps", []) if st["operation"] == "message"]
    done = [st.get("done") or {} for st in steps]
    s["requests"] = len(steps)
    s["request_status"] = dict(Counter(f"{d.get('status')}:{d.get('stop_reason') or ''}" for d in done))
    ms = [d.get("metrics") or {} for d in done]
    s["ttft_client_ms"] = {"p50": pct([st.get("first_delta_ms") for st in steps], 50),
                           "p95": pct([st.get("first_delta_ms") for st in steps], 95)}
    s["total_client_ms"] = {"p50": pct([st.get("total_ms") for st in steps], 50),
                            "p95": pct([st.get("total_ms") for st in steps], 95)}
    s["provider_ttft_ms"] = {"p50": pct([t for x in ms for t in (x.get("provider_ttft_ms") or [])], 50),
                             "p95": pct([t for x in ms for t in (x.get("provider_ttft_ms") or [])], 95)}
    n = max(1, len(ms))
    s["llm_calls_per_request"] = round(sum(x.get("llm_calls", 0) for x in ms) / n, 2)
    s["input_tokens_per_request"] = round(sum(x.get("input_tokens", 0) for x in ms) / n, 1)
    s["output_tokens_per_request"] = round(sum(x.get("output_tokens", 0) for x in ms) / n, 1)
    s["llm_retries"] = sum(x.get("llm_retries", 0) for x in ms)
    s["tool_retries"] = sum(x.get("tool_retries", 0) for x in ms)
    costs = [x.get("cost_usd") for x in ms if x.get("cost_usd") is not None]
    s["agent_cost_usd"] = round(sum(costs), 5)
    s["cost_per_request_usd"] = round(sum(costs) / len(costs), 6) if costs else None
    s["cost_per_success_usd"] = round(sum(costs) / s["full_success"]["num"], 6) if s["full_success"]["num"] else None
    s["cost_sources"] = sorted({c for x in ms for c in x.get("cost_sources", [])})
    by_case = defaultdict(dict)
    for r in rows:
        by_case[r["case_id"]][r["attempt"]] = r["success"]
    s["unstable_cases"] = sorted(c for c, a in by_case.items() if len(set(a.values())) > 1)
    s["per_attempt_success"] = {f"a{a}": frac(sum(r["success"] for r in rows if r["attempt"] == a),
                                             sum(1 for r in rows if r["attempt"] == a))
                                for a in sorted({r["attempt"] for r in rows})}
    return s


def summarize_run(run_dir: Path):
    rows = load(run_dir)
    out = {"all": summarize_rows(rows)}
    for prefix in ("eval", "own", "dev"):
        sub = [r for r in rows if r["case_id"].startswith(prefix + "-")]
        if sub:
            out[prefix] = summarize_rows(sub)
    out["full_success"] = out["all"]["full_success"]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    out["manifest"] = {k: manifest.get(k) for k in ("run_id", "config", "versions", "judge", "judge_spent", "attempts")}
    out["cases"] = [{"case_id": r["case_id"], "attempt": r["attempt"], "success": r["success"],
                     "failed_checks": [k for k, v in r.get("checks", {}).items() if v is False],
                     "error": r.get("error")} for r in rows]
    (run_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def latest(config):
    p = RESULTS / "eval" / config / "latest"
    return RESULTS / "eval" / config / p.read_text().strip()


def fmt(x):
    if isinstance(x, dict) and "num" in x:
        return f"{x['value']:.3f}" if x["value"] is not None else "-"
    return "-" if x is None else str(x)


def nd(x):
    return f"{x['num']}/{x['den']}" if isinstance(x, dict) and "num" in x else ""


def compare(base_dir: Path, cand_dir: Path, part="eval"):
    b, c = summarize_run(base_dir)[part], summarize_run(cand_dir)[part]
    rows = [("Успех полного сценария", "full_success"), ("Нужный документ в top-k (pre)", "retrieval_pre_topk"),
            ("Все нужные документы вопроса в top-k", "retrieval_question_all_topk"),
            ("Нужный документ процитирован", "citation_of_expected"),
            ("Поддержка источниками (support=2)", "support_full"), ("Обязательные факты", "facts_present"),
            ("Корректность инструментов", "tools_correct"), ("Сценарии памяти", "memory_scenarios"),
            ("Нарушения доступа/подтверждения", "access_or_confirmation_violations")]
    lines = ["| Метрика | Baseline | Candidate | Числитель/знаменатель (b / c) |", "|---|---:|---:|---|"]
    for title, key in rows:
        lines.append(f"| {title} | {fmt(b[key])} | {fmt(c[key])} | {nd(b[key])} / {nd(c[key])} |")
    extra = [("Документ на 1-м месте", "retrieval_at1"), ("Документ в top-2", "retrieval_at2"),
             ("MRR по кандидатам", "retrieval_mrr"),
             ("Лишние HTTP-инструменты, вызовов", "unnecessary_http_tool_calls"), ("Средняя оценка support", "support_mean"),
             ("LLM-вызовов на запрос", "llm_calls_per_request"), ("Входных токенов на запрос", "input_tokens_per_request"),
             ("Выходных токенов на запрос", "output_tokens_per_request"), ("Стоимость агента, USD", "agent_cost_usd"),
             ("Стоимость успешного сценария, USD", "cost_per_success_usd")]
    for title, key in extra:
        lines.append(f"| {title} | {fmt(b[key])} | {fmt(c[key])} | {nd(b[key])} / {nd(c[key])} |")
    lines.append(f"| TTFT клиента p50/p95, мс | {b['ttft_client_ms']['p50']}/{b['ttft_client_ms']['p95']} | "
                 f"{c['ttft_client_ms']['p50']}/{c['ttft_client_ms']['p95']} | |")
    lines.append(f"| Полная длительность p50/p95, мс | {b['total_client_ms']['p50']}/{b['total_client_ms']['p95']} | "
                 f"{c['total_client_ms']['p50']}/{c['total_client_ms']['p95']} | |")
    lines.append(f"| Нестабильные сценарии (a1 != a2) | {', '.join(b['unstable_cases']) or '-'} | "
                 f"{', '.join(c['unstable_cases']) or '-'} | |")
    lines.append(f"| Успех по попыткам | {', '.join(f'{k}: {nd(v)}' for k, v in b['per_attempt_success'].items())} | "
                 f"{', '.join(f'{k}: {nd(v)}' for k, v in c['per_attempt_success'].items())} | |")
    return "\n".join(lines), b, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--candidate", default=None)
    args = ap.parse_args()
    bdir = Path(args.baseline) if args.baseline else latest("baseline")
    cdir = Path(args.candidate) if args.candidate else latest("candidate")
    out = RESULTS / "summary"
    out.mkdir(parents=True, exist_ok=True)
    text = [f"baseline run: {bdir.name}", f"candidate run: {cdir.name}", ""]
    for part, title in (("eval", "cases_eval.jsonl"), ("own", "собственные сценарии"), ("all", "все сценарии")):
        try:
            table, _, _ = compare(bdir, cdir, part)
        except KeyError:
            continue
        text += [f"## {title}", "", table, ""]
    (out / "compare.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
