import argparse
import datetime as dt
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nimbus.client import ApiClient
from nimbus.settings import ROOT

from .summarize import pct

RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
MIX = [
    ("alice", "Можно загрузить файл 800 МиБ на Team?"),
    ("boris", "Какой у нашей организации сейчас тариф?"),
    ("alice", "Есть ли сейчас проблема с загрузкой файлов у нас?"),
    ("alice", "Сколько дней хранится корзина на Team?"),
    ("boris", "Нужен ли пароль для публичной ссылки?"),
    ("alice", "Какой лимит запросов API у тарифа Team?"),
]


def one(ns, i, phase, max_out):
    user, text = MIX[i % len(MIX)]
    c = ApiClient.for_user(user, ns, timeout=180)
    t0 = time.time()
    try:
        cid = c.new_conversation()
        r = c.stream(cid, text, overrides={"max_output_tokens": max_out})
        d = r.get("done") or {}
        m = d.get("metrics") or {}
        ok = r["status_code"] == 200 and d.get("status") == "completed"
        return {"i": i, "phase": phase, "user": user, "text": text, "started": t0, "ok": ok,
                "http": r["status_code"], "status": d.get("status"), "stop_reason": d.get("stop_reason"),
                "error": d.get("error") or r.get("error"), "ttft_client_ms": r["first_delta_ms"],
                "total_client_ms": r["total_ms"], "ttft_server_ms": m.get("ttft_ms"), "total_server_ms": m.get("total_ms"),
                "provider_ttft_ms": m.get("provider_ttft_ms"), "llm_queue_ms": m.get("llm_queue_ms"),
                "llm_calls": m.get("llm_calls"), "tool_calls": m.get("tool_calls"), "llm_retries": m.get("llm_retries"),
                "input_tokens": m.get("input_tokens"), "output_tokens": m.get("output_tokens"),
                "answer_chars": m.get("answer_chars"), "cost_usd": m.get("cost_usd"), "request_id": r.get("request_id")}
    except Exception as exc:
        return {"i": i, "phase": phase, "user": user, "text": text, "started": t0, "ok": False, "http": None,
                "status": "client_error", "error": f"{type(exc).__name__}: {exc}"[:200],
                "total_client_ms": round((time.time() - t0) * 1000, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--requests", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--max-output-tokens", type=int, default=400)
    args = ap.parse_args()
    admin = ApiClient.admin()
    health = admin.http.get("/health").json()
    if health["config"]["config_name"] != args.config:
        raise SystemExit(f"app runs {health['config']['config_name']}, expected {args.config}")
    stamp = dt.datetime.now().strftime("%m%d%H%M%S")
    ns = f"t-load-{args.config[:4]}-c{args.concurrency}-{stamp}"
    admin.post(f"/admin/namespaces/{ns}/reset").raise_for_status()
    warm = args.warmup or max(2, args.concurrency)
    rows = []
    with ThreadPoolExecutor(args.concurrency) as ex:
        rows += list(ex.map(lambda i: one(ns, i, "warmup", args.max_output_tokens), range(warm)))
        t0 = time.time()
        rows += list(ex.map(lambda i: one(ns, i, "measured", args.max_output_tokens), range(args.requests)))
        wall = time.time() - t0
    meas = [r for r in rows if r["phase"] == "measured"]
    ok = [r for r in meas if r["ok"]]
    costs = [r["cost_usd"] for r in meas if r.get("cost_usd") is not None]
    summary = {"config": args.config, "config_version": health["config"]["config_version"],
               "model": health["config"]["model"], "concurrency": args.concurrency, "namespace": ns,
               "warmup_requests": warm, "requests": len(meas), "successes": len(ok), "errors": len(meas) - len(ok),
               "error_kinds": sorted({f"{r['status']}:{r.get('stop_reason') or r.get('error')}" for r in meas if not r["ok"]}),
               "ttft_client_ms": {"p50": pct([r["ttft_client_ms"] for r in ok], 50), "p95": pct([r["ttft_client_ms"] for r in ok], 95)},
               "total_client_ms": {"p50": pct([r["total_client_ms"] for r in meas], 50),
                                   "p95": pct([r["total_client_ms"] for r in meas], 95)},
               "provider_ttft_ms": {"p50": pct([t for r in ok for t in (r.get("provider_ttft_ms") or [])], 50),
                                    "p95": pct([t for r in ok for t in (r.get("provider_ttft_ms") or [])], 95)},
               "llm_queue_ms_p95": pct([r.get("llm_queue_ms") for r in ok], 95),
               "wall_s": round(wall, 2), "throughput_rps": round(len(meas) / wall, 3) if wall else None,
               "success_rps": round(len(ok) / wall, 3) if wall else None,
               "llm_retries": sum(r.get("llm_retries") or 0 for r in meas),
               "mean_output_tokens": round(sum(r.get("output_tokens") or 0 for r in ok) / max(1, len(ok)), 1),
               "mean_answer_chars": round(sum(r.get("answer_chars") or 0 for r in ok) / max(1, len(ok)), 1),
               "cost_usd_total": round(sum(costs), 5), "max_output_tokens": args.max_output_tokens,
               "error_rate": (len(meas) - len(ok)) / len(meas)}
    out = RESULTS / "load" / args.config
    out.mkdir(parents=True, exist_ok=True)
    name = f"c{args.concurrency}_{stamp}"
    (out / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    (out / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: summary[k] for k in ("concurrency", "requests", "successes", "errors", "ttft_client_ms",
                                               "total_client_ms", "throughput_rps", "cost_usd_total")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
