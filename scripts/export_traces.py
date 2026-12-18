import argparse
import json
import os
from pathlib import Path

import httpx

from nimbus.client import ApiClient
from nimbus.settings import ROOT

RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))


def export(admin, rid, name, out):
    dbg = admin.get(f"/admin/requests/{rid}").json()
    trace_id = dbg.get("trace_id")
    jaeger = None
    if trace_id:
        r = httpx.get(f"{os.environ.get('JAEGER_URL', 'http://localhost:16686')}/api/traces/{trace_id}", timeout=10)
        if r.status_code == 200:
            jaeger = r.json()
    (out / f"{name}.app.json").write_text(json.dumps(dbg, ensure_ascii=False, indent=1))
    if jaeger:
        (out / f"{name}.jaeger.json").write_text(json.dumps(jaeger, ensure_ascii=False, indent=1))
    spans = len(jaeger["data"][0]["spans"]) if jaeger and jaeger.get("data") else 0
    print(f"{name:<24} request={rid} trace={trace_id} status={dbg['status']}:{dbg.get('stop_reason') or ''} spans={spans}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", action="append", default=[], help="name=request_id")
    args = ap.parse_args()
    out = RESULTS / "traces"
    out.mkdir(parents=True, exist_ok=True)
    admin = ApiClient.admin()
    pairs = [x.split("=", 1) for x in args.request]
    if not pairs:
        f = out / "selected.json"
        if not f.exists():
            raise SystemExit("no requests given and results/traces/selected.json missing; run make demo first")
        pairs = list(json.loads(f.read_text()).items())
    for name, rid in pairs:
        export(admin, rid, name, out)


if __name__ == "__main__":
    main()
