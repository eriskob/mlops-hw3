import argparse
import os
import sys
import time

import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-config")
    ap.add_argument("--wait", type=int, default=60)
    args = ap.parse_args()
    app = os.environ.get("APP_URL", "http://localhost:8000")
    jaeger = os.environ.get("JAEGER_URL", "http://localhost:16686")
    body, code = None, None
    for _ in range(args.wait):
        try:
            r = httpx.get(f"{app}/health", timeout=5)
            body, code = r.json(), r.status_code
            if code == 200 and (not args.expect_config or body["config"]["config_name"] == args.expect_config):
                break
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(1)
    if body is None:
        print("app            FAIL unreachable")
        sys.exit(1)
    cfg = body["config"]
    print(f"app            {'ok' if code == 200 else 'FAIL'}  config={cfg['config_version']} boot={body['boot_id'][:8]}")
    for name, state in body["dependencies"].items():
        print(f"{name:<14} {state}")
    try:
        j = httpx.get(f"{jaeger}/", timeout=3).status_code
        print(f"{'jaeger':<14} {'ok' if j == 200 else f'FAIL http {j}'}")
    except httpx.HTTPError as exc:
        print(f"{'jaeger':<14} FAIL {type(exc).__name__}")
    idx = body.get("index")
    if idx:
        d = idx["details"]
        print(f"{'index':<14} {idx['index_version']} points={d.get('points_total')} current={d.get('points_current')}")
    else:
        print(f"{'index':<14} empty, run make seed")
    print(f"{'versions':<14} prompt={cfg['prompt_version']} tools={cfg['tools_version']} retrieval={cfg['retrieval_mode']}")
    try:
        r = httpx.get(f"{app}/health/llm", timeout=15)
        l = r.json()
        extra = f"model={l.get('model')} listed={l.get('model_listed')}" if "model" in l else l.get("detail", "")
        print(f"{'llm':<14} {l['status']}  {extra}")
    except httpx.HTTPError as exc:
        print(f"{'llm':<14} FAIL {type(exc).__name__}")
    if code != 200 or (args.expect_config and cfg["config_name"] != args.expect_config):
        sys.exit(1)


if __name__ == "__main__":
    main()
