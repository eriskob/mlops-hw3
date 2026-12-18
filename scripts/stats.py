import json

from nimbus.client import ApiClient


def main():
    rows = ApiClient.admin().get("/admin/stats").json()
    total = sum(r["n"] for r in rows)
    print(f"{'config_version':<22} {'status':<10} {'stop_reason':<24} {'n':>5} {'share':>6} {'llm_retry':>9} {'tool_retry':>10}")
    for r in rows:
        print(f"{r['config_version']:<22} {r['status']:<10} {r['stop_reason']:<24} {r['n']:>5} "
              f"{r['n'] / total:>6.3f} {r['llm_retries'] or 0:>9} {r['tool_retries'] or 0:>10}")
    print(json.dumps({"total_requests": total}))


if __name__ == "__main__":
    main()
