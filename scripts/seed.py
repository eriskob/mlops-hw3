import os

import httpx


def main():
    admin = {"Authorization": f"Bearer {os.environ['ADMIN_TOKEN']}"}
    domain = os.environ.get("DOMAIN_URL", "http://localhost:8001")
    app = os.environ.get("APP_URL", "http://localhost:8000")
    d = httpx.post(f"{domain}/admin/seed", headers=admin, timeout=30)
    d.raise_for_status()
    d = d.json()
    print(f"domain  seed_tickets_inserted={d['seed_tickets_inserted']} tickets_total={d['tickets_total']} "
          f"api_tickets_kept={d['api_tickets_kept']}")
    k = httpx.post(f"{app}/admin/reindex", headers=admin, timeout=300)
    k.raise_for_status()
    k = k.json()
    print(f"index   documents={k['documents']} embedded_chunks={k['embedded_chunks']} "
          f"unchanged={k['skipped_unchanged']} points_total={k['points_total']} points_current={k['points_current']}")


if __name__ == "__main__":
    main()
