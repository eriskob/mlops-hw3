import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = ROOT / ".env"
if env.exists():
    print(".env exists, kept")
    sys.exit(0)
lines = []
for line in (ROOT / ".env.example").read_text().splitlines():
    if line.startswith("NIMBUS_TOKENS="):
        users = ["alice", "anton", "olga", "boris"]
        line = "NIMBUS_TOKENS=" + ",".join(f"{u}=tok_{u}_{secrets.token_urlsafe(18)}" for u in users)
    elif line.startswith("ADMIN_TOKEN="):
        line = "ADMIN_TOKEN=adm_" + secrets.token_urlsafe(24)
    lines.append(line)
env.write_text("\n".join(lines) + "\n")
print(".env created with random tokens; put LLM_API_KEY into it for real model runs")
