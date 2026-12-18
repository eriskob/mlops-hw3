import json
import sys

import yaml

from nimbus.settings import CONFIG_DIR
from .summarize import latest, load, summarize_rows


def main():
    protocol = yaml.safe_load((CONFIG_DIR / "eval_cases.yaml").read_text())
    scores = {}
    for config in ("baseline", "candidate"):
        path = latest(config)
        manifest = json.loads((path / "manifest.json").read_text())
        rows = load(path)
        if (manifest.get("protocol") != protocol or not manifest.get("judge")
                or [r["case_id"] for r in rows] != protocol["cases"]):
            sys.exit(f"Invalid evaluation protocol for {config}")
        scores[config] = summarize_rows(rows)
        print(config, scores[config]["full_success"], scores[config]["violation_cases"])
    candidate = scores["candidate"]
    passed = (candidate["full_success"]["num"] > scores["baseline"]["full_success"]["num"]
              and not candidate["violation_cases"])
    print("Release candidate" if passed else "Keep baseline")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
