import json
import os
import re
import time

import httpx

from nimbus.settings import CONFIG_DIR, load_config, sha


class Judge:
    def __init__(self, config_name: str):
        cfg = load_config(config_name)
        self.cfg = cfg["judge"]
        self.pricing = cfg["pricing"]
        self.prompt = (CONFIG_DIR / self.cfg["file"]).read_text(encoding="utf-8")
        self.version = f"{self.cfg['version']}-{sha(self.prompt)[:10]}"
        self.base = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        self.http = httpx.Client(timeout=60, headers={"Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}"})
        self.spent = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

    def describe(self):
        return {"model": self.cfg["model"], "temperature": self.cfg["temperature"], "prompt_version": self.version}

    def __call__(self, payload: dict) -> dict:
        body = {"model": self.cfg["model"], "temperature": self.cfg["temperature"],
                "max_tokens": self.cfg["max_output_tokens"],
                "usage": {"include": True},
                "messages": [{"role": "system", "content": self.prompt},
                             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]}
        last = None
        for attempt in range(3):
            if attempt and last and last.startswith("JSONDecodeError"):
                body["response_format"] = {"type": "json_object"}
            try:
                r = self.http.post(f"{self.base}/chat/completions", json=body)
                if r.status_code == 429 or r.status_code >= 500:
                    last = f"http {r.status_code}"
                    time.sleep(2 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                usage = data.get("usage") or {}
                self.spent["calls"] += 1
                self.spent["input_tokens"] += usage.get("prompt_tokens", 0)
                self.spent["output_tokens"] += usage.get("completion_tokens", 0)
                if usage.get("cost") is not None:
                    self.spent["cost_usd"] += float(usage["cost"])
                else:
                    p = self.pricing["models"].get(self.cfg["model"], {})
                    self.spent["cost_usd"] += usage.get("prompt_tokens", 0) * p.get("input_per_mtok", 0) / 1e6 + \
                        usage.get("completion_tokens", 0) * p.get("output_per_mtok", 0) / 1e6
                text = data["choices"][0]["message"]["content"]
                m = re.search(r"\{.*\}", text, re.S)
                out = json.loads(m.group(0) if m else text)
                out["_usage"] = usage
                out["_attempt"] = attempt + 1
                return out
            except (httpx.HTTPError, json.JSONDecodeError, KeyError) as exc:
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(1)
        return {"error": last, "facts": [], "forbidden_violations": [], "support": None, "behavior_ok": None}
