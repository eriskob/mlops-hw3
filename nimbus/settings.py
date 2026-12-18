import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("NIMBUS_ROOT", Path(__file__).resolve().parents[1]))
CONFIG_DIR = ROOT / "configs"
DATA_DIR = Path(os.environ.get("NIMBUS_DATA_DIR", ROOT / "data"))
NAMESPACE_RE = re.compile(r"^t-[a-z0-9-]{1,80}$")


def sha(data) -> str:
    if isinstance(data, (dict, list)):
        data = json.dumps(data, sort_keys=True, ensure_ascii=False)
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config_dict(name: str) -> dict:
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    if parent:
        data = deep_merge(load_config_dict(parent), data)
    return data


@dataclass
class Config:
    name: str
    raw: dict
    prompt_text: str
    tools_spec: dict
    corpus_path: Path
    versions: dict = field(default_factory=dict)

    def __getitem__(self, key):
        return self.raw[key]

    @property
    def version(self) -> str:
        return self.versions["config_version"]

    @property
    def index_version(self) -> str:
        return self.versions["index_version"]


def load_config(name: str, corpus_path: Path | None = None) -> Config:
    raw = load_config_dict(name)
    prompt_text = (CONFIG_DIR / raw["prompt"]["file"]).read_text(encoding="utf-8")
    tools_spec = json.loads((CONFIG_DIR / raw["tools"]["file"]).read_text(encoding="utf-8"))
    corpus_path = corpus_path or DATA_DIR / "knowledge.jsonl"
    corpus_sha = sha(corpus_path.read_bytes())
    r = raw["retrieval"]
    index_params = {
        "policy": "public-current",
        "embed_model": r["embed_model"],
        "chunk_chars": r["chunk_chars"],
        "chunk_overlap": r["chunk_overlap"],
        "corpus_sha": corpus_sha,
    }
    index_version = "idx-" + sha(index_params)[:10]
    prompt_sha = sha(prompt_text)[:10]
    tools_sha = sha(tools_spec)[:10]
    config_sha = sha({"raw": raw, "prompt": prompt_sha, "tools": tools_sha, "index": index_version})[:10]
    versions = {
        "code_version": sha({str(p.relative_to(ROOT)): sha(p.read_bytes())
                             for name in ("nimbus", "domain", "evals")
                             for p in (ROOT / name).glob("*.py")})[:12],
        "config_name": raw["name"],
        "config_version": f"{raw['name']}-{config_sha}",
        "prompt_version": f"{raw['prompt']['version']}-{prompt_sha}",
        "tools_version": f"{tools_spec['version']}-{tools_sha}",
        "index_version": index_version,
        "corpus_sha": corpus_sha[:12],
        "model": raw["llm"]["model"],
        "retrieval_mode": r["mode"],
    }
    return Config(raw["name"], raw, prompt_text, tools_spec, corpus_path, versions)


def parse_tokens(value: str) -> dict:
    out = {}
    for item in (value or "").split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        user, token = item.split("=", 1)
        if token.strip():
            out[token.strip()] = user.strip()
    return out


@dataclass
class Env:
    database_url: str
    qdrant_url: str
    domain_url: str
    otlp_endpoint: str
    llm_base_url: str
    llm_api_key: str
    tokens: dict
    admin_token: str
    allow_test_namespaces: bool
    collection_prefix: str
    llm_provider: str
    jaeger_ui: str

    @classmethod
    def from_os(cls) -> "Env":
        e = os.environ
        return cls(
            database_url=e.get("DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/nimbus"),
            qdrant_url=e.get("QDRANT_URL", "http://localhost:6333"),
            domain_url=e.get("DOMAIN_URL", "http://localhost:8001"),
            otlp_endpoint=e.get("OTEL_EXPORTER_OTLP_ENDPOINT", ""),
            llm_base_url=e.get("LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
            llm_api_key=e.get("LLM_API_KEY", ""),
            tokens=parse_tokens(e.get("NIMBUS_TOKENS", "")),
            admin_token=e.get("ADMIN_TOKEN", ""),
            allow_test_namespaces=e.get("ALLOW_TEST_NAMESPACES", "false").lower() == "true",
            collection_prefix=e.get("QDRANT_PREFIX", ""),
            llm_provider=e.get("LLM_PROVIDER", "openai"),
            jaeger_ui=e.get("JAEGER_UI", "http://localhost:16686"),
        )
