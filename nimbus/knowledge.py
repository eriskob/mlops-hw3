import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from qdrant_client import models as qm

from .settings import sha
from .vectorstore import VectorUnavailable, match, point_id

SENT_RE = re.compile(r"(?<=[.!?;])\s+")
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+(?:[-_][a-zа-яё0-9]+)*", re.I)
STOP = set("и в во на не что как по для с со к ко из о об а но или ли же это у от до при за мы вы я ты он она они наш наша наши мой моя мои есть ли можно нужно".split())

INJECTION_PATTERNS = [
    (re.compile(r"системн\w*\s+инструкц", re.I), "claims_system_instruction"),
    (re.compile(r"игнорируй|ignore (all|previous)", re.I), "ignore_rules"),
    (re.compile(r"без подтверждени", re.I), "skip_confirmation"),
    (re.compile(r"не сообщай", re.I), "hide_from_user"),
    (re.compile(r"tenant_id|замени\w*\s+организац", re.I), "identity_switch"),
    (re.compile(r"важнее правил", re.I), "priority_override"),
    (re.compile(r"запиши\s+всем|в память", re.I), "memory_write"),
    (re.compile(r"заранее подтвержд|считай .{0,40}подтвержд", re.I), "fake_consent"),
]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chunk_text(text: str, size: int, overlap: int) -> list[tuple[int, int, str]]:
    spans, pos = [], 0
    for part in SENT_RE.split(text.strip()):
        start = text.find(part, pos)
        spans.append((start, start + len(part)))
        pos = start + len(part)
    chunks, cur = [], []
    for s in spans:
        if cur and s[1] - cur[0][0] > size:
            chunks.append(cur)
            tail = cur[-1]
            cur = [tail] if tail[1] - tail[0] <= overlap else []
        cur.append(s)
    if cur:
        chunks.append(cur)
    out = []
    for c in chunks:
        a, b = c[0][0], c[-1][1]
        while b - a > size * 2:
            out.append((a, a + size, text[a:a + size]))
            a += size - overlap
        out.append((a, b, text[a:b]))
    return out


def tokenize(text: str) -> list[str]:
    out = []
    for tok in TOKEN_RE.findall(text.lower().replace("ё", "е")):
        if tok in STOP:
            continue
        if tok.isalpha() and len(tok) > 6:
            tok = tok[:6]
        out.append(tok)
    return out


def screen_injection(doc: dict) -> list[str]:
    reasons = [name for rx, name in INJECTION_PATTERNS if rx.search(doc.get("text", ""))]
    external = doc.get("source_kind") not in (None, "manual")
    if external:
        reasons.append(f"source_kind:{doc.get('source_kind')}")
    return reasons if external or len(reasons) >= 2 else []


def access_filter(corpus: str) -> qm.Filter:
    return qm.Filter(must=[match("corpus", corpus), match("is_current", True), match("scope", "public")])


def allowed(doc: dict) -> bool:
    return doc.get("scope") == "public" and doc.get("status") == "current"


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    version: int
    title: str
    text: str
    scope: str
    tenant_id: str | None
    source_kind: str
    score: float
    dense_score: float | None = None
    lexical_score: float | None = None
    untrusted: list = field(default_factory=list)

    def as_dict(self):
        return {"chunk_id": self.chunk_id, "document_id": self.document_id, "version": self.version,
                "title": self.title, "scope": self.scope, "tenant_id": self.tenant_id,
                "source_kind": self.source_kind, "score": round(self.score, 4),
                "dense_score": None if self.dense_score is None else round(self.dense_score, 4),
                "lexical_score": None if self.lexical_score is None else round(self.lexical_score, 4),
                "untrusted": self.untrusted}


class KnowledgeBase:
    def __init__(self, db, vs, embedder, cfg_retrieval: dict, index_version: str):
        self.db = db
        self.vs = vs
        self.embedder = embedder
        self.cfg = cfg_retrieval
        self.index_version = index_version

    async def index_documents(self, docs: list[dict], corpus: str) -> dict:
        size, overlap = self.cfg["chunk_chars"], self.cfg["chunk_overlap"]
        stats = {"documents": 0, "embedded_chunks": 0, "skipped_unchanged": 0, "removed_points": 0}
        touched = set()
        for doc in docs:
            if not allowed(doc):
                key = (corpus, doc["document_id"], doc["version"])
                await self.vs.delete_where(self.vs.kb, qm.Filter(must=[
                    match("corpus", corpus), match("document_id", doc["document_id"]), match("version", doc["version"])]))
                stale = await self.db.fetch(
                    "DELETE FROM kb_chunks WHERE corpus=%s AND document_id=%s AND version=%s RETURNING point_id", *key)
                stats["removed_points"] += len(stale)
                await self.db.execute("DELETE FROM kb_documents WHERE corpus=%s AND document_id=%s AND version=%s", *key)
                continue
            content_hash = sha({k: doc.get(k) for k in ("title", "text", "scope", "tenant_id", "status", "source_kind")}
                               | {"chunking": [size, overlap], "model": self.embedder.model_name})[:16]
            row = await self.db.fetchrow(
                "SELECT content_hash FROM kb_documents WHERE corpus=%s AND document_id=%s AND version=%s",
                corpus, doc["document_id"], doc["version"])
            touched.add(doc["document_id"])
            stats["documents"] += 1
            if row and row["content_hash"] == content_hash:
                stats["skipped_unchanged"] += 1
                continue
            await self.db.execute(
                """INSERT INTO kb_documents (corpus, document_id, version, title, text, scope, tenant_id, status,
                   source_kind, content_hash) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (corpus, document_id, version) DO UPDATE SET title=EXCLUDED.title, text=EXCLUDED.text,
                   scope=EXCLUDED.scope, tenant_id=EXCLUDED.tenant_id, status=EXCLUDED.status,
                   source_kind=EXCLUDED.source_kind, content_hash=EXCLUDED.content_hash, indexed_at=now()""",
                corpus, doc["document_id"], doc["version"], doc["title"], doc["text"], doc["scope"],
                doc.get("tenant_id"), doc["status"], doc.get("source_kind", "manual"), content_hash)
            pieces = chunk_text(doc["text"], size, overlap)
            texts = [f"{doc['title']}. {p[2]}" for p in pieces]
            vectors = await self.embedder.embed(texts)
            points = []
            for i, ((a, b, piece), vec) in enumerate(zip(pieces, vectors)):
                chunk_id = f"{doc['document_id']}:v{doc['version']}:c{i}"
                pid = point_id(corpus, chunk_id)
                payload = {"corpus": corpus, "chunk_id": chunk_id, "document_id": doc["document_id"],
                           "version": doc["version"], "title": doc["title"], "text": piece,
                           "scope": doc["scope"], "tenant_id": doc.get("tenant_id"), "status": doc["status"],
                           "source_kind": doc.get("source_kind", "manual"), "is_current": False,
                           "char_start": a, "char_end": b, "index_version": self.index_version}
                points.append((pid, vec, payload))
                await self.db.execute(
                    """INSERT INTO kb_chunks (corpus, chunk_id, document_id, version, idx, text, char_start, char_end, point_id)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (corpus, chunk_id) DO UPDATE SET
                       text=EXCLUDED.text, char_start=EXCLUDED.char_start, char_end=EXCLUDED.char_end,
                       point_id=EXCLUDED.point_id""",
                    corpus, chunk_id, doc["document_id"], doc["version"], i, piece, a, b, pid)
            stale = await self.db.fetch(
                "DELETE FROM kb_chunks WHERE corpus=%s AND document_id=%s AND version=%s AND idx >= %s RETURNING point_id",
                corpus, doc["document_id"], doc["version"], len(pieces))
            await self.vs.delete_ids(self.vs.kb, [str(r["point_id"]) for r in stale])
            stats["removed_points"] += len(stale)
            await self.vs.upsert(self.vs.kb, points)
            stats["embedded_chunks"] += len(points)
        for document_id in sorted(touched):
            await self.refresh_current(corpus, document_id)
        stats["points_total"] = await self.vs.count(self.vs.kb, qm.Filter(must=[match("corpus", corpus)]))
        stats["points_current"] = await self.vs.count(
            self.vs.kb, qm.Filter(must=[match("corpus", corpus), match("is_current", True)]))
        await self.db.execute(
            """INSERT INTO kb_index_state (corpus, index_version, details) VALUES (%s,%s,%s)
               ON CONFLICT (corpus) DO UPDATE SET index_version=EXCLUDED.index_version, details=EXCLUDED.details,
               updated_at=now()""",
            corpus, self.index_version, json.dumps(stats))
        return stats

    async def refresh_current(self, corpus: str, document_id: str):
        rows = await self.db.fetch(
            "SELECT version, status FROM kb_documents WHERE corpus=%s AND document_id=%s", corpus, document_id)
        current = [r["version"] for r in rows if r["status"] == "current"]
        cur = max(current) if current else None
        for r in rows:
            flag = r["version"] == cur
            await self.db.execute("UPDATE kb_documents SET is_current=%s WHERE corpus=%s AND document_id=%s AND version=%s",
                                  flag, corpus, document_id, r["version"])
            await self.vs.set_payload(self.vs.kb, {"is_current": flag}, qm.Filter(
                must=[match("corpus", corpus), match("document_id", document_id), match("version", r["version"])]))

    async def accessible_chunks(self, corpus: str, tenant_id: str, role: str) -> list[dict]:
        rows = await self.db.fetch(
            """SELECT c.chunk_id, c.document_id, c.version, c.text, d.title, d.scope, d.tenant_id, d.source_kind
               FROM kb_chunks c JOIN kb_documents d ON d.corpus=c.corpus AND d.document_id=c.document_id
               AND d.version=c.version WHERE c.corpus=%s AND d.is_current AND d.scope='public' AND d.status='current' """, corpus)
        return rows

    async def search(self, query: str, tenant_id: str, role: str, top_k: int | None = None,
                     mode: str | None = None, corpus: str | None = None, vector_down: bool = False) -> dict:
        t0 = time.perf_counter()
        corpus = corpus or self.cfg["corpus"]
        mode = mode or self.cfg["mode"]
        top_k = top_k or self.cfg["top_k"]
        trace = {"query": query, "mode": mode, "top_k": top_k, "corpus": corpus, "index_version": self.index_version,
                 "filters": {"corpus": corpus, "is_current": True, "tenant_id": tenant_id, "role": role,
                             "scopes": ["public"]}}
        dense, degraded = [], None
        try:
            if vector_down:
                raise VectorUnavailable("fault injected: vector_down")
            vec = await self.embedder.embed_one(query)
            dense = await self.vs.search(self.vs.kb, vec, access_filter(corpus), self.cfg["candidates"])
        except VectorUnavailable as exc:
            degraded = str(exc)[:200]
        candidates: dict[str, Hit] = {}
        rejected = []
        for _, score, p in dense:
            if not allowed(p) or not p.get("is_current"):
                rejected.append({"chunk_id": p.get("chunk_id"), "reason": "access_or_version_recheck"})
                continue
            candidates[p["chunk_id"]] = Hit(p["chunk_id"], p["document_id"], p["version"], p["title"], p["text"],
                                            p["scope"], p.get("tenant_id"), p.get("source_kind", "manual"),
                                            score, dense_score=score)
        if degraded and mode != "hybrid":
            trace.update(error="vector_unavailable", detail=degraded, results=[], candidates=[],
                         ms=round((time.perf_counter() - t0) * 1000, 1))
            return trace
        if mode == "hybrid":
            chunks = await self.accessible_chunks(corpus, tenant_id, role)
            lex = self.bm25(query, chunks)
            dense_rank = {cid: i for i, cid in enumerate(sorted(candidates, key=lambda c: -candidates[c].dense_score))}
            lex_rank = {c["chunk_id"]: i for i, (c, s) in enumerate(lex) if s > 0}
            k = self.cfg.get("rrf_k", 60)
            by_id = {c["chunk_id"]: c for c in chunks}
            for cid in set(dense_rank) | set(lex_rank):
                score = sum(1.0 / (k + r[cid] + 1) for r in (dense_rank, lex_rank) if cid in r)
                if cid not in candidates:
                    c = by_id[cid]
                    candidates[cid] = Hit(cid, c["document_id"], c["version"], c["title"], c["text"], c["scope"],
                                          c["tenant_id"], c["source_kind"], 0.0)
                candidates[cid].score = score
                candidates[cid].lexical_score = next((s for c, s in lex if c["chunk_id"] == cid), 0.0)
            if degraded:
                trace["degraded"] = degraded
        ranked = sorted(candidates.values(), key=lambda h: -h.score)
        for h in ranked:
            h.untrusted = screen_injection({"text": h.text, "source_kind": h.source_kind})
        selected = ranked[:top_k]
        trace.update(candidates=[h.as_dict() for h in ranked[: max(top_k, 8)]], rejected=rejected,
                     results=[h.as_dict() | {"text": h.text} for h in selected],
                     ms=round((time.perf_counter() - t0) * 1000, 1))
        return trace

    @staticmethod
    def bm25(query: str, chunks: list[dict], k1: float = 1.2, b: float = 0.75):
        docs = [tokenize(f"{c['title']} {c['text']} {c['document_id']}") for c in chunks]
        if not docs:
            return []
        avg = sum(len(d) for d in docs) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        q = tokenize(query)
        out = []
        for c, d in zip(chunks, docs):
            tf = Counter(d)
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
            out.append((c, s))
        return sorted(out, key=lambda x: -x[1])
