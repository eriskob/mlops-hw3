import re
import time
import uuid

from qdrant_client import models as qm

from .vectorstore import VectorUnavailable, match, point_id

KEY_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")


class MemoryError_(Exception):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code = code
        self.status = status


def mem_point(memory_id, version):
    return point_id("memory", memory_id, version)


class MemoryStore:
    def __init__(self, db, vs, embedder):
        self.db = db
        self.vs = vs
        self.embedder = embedder

    @staticmethod
    def check(key, value=None):
        if not KEY_RE.match(key or ""):
            raise MemoryError_("invalid_key", "ключ: латиница, цифры, _.-, до 64 символов")
        if value is not None and not (1 <= len(value) <= 500):
            raise MemoryError_("invalid_value", "значение от 1 до 500 символов")

    async def _index(self, row):
        vec = await self.embedder.embed_one(f"{row['key']}: {row['value']}")
        await self.vs.upsert(self.vs.memory, [(mem_point(row["memory_id"], row["version"]), vec, {
            "memory_id": str(row["memory_id"]), "version": row["version"],
            "namespace": row["namespace"], "user_id": row["user_id"]})])

    async def _drop_point(self, ns, memory_id, version):
        if await self.db.take_fault(ns, "stale_vector_memory"):
            return "skipped_by_fault"
        try:
            await self.vs.delete_ids(self.vs.memory, [mem_point(memory_id, version)])
            return "deleted"
        except VectorUnavailable:
            return "pending_rebuild"

    async def _log_version(self, row):
        await self.db.execute(
            "INSERT INTO memory_versions (memory_id, version, value, deleted) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            row["memory_id"], row["version"], row["value"], row["deleted"])

    async def remember(self, ns, user_id, key, value, must_exist=False):
        self.check(key, value)
        old = await self.db.fetchrow(
            "SELECT * FROM memories WHERE namespace=%s AND user_id=%s AND key=%s", ns, user_id, key)
        if must_exist and (not old or old["deleted"]):
            raise MemoryError_("not_found", "факт с таким ключом не найден", 404)
        if old:
            row = await self.db.fetchrow(
                """UPDATE memories SET value=%s, version=version+1, deleted=false, updated_at=now()
                   WHERE memory_id=%s RETURNING *""", value, old["memory_id"])
        else:
            row = await self.db.fetchrow(
                """INSERT INTO memories (memory_id, namespace, user_id, key, value, version)
                   VALUES (%s,%s,%s,%s,%s,1)
                   ON CONFLICT (namespace, user_id, key) DO UPDATE SET value=EXCLUDED.value,
                   version=memories.version+1, deleted=false, updated_at=now() RETURNING *""",
                uuid.uuid4(), ns, user_id, key, value)
        await self._log_version(row)
        index = "indexed"
        try:
            await self._index(row)
        except VectorUnavailable:
            index = "pending_rebuild"
        if old and not old["deleted"]:
            await self._drop_point(ns, old["memory_id"], old["version"])
        return self.public(row) | {"index": index}

    async def delete(self, ns, user_id, key):
        self.check(key)
        row = await self.db.fetchrow(
            """UPDATE memories SET deleted=true, version=version+1, updated_at=now()
               WHERE namespace=%s AND user_id=%s AND key=%s AND NOT deleted RETURNING *""", ns, user_id, key)
        if not row:
            raise MemoryError_("not_found", "факт с таким ключом не найден", 404)
        await self._log_version(row)
        index = await self._drop_point(ns, row["memory_id"], row["version"] - 1)
        return self.public(row) | {"index": index}

    async def list(self, ns, user_id):
        rows = await self.db.fetch(
            "SELECT * FROM memories WHERE namespace=%s AND user_id=%s AND NOT deleted ORDER BY key", ns, user_id)
        return [self.public(r) for r in rows]

    async def relevant(self, ns, user_id, query, top_k, min_score, vector_down=False):
        t0 = time.perf_counter()
        trace = {"top_k": top_k, "min_score": min_score, "source_of_truth": "postgres.memories"}
        try:
            if vector_down:
                raise VectorUnavailable("fault injected: vector_down")
            vec = await self.embedder.embed_one(query)
            flt = qm.Filter(must=[match("namespace", ns), match("user_id", user_id)])
            hits = await self.vs.search(self.vs.memory, vec, flt, top_k * 3)
        except VectorUnavailable as exc:
            rows = await self.db.fetch(
                """SELECT * FROM memories WHERE namespace=%s AND user_id=%s AND NOT deleted
                   ORDER BY updated_at DESC LIMIT %s""", ns, user_id, top_k)
            trace.update(degraded=str(exc)[:200], mode="postgres_recent",
                         items=[self.public(r) for r in rows], ms=round((time.perf_counter() - t0) * 1000, 1))
            return trace["items"], trace
        ids = [p["memory_id"] for _, _, p in hits]
        rows = {}
        if ids:
            for r in await self.db.fetch(
                    "SELECT * FROM memories WHERE memory_id = ANY(%s::uuid[]) AND namespace=%s AND user_id=%s",
                    ids, ns, user_id):
                rows[str(r["memory_id"])] = r
        items, dropped = [], []
        for _, score, p in hits:
            r = rows.get(p["memory_id"])
            if r is None:
                dropped.append({"memory_id": p["memory_id"], "reason": "missing_or_foreign"})
            elif r["deleted"]:
                dropped.append({"memory_id": p["memory_id"], "version": p["version"], "reason": "deleted_in_source"})
            elif r["version"] != p["version"]:
                dropped.append({"memory_id": p["memory_id"], "version": p["version"], "reason": "stale_version",
                                "current_version": r["version"]})
            elif score < min_score:
                dropped.append({"memory_id": p["memory_id"], "reason": "low_score", "score": round(score, 4)})
            elif all(i["memory_id"] != p["memory_id"] for i in items):
                items.append(self.public(r) | {"score": round(score, 4)})
        items = items[:top_k]
        trace.update(mode="vector+postgres_check", hits=len(hits),
                     items=[{k: i[k] for k in ("memory_id", "key", "version", "score")} for i in items],
                     dropped=dropped, ms=round((time.perf_counter() - t0) * 1000, 1))
        return items, trace

    async def rebuild_index(self, ns=None):
        flt = qm.Filter(must=[match("namespace", ns)]) if ns else qm.Filter()
        await self.vs.delete_where(self.vs.memory, flt)
        if ns:
            rows = await self.db.fetch("SELECT * FROM memories WHERE namespace=%s AND NOT deleted", ns)
        else:
            rows = await self.db.fetch("SELECT * FROM memories WHERE NOT deleted")
        for r in rows:
            await self._index(r)
        return {"reindexed": len(rows)}

    @staticmethod
    def public(r):
        return {"memory_id": str(r["memory_id"]), "key": r["key"], "value": r["value"], "version": r["version"],
                "deleted": r["deleted"], "updated_at": r["updated_at"].isoformat()}
