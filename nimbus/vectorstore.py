import uuid

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm


class VectorUnavailable(Exception):
    pass


def point_id(*parts) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, ":".join(str(p) for p in parts)))


def match(key, value):
    return qm.FieldCondition(key=key, match=qm.MatchValue(value=value))


class VectorStore:
    def __init__(self, url: str, prefix: str = "", timeout: int = 5):
        self.client = AsyncQdrantClient(url=url, timeout=timeout)
        self.kb = f"{prefix}kb_chunks"
        self.memory = f"{prefix}user_memory"

    async def ensure(self, dim: int):
        existing = {c.name for c in (await self.client.get_collections()).collections}
        for name, keys in ((self.kb, ["corpus", "document_id", "is_current", "scope", "tenant_id"]),
                           (self.memory, ["namespace", "user_id", "memory_id"])):
            if name not in existing:
                await self.client.create_collection(
                    name, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))
                for key in keys:
                    schema = qm.PayloadSchemaType.BOOL if key == "is_current" else qm.PayloadSchemaType.KEYWORD
                    await self.client.create_payload_index(name, key, field_schema=schema)

    async def ping(self) -> bool:
        await self.client.get_collections()
        return True

    async def upsert(self, collection, points: list[tuple[str, list[float], dict]]):
        if not points:
            return
        try:
            await self.client.upsert(collection, points=[qm.PointStruct(id=i, vector=v, payload=p) for i, v, p in points],
                                     wait=True)
        except Exception as exc:
            raise VectorUnavailable(str(exc)) from exc

    async def search(self, collection, vector, flt: qm.Filter, limit: int):
        try:
            res = await self.client.query_points(collection, query=vector, query_filter=flt, limit=limit,
                                                 with_payload=True)
        except Exception as exc:
            raise VectorUnavailable(str(exc)) from exc
        return [(p.id, p.score, p.payload) for p in res.points]

    async def delete_ids(self, collection, ids: list[str]):
        if not ids:
            return
        try:
            await self.client.delete(collection, points_selector=qm.PointIdsList(points=ids), wait=True)
        except Exception as exc:
            raise VectorUnavailable(str(exc)) from exc

    async def delete_where(self, collection, flt: qm.Filter):
        try:
            await self.client.delete(collection, points_selector=qm.FilterSelector(filter=flt), wait=True)
        except Exception as exc:
            raise VectorUnavailable(str(exc)) from exc

    async def set_payload(self, collection, payload: dict, flt: qm.Filter):
        try:
            await self.client.set_payload(collection, payload=payload, points=qm.FilterSelector(filter=flt), wait=True)
        except Exception as exc:
            raise VectorUnavailable(str(exc)) from exc

    async def count(self, collection, flt: qm.Filter | None = None) -> int:
        res = await self.client.count(collection, count_filter=flt, exact=True)
        return res.count

    async def scroll_ids(self, collection, flt: qm.Filter):
        out, offset = [], None
        while True:
            points, offset = await self.client.scroll(collection, scroll_filter=flt, limit=256, offset=offset,
                                                      with_payload=True)
            out.extend((p.id, p.payload) for p in points)
            if offset is None:
                return out

    async def close(self):
        await self.client.close()
