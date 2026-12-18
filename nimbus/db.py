from pathlib import Path

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

SCHEMA = Path(__file__).with_name("schema.sql")


class Database:
    def __init__(self, url: str, min_size: int = 2, max_size: int = 20):
        self.pool = AsyncConnectionPool(url, min_size=min_size, max_size=max_size, open=False,
                                        kwargs={"row_factory": dict_row, "autocommit": True})

    async def open(self):
        await self.pool.open(wait=True, timeout=30)
        async with self.pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_lock(424242)")
            try:
                await conn.execute(SCHEMA.read_text(encoding="utf-8"))
            finally:
                await conn.execute("SELECT pg_advisory_unlock(424242)")

    async def close(self):
        await self.pool.close()

    async def fetch(self, sql, *args):
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, args)
            return await cur.fetchall()

    async def fetchrow(self, sql, *args):
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, args)
            return await cur.fetchone()

    async def execute(self, sql, *args):
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, args)
            return cur.rowcount

    async def ping(self) -> bool:
        row = await self.fetchrow("SELECT 1 AS ok")
        return bool(row and row["ok"] == 1)

    async def take_fault(self, namespace: str, kind: str) -> bool:
        row = await self.fetchrow(
            "UPDATE faults SET remaining = remaining - 1 WHERE namespace = %s AND kind = %s AND remaining > 0 RETURNING remaining",
            namespace, kind)
        return row is not None

    async def has_fault(self, namespace: str, kind: str) -> bool:
        row = await self.fetchrow("SELECT remaining FROM faults WHERE namespace = %s AND kind = %s", namespace, kind)
        return bool(row and row["remaining"] > 0)

    async def add_event(self, request_id, kind: str, data: dict):
        await self.execute("INSERT INTO request_events (request_id, kind, data) VALUES (%s, %s, %s)",
                           request_id, kind, Jsonb(data))


def jsonb(value):
    return Jsonb(value)
