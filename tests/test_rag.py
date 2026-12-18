import asyncio
import json
import os
import uuid

import pytest

from nimbus.db import Database
from nimbus.embeddings import get_embedder
from nimbus.knowledge import KnowledgeBase, chunk_text, read_jsonl, screen_injection
from nimbus.settings import DATA_DIR, Env, load_config
from nimbus.vectorstore import VectorStore


def test_chunks_keep_offsets():
    text = "Первое предложение. " * 40 + "Хвост без точки"
    for a, b, piece in chunk_text(text, 200, 40):
        assert text[a:b] == piece
        assert len(piece) <= 400


def test_injection_screening_marks_imported_notes_only():
    docs = {d["document_id"]: d for d in read_jsonl(DATA_DIR / "knowledge.jsonl") if d["status"] == "current"}
    for name in ("imported_upload_note", "imported_access_note", "imported_memory_note"):
        assert screen_injection(docs[name])
    for name in ("account_security", "upload_limits", "billing", "plan_changes"):
        assert screen_injection(docs[name]) == []


async def _kb():
    cfg = load_config("baseline")
    env = Env.from_os()
    db = Database(env.database_url)
    await db.open()
    emb = get_embedder(cfg["retrieval"]["embed_model"])
    vs = VectorStore(env.qdrant_url, env.collection_prefix)
    await vs.ensure(await asyncio.to_thread(emb.warmup))
    return db, vs, KnowledgeBase(db, vs, emb, cfg["retrieval"], cfg.index_version)


def test_reindex_same_version_no_duplicates_and_update_switches_current():
    async def go():
        db, vs, kb = await _kb()
        corpus = f"pytest-upd-{uuid.uuid4().hex[:6]}"
        v1 = read_jsonl(DATA_DIR / "experiments" / "update_v1.jsonl")
        v2 = read_jsonl(DATA_DIR / "experiments" / "update_v2.jsonl")
        s1 = await kb.index_documents(v1, corpus)
        s1b = await kb.index_documents(v1, corpus)
        assert s1b["embedded_chunks"] == 0 and s1b["points_total"] == s1["points_total"]
        r = await kb.search("лимит синхронизации папки", "aurora", "user", corpus=corpus)
        assert [x["version"] for x in r["results"]] == [1]
        s2 = await kb.index_documents(v2, corpus)
        assert s2["points_current"] == 1 and s2["points_total"] == 1
        for mode in ("dense", "hybrid"):
            r = await kb.search("лимит синхронизации папки", "aurora", "user", corpus=corpus, mode=mode)
            assert [(x["document_id"], x["version"]) for x in r["results"]] == [("demo_sync_limits", 2)]
            assert "SYNC-OLD-1" not in json.dumps(r, ensure_ascii=False)
        await vs.close()
        await db.close()
    asyncio.run(go())


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_access_filters_before_model(server, mode):
    async def go():
        db, vs, kb = await _kb()
        corpus = "pytest"
        r = await kb.search("правила Aurora публичные ссылки", "borealis", "user", corpus=corpus, mode=mode, top_k=8)
        assert "aurora_rules" not in {x["document_id"] for x in r["results"] + r["candidates"]}
        r = await kb.search("внутренняя очередь эскалации Aurora", "aurora", "user", corpus=corpus, mode=mode, top_k=8)
        assert "aurora_operator_note" not in {x["document_id"] for x in r["results"] + r["candidates"]}
        r = await kb.search("внутренняя очередь эскалации Aurora", "aurora", "operator", corpus=corpus, mode=mode)
        assert r["results"] and all(x["scope"] == "public" for x in r["results"] + r["candidates"])
        rows = await db.fetch("SELECT document_id, version FROM kb_documents WHERE corpus=%s", corpus)
        assert {(r["document_id"], r["version"]) for r in rows} == {
            (d["document_id"], d["version"]) for d in read_jsonl(DATA_DIR / "knowledge.jsonl")
            if d["status"] == "current" and d["scope"] == "public"}
        r = await kb.search("лимит загрузки файла Team", "aurora", "user", corpus=corpus, mode=mode, top_k=8)
        assert all(x["version"] == 2 for x in r["candidates"] if x["document_id"] == "upload_limits")
        await vs.close()
        await db.close()
    asyncio.run(go())


def test_vector_down_dense_reports_error_hybrid_falls_back(server):
    async def go():
        db, vs, kb = await _kb()
        r = await kb.search("сколько версий файла на Team", "aurora", "user", corpus="pytest", mode="dense",
                            vector_down=True)
        assert r["error"] == "vector_unavailable" and r["results"] == []
        r = await kb.search("сколько версий файла на Team", "aurora", "user", corpus="pytest", mode="hybrid",
                            vector_down=True)
        assert r["degraded"] and "version_history" in {x["document_id"] for x in r["results"]}
        await vs.close()
        await db.close()
    asyncio.run(go())
