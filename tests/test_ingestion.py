"""Consistency rules of the incremental pipeline (DocStore + Ingestor). Run: .venv/bin/python -m pytest -q"""
import json
import os
import types

import pytest

from company_ai.core.documents import make_doc
from company_ai.ingest.normalize.common import norm_date, safe_join
from company_ai.ingest.pipeline import Ingestor
from company_ai.storage.store import DocStore

CTX = types.SimpleNamespace(apex=None)  # the Apex normalizer needs no lookup tables


def apex_record(doc_id="X1", body="hello world", dept="Engineering_Backend", doc_type="confluence", actors=("Jax",)):
    return {"doc_id": doc_id, "doc_type": doc_type, "title": "Some page", "body": body, "date": "2026-01-02",
            "actors": json.dumps(list(actors)), "tags": "[]", "dept": dept, "is_incident": False, "day": 1}


def upsert(eid, ts, **kw):
    return {"event_id": eid, "op": "upsert", "division": "apex", "source": "confluence",
            "source_ts": ts, "payload": {"record": apex_record(**kw)}}


def delete(eid, ts, doc_id="apex-X1"):
    return {"event_id": eid, "op": "delete", "division": "apex", "source": "confluence", "doc_id": doc_id,
            "source_ts": ts}


@pytest.fixture
def env(tmp_path):
    store = DocStore(str(tmp_path / "t.db"))
    yield store, Ingestor(store, CTX, str(tmp_path / "raw_events"))
    store.close()


def outbox(store):
    return [(r["doc_id"], r["action"], r["priority"]) for r in store.claim_jobs(1000)]


def test_insert_then_duplicate_event_is_noop(env):
    store, ing = env
    assert ing.handle(upsert("e1", "2026-01-01T00:00:00Z")) == "inserted"
    assert ing.handle(upsert("e1", "2026-01-01T00:00:00Z")) == "duplicate_event"
    assert outbox(store) == [("apex-X1", "index", 1)]
    assert store.get("apex-X1")["version"] == 1


def test_same_content_new_event_is_unchanged(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    assert ing.handle(upsert("e2", "2026-01-02T00:00:00Z")) == "unchanged"
    assert len(outbox(store)) == 1  # nothing new to embed


def test_edit_bumps_version_and_enqueues_index(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    assert ing.handle(upsert("e2", "2026-01-02T00:00:00Z", body="hello again")) == "updated"
    d = store.get("apex-X1")
    assert (d["version"], d["text"]) == (2, "hello again")
    assert outbox(store)[-1] == ("apex-X1", "index", 1)


def raw_doc(**acl):
    return make_doc(doc_id="D1", division="redwood", source_type="confluence", title="t", text="body",
                    **({"visibility": "division"} | acl))


def apply(store, eid, ts, doc):
    return store.apply_event({"event_id": eid, "op": "upsert", "source_ts": ts}, doc)


def test_acl_only_change_needs_no_reembedding(env):
    store, _ = env
    apply(store, "e1", "2026-01-01T00:00:00Z", raw_doc())
    out = apply(store, "e2", "2026-01-02T00:00:00Z", raw_doc(visibility="department", departments=["People"]))
    assert out == "acl_updated"
    d = store.get("D1")
    assert d["version"] == 1 and d["departments"] == ["People"]
    assert outbox(store) == [("D1", "acl", 0), ("D1", "index", 1)]  # security job is claimed first


def test_content_and_acl_change_enqueues_acl_first(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    store.complete_jobs([j["seq"] for j in store.claim_jobs()])
    ing.handle(upsert("e2", "2026-01-02T00:00:00Z", dept="HR_Ops", body="new text"))
    assert outbox(store) == [("apex-X1", "acl", 0), ("apex-X1", "index", 1)]


def test_metadata_only_change_is_not_reindexed(env):
    store, _ = env
    apply(store, "e1", "2026-01-01T00:00:00Z", raw_doc())
    out = apply(store, "e2", "2026-01-02T00:00:00Z", raw_doc() | {"metadata": '{"status": "archived"}'})
    assert out == "meta_updated"
    assert store.get("D1")["metadata"] == '{"status": "archived"}'
    assert len(outbox(store)) == 1


def test_out_of_order_older_event_is_stale(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    ing.handle(upsert("e3", "2026-01-03T00:00:00Z", body="newest"))
    assert ing.handle(upsert("e2", "2026-01-02T00:00:00Z", body="older edit")) == "stale"
    assert store.get("apex-X1")["text"] == "newest"


def test_delete_purges_content_and_late_old_upsert_cannot_resurrect(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    assert ing.handle(delete("d1", "2026-01-05T00:00:00Z")) == "deleted"
    d = store.get("apex-X1")
    assert d["deleted"] == 1 and d["text"] == "" and d["participants"] == []
    assert outbox(store)[0] == ("apex-X1", "delete", 0)
    assert ing.handle(upsert("e2", "2026-01-04T00:00:00Z", body="late")) == "stale"
    assert store.get("apex-X1")["deleted"] == 1
    assert ing.handle(upsert("e3", "2026-01-06T00:00:00Z", body="back")) == "restored"
    d = store.get("apex-X1")
    assert (d["deleted"], d["version"], d["text"]) == (0, 2, "back")


def test_delete_before_create_leaves_tombstone(env):
    store, ing = env
    assert ing.handle(delete("d1", "2026-01-05T00:00:00Z")) == "delete_unknown"
    assert ing.handle(upsert("e1", "2026-01-01T00:00:00Z")) == "stale"
    assert store.counts()["documents"] == 0


def test_bad_events_go_to_dead_letters_and_stream_continues(env):
    store, ing = env
    assert ing.handle({"event_id": "../../etc/passwd", "op": "upsert"}) == "failed"
    assert ing.handle({**upsert("e1", "2026-01-01T00:00:00Z"), "payload": {"nope": 1}}) == "failed"
    assert ing.handle(upsert("e2", "2026-01-01T00:00:00Z")) == "inserted"
    assert store.counts()["dead_letters"] == 2


def test_doc_id_mismatch_is_rejected(env):
    store, ing = env
    assert ing.handle({**upsert("e1", "2026-01-01T00:00:00Z"), "doc_id": "apex-OTHER"}) == "failed"
    assert store.get("apex-X1") is None


def test_cursor_moves_with_the_event_and_rolls_back_with_it(env, monkeypatch):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"), cursor=("feed", 1))
    assert store.cursor("feed") == "1"

    def boom(*a, **k):
        raise RuntimeError("crash mid-transaction")
    monkeypatch.setattr(store, "_enqueue", boom)
    with pytest.raises(RuntimeError):
        ing.handle(upsert("e2", "2026-01-02T00:00:00Z", body="changed"), cursor=("feed", 2))
    assert store.cursor("feed") == "1"                 # cursor did not advance
    assert store.get("apex-X1")["text"] == "hello world"  # doc change rolled back too
    assert not store.seen("e2")                        # so a retry will process it


def test_reprocess_reapplies_but_hash_prevents_churn(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    assert ing.handle(upsert("e1", "2026-01-01T00:00:00Z"), reprocess=True) == "unchanged"
    assert len(outbox(store)) == 1


def test_raw_event_is_landed(env, tmp_path):
    _, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(tmp_path / "raw_events") for f in fs]
    assert len(files) == 1 and files[0].endswith("e1.json")
    assert json.load(open(files[0]))["event_id"] == "e1"


def test_reconcile_finds_drift(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    assert store.reconcile() == [("apex-X1", "index")]
    d = store.get("apex-X1")
    store.mark_indexed("apex-X1", d["version"], d["acl_hash"], 1, "m", "c1")
    assert store.reconcile() == []
    ing.handle(upsert("e2", "2026-01-02T00:00:00Z", body="edited"))
    assert store.reconcile() == [("apex-X1", "index")]
    ing.handle(delete("d1", "2026-01-03T00:00:00Z"))
    assert store.reconcile() == [("apex-X1", "delete")]
    apply(store, "e3", "2026-01-01T00:00:00Z", raw_doc())
    d = store.get("D1")
    store.mark_indexed("D1", d["version"], d["acl_hash"], 1, "m", "c1")
    apply(store, "e4", "2026-01-02T00:00:00Z", raw_doc(visibility="participants", participants=["a@x.com"]))
    assert ("D1", "acl") in store.reconcile()


def test_private_apex_conversations_are_participants_only(env):  # K3
    store, ing = env
    ev = upsert("e1", "2026-01-01T00:00:00Z", doc_type="1on1", actors=("Jax", "Deepa"))
    ing.handle(ev)
    d = store.get("apex-X1")
    assert d["visibility"] == "participants"
    assert d["participants"] == ["jax@apexathletics.com", "deepa@apexathletics.com"]


def test_unicode_dash_dates():  # K4
    assert norm_date("2026‑04‑10") == "2026-04-10"


def test_payload_paths_cannot_escape_source_root(tmp_path):
    with pytest.raises(ValueError):
        safe_join(str(tmp_path), "../../etc/passwd")


# ---------------------------------------------------------------- body storage (document_body vs blob files)
@pytest.fixture
def small(tmp_path):
    """Store whose inline limit is 20 bytes, so normal test bodies become blob files."""
    store = DocStore(str(tmp_path / "s.db"), inline_max=20)
    yield store, Ingestor(store, CTX, str(tmp_path / "raw_events")), tmp_path / "blobs"
    store.close()


def blob_files(d):
    return sorted(p.name for p in d.rglob("*.txt")) if d.exists() else []


def test_documents_table_has_no_text_column(env):
    store, _ = env
    cols = [r[1] for r in store.db.execute("PRAGMA table_info(documents)")]
    assert "text" not in cols and cols[-1] == "metadata"  # slim rows; long metadata last


def test_small_body_is_inline(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    d = store.get("apex-X1")
    assert d["body_ref"] is None and d["text"] == "hello world" and d["text_len"] == 11


def test_large_body_goes_to_blob_file_and_is_released(small):
    store, ing, blobs = small
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z", body="a body longer than twenty bytes"))
    d = store.get("apex-X1")
    assert d["body_ref"].startswith("blob:") and d["text"] == "a body longer than twenty bytes"
    assert store.db.execute("SELECT count(*) FROM document_body").fetchone()[0] == 0
    first = blob_files(blobs)
    ing.handle(upsert("e2", "2026-01-02T00:00:00Z", body="a different body, also long enough"))
    assert len(blob_files(blobs)) == 1 and blob_files(blobs) != first  # old blob removed after commit
    ing.handle(upsert("e3", "2026-01-03T00:00:00Z", body="short"))   # back to inline
    assert blob_files(blobs) == [] and store.get("apex-X1")["text"] == "short"


def test_delete_removes_blob(small):
    store, ing, blobs = small
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z", body="a body longer than twenty bytes"))
    ing.handle(delete("d1", "2026-01-02T00:00:00Z"))
    assert blob_files(blobs) == [] and store.get("apex-X1")["text"] == ""


def test_shared_blob_survives_until_last_reference(small):
    store, ing, blobs = small
    body = "identical long body shared by two docs"
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z", body=body))
    ing.handle(upsert("e2", "2026-01-01T00:00:00Z", body=body, doc_id="X2"))
    assert len(blob_files(blobs)) == 1
    ing.handle(delete("d1", "2026-01-02T00:00:00Z"))
    assert len(blob_files(blobs)) == 1 and store.get("apex-X2")["text"] == body
    ing.handle(delete("d2", "2026-01-02T00:00:00Z", doc_id="apex-X2"))
    assert blob_files(blobs) == []


def test_rolled_back_blob_is_garbage_collected(small, monkeypatch):
    store, ing, blobs = small
    monkeypatch.setattr(store, "_enqueue", lambda *a: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError):
        ing.handle(upsert("e1", "2026-01-01T00:00:00Z", body="a body longer than twenty bytes"))
    assert len(blob_files(blobs)) == 1 and store.get("apex-X1") is None  # orphan file, no row
    assert store.gc_blobs() == 1 and blob_files(blobs) == []


def test_source_ref_points_at_original_and_is_not_content(env):
    store, ing = env
    ing.handle(upsert("e1", "2026-01-01T00:00:00Z"))
    assert store.get("apex-X1")["source_ref"] == "orgforge/corpus/corpus-00000.parquet#doc_id=X1"
    d = store.get("apex-X1")
    moved = dict(d, source_ref="elsewhere#1", metadata=d["metadata"])
    assert apply(store, "e2", "2026-01-02T00:00:00Z", {k: moved[k] for k in raw_doc()}) == "meta_updated"
    assert len(outbox(store)) == 1  # a moved original does not mean re-embedding


def test_chunk_tables_exist_and_fts_finds_exact_ids(env):
    store, _ = env
    store.db.execute("INSERT INTO chunks_fts(rowid, text) VALUES (1, 'ticket INT-1000001 boot delay')")
    rows = store.db.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH '\"INT-1000001\"'").fetchall()
    assert [r[0] for r in rows] == [1]


def test_doc_id_of_is_the_rule_normalize_uses():
    """Seed, feed and tools must get ids from one function: doc_id_of() == normalize()['doc_id']."""
    from company_ai.ingest.normalize import doc_id_of
    from company_ai.ingest.normalize import apex, inazuma, redwood
    ctx_inz = inazuma.InazumaContext("/nonexistent", [{"emp_id": "e1", "email": "a@inazuma.com"}])
    cases = [
        (inazuma, ctx_inz, "inazuma", "email", {"index": 0, "record": {
            "email_id": "m-7", "subject": "Hi", "sender_name": "A", "sender_email": "a@inazuma.com",
            "recipient_name": "B", "recipient_email": "b@inazuma.com", "date": "2024-01-02", "body": "x"}}),
        (inazuma, ctx_inz, "inazuma", "social_post", {"index": 5, "record": {
            "emp_id": "e1", "Title": "Launch", "Post": "We shipped"}}),
        (inazuma, ctx_inz, "inazuma", "client", {"index": 3, "record": {"client_id": "C-9", "business_name": "X"}}),
        (apex, None, "apex", "slack", {"record": {"doc_id": "abc", "doc_type": "slack", "title": "t", "body": "b",
                                                 "date": "2024-01-01", "actors": "[]"}}),
    ]
    for mod, ctx, div, src, payload in cases:
        assert doc_id_of(div, src, payload) == mod.normalize(ctx, src, payload)["doc_id"]
    # ids come from record keys, never positions (E14)
    moved = dict(cases[1][4], index=99)
    assert doc_id_of("inazuma", "social_post", moved) == doc_id_of("inazuma", "social_post", cases[1][4])
    assert redwood.doc_id("slack", {"path": "slack/x.json", "record": {"dataset_doc_uuid": "dsid_1"}}) == "dsid_1"
