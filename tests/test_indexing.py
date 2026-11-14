"""Chunker, indexer and hybrid retrieval, with a fake embedder (no Ollama). Run: .venv/bin/python -m pytest -q"""
import json
import types

import pytest

from company_ai.index.chunking import MAX_CHARS, chunk_document, spans
from company_ai.index.embedding import FakeEmbedder
from company_ai.index.indexer import Indexer
from company_ai.ingest.pipeline import Ingestor
from company_ai.retrieval.rerank import FakeReranker
from company_ai.retrieval.retrieve import Retriever, fts_query
from company_ai.storage.store import DocStore
from company_ai.index.vector_index import VectorIndex

CTX = types.SimpleNamespace(apex=None)
LONG = "\n\n".join(f"## Section {i}\n" + " ".join(f"word{i}_{j}" for j in range(150)) for i in range(6))


def ev(eid, ts, doc_id="X1", body="hello world", dept="Engineering_Backend", doc_type="confluence", actors=("Jax",)):
    rec = {"doc_id": doc_id, "doc_type": doc_type, "title": f"Page {doc_id}", "body": body, "date": "2026-01-02",
           "actors": json.dumps(list(actors)), "tags": "[]", "dept": dept, "is_incident": False, "day": 1}
    return {"event_id": eid, "op": "upsert", "division": "apex", "source": doc_type, "source_ts": ts,
            "payload": {"record": rec}}


def delete(eid, ts, doc_id="apex-X1"):
    return {"event_id": eid, "op": "delete", "division": "apex", "source": "confluence", "doc_id": doc_id,
            "source_ts": ts}


@pytest.fixture
def env(tmp_path):
    store = DocStore(str(tmp_path / "t.db"))
    store.db.execute("CREATE TABLE employees (emp_id TEXT, name TEXT, email TEXT, division TEXT, department TEXT)")
    store.db.executemany("INSERT INTO employees VALUES (?,?,?,?,?)", [
        ("apex:Jax", "Jax", "jax@apexathletics.com", "apex", "Engineering"),
        ("apex:Hana", "Hana", "hana@apexathletics.com", "apex", "HR"),
        ("rw_1", "Ann", "ann@redwoodinference.com", "redwood", "Engineering"),
        ("emp_0000", "Group CEO", "ceo@inazuma.com", "inazuma", "Management")])
    emb = FakeEmbedder()
    vx = VectorIndex(str(tmp_path / "index"), emb.name, emb.dims, "1")
    ix = Indexer(store, vx, emb)
    yield types.SimpleNamespace(store=store, ing=Ingestor(store, CTX, str(tmp_path / "raw")), vx=vx, ix=ix, emb=emb,
                                rt=Retriever(store, vx, emb))
    store.close()


def lance_rows(e, doc_id):
    return sorted(e.vx.rows_for([doc_id]), key=lambda r: r["chunk_no"])


def chunk_rows(e, doc_id):
    return e.store.db.execute("SELECT count(*) FROM chunks WHERE doc_id=?", (doc_id,)).fetchone()[0]


def fts_hits(e, word):
    return e.store.db.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (f'"{word}"',)).fetchone()[0]


# ------------------------------------------------------------------ chunker
def test_spans_cover_all_text_and_respect_max():
    sp = spans(LONG, "confluence")
    covered = set(i for s, e in sp for i in range(s, e))
    assert all(i in covered for i, c in enumerate(LONG) if not c.isspace())
    assert all(e - s <= MAX_CHARS for s, e in sp) and len(sp) > 1


def test_conversations_split_on_whole_messages():
    chat = "\n".join(f"User{i}: " + " ".join(["message text"] * 20) for i in range(30))
    for s, e in spans(chat, "slack"):
        assert chat[s:].startswith("User") and (e == len(chat) or chat[e] == "\n")


def test_overlap_carries_trailing_pieces():
    sp = spans(LONG, "confluence")
    assert any(sp[i + 1][0] < sp[i][1] for i in range(len(sp) - 1))


def test_embed_text_has_context_header():
    c = chunk_document({"title": "Runbook X", "source_type": "confluence", "category": "sre", "date": "2026-01-02"},
                       "Restart the pod.")[0]
    assert c.embed_text.startswith("Runbook X · confluence · sre · 2026-01-02\n\n")


def test_fts_query_quotes_tokens():
    assert fts_query('INT-1000001 "boot" delay?') == '"INT-1000001" OR "boot" OR "delay"'


# ------------------------------------------------------------------ indexer
def test_outbox_drain_indexes_everywhere_and_reconcile_is_clean(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", body=LONG))
    env.ix.drain_outbox()
    n = chunk_rows(env, "apex-X1")
    assert n > 1 and len(lance_rows(env, "apex-X1")) == n and fts_hits(env, "word3_7") == 1
    assert env.store.counts()["outbox_pending"] == 0 and env.store.reconcile() == []


def test_edit_reembeds_only_changed_chunks(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", body=LONG))
    env.ix.drain_outbox()
    before = len(env.emb.texts)
    env.ing.handle(ev("e2", "2026-01-02T00:00:00Z", body=LONG + "\n\n## Appendix\nnew closing words"))
    env.ix.drain_outbox()
    assert 0 < len(env.emb.texts) - before < chunk_rows(env, "apex-X1")  # most vectors were reused
    assert {r["doc_version"] for r in lance_rows(env, "apex-X1")} == {2}


def test_acl_only_change_retags_without_embedding(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", doc_type="1on1", actors=("Jax", "Deepa")))
    env.ix.drain_outbox()
    calls = env.emb.calls
    env.ing.handle(ev("e2", "2026-01-02T00:00:00Z", doc_type="1on1", actors=("Jax", "Deepa", "Hana")))
    env.ix.drain_outbox()
    assert "hana@apexathletics.com" in lance_rows(env, "apex-X1")[0]["participants"]
    # actors also live in metadata, but metadata is not content, so only the ACL path ran
    assert env.emb.calls == calls and env.store.reconcile() == []


def test_delete_removes_vectors_chunks_and_keywords(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", body=LONG))
    env.ix.drain_outbox()
    env.ing.handle(delete("d1", "2026-01-02T00:00:00Z"))
    env.ix.drain_outbox()
    assert lance_rows(env, "apex-X1") == [] and chunk_rows(env, "apex-X1") == 0 and fts_hits(env, "word3_7") == 0
    assert env.store.index_state_of(["apex-X1"]) == {}


def test_crash_between_lance_and_sqlite_is_redone(env, monkeypatch):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", body=LONG))
    real = env.store.apply_index_batch
    monkeypatch.setattr(env.store, "apply_index_batch", lambda **kw: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError):
        env.ix.drain_outbox()
    assert lance_rows(env, "apex-X1") and chunk_rows(env, "apex-X1") == 0   # half-done
    assert env.store.counts()["outbox_pending"] == 1                          # job not marked done
    monkeypatch.setattr(env.store, "apply_index_batch", real)
    env.ix.drain_outbox()
    assert len(lance_rows(env, "apex-X1")) == chunk_rows(env, "apex-X1")    # redone, no duplicates
    assert env.store.reconcile() == []


def test_backfill_uses_reconcile(env):
    env.store.bulk_seed([{"doc_id": f"S{i}", "division": "apex", "dataset": "t", "source_type": "confluence",
                          "category": "Engineering", "doc_subtype": None, "title": f"seed {i}", "text": f"seed body {i}",
                          "date": None, "author": None, "visibility": "division", "departments": [],
                          "participants": [], "metadata": None, "source_ref": None} for i in range(5)],
                        normalizer_version="t", source_ts_of=lambda d: "1970-01-01T00:00:00Z")
    assert env.ix.backfill() == 5 and env.store.reconcile() == [] and env.vx.count() == 5


# ------------------------------------------------------------------ retrieval + access
def test_retrieval_respects_department_and_participants(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", doc_id="ENG", body="kubernetes rollout checklist"))
    env.ing.handle(ev("e2", "2026-01-01T00:00:00Z", doc_id="PRIV", doc_type="1on1", actors=("Jax", "Deepa"),
                      body="kubernetes career chat"))
    env.ix.drain_outbox()
    docs = lambda who: {h["doc_id"] for h in env.rt.search("kubernetes", who)}  # noqa: E731
    assert docs("jax@apexathletics.com") == {"apex-ENG", "apex-PRIV"}   # dept member + participant
    assert docs("hana@apexathletics.com") == set()                      # HR, not a participant
    assert docs("ann@redwoodinference.com") == set()                    # other division
    assert docs("ceo@inazuma.com") == {"apex-ENG", "apex-PRIV"}        # group admin override


def test_query_time_recheck_blocks_acl_tightened_before_reindex(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", doc_type="1on1", actors=("Jax", "Hana"), body="salary talk"))
    env.ix.drain_outbox()
    assert env.rt.search("salary", "hana@apexathletics.com")
    env.ing.handle(ev("e2", "2026-01-02T00:00:00Z", doc_type="1on1", actors=("Jax",), body="salary talk"))
    # the index still says Hana is a participant (job not processed yet) ...
    assert "hana@apexathletics.com" in lance_rows(env, "apex-X1")[0]["participants"]
    # ... but the re-check against SQLite's current ACL drops it
    assert env.rt.search("salary", "hana@apexathletics.com") == []


def test_retrieved_text_comes_from_body_offsets(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", body=LONG))
    env.ix.drain_outbox()
    hit = env.rt.search("word4_10", "jax@apexathletics.com", k=1)[0]
    assert "word4_10" in hit["text"] and "keyword" in hit["via"] and hit["source_ref"].endswith("doc_id=X1")


# ------------------------------------------------------------------ rerank (D49)
class Recording(FakeReranker):
    def __init__(self):
        self.seen = []

    def score(self, query, passages):
        self.seen.append(list(passages))
        return super().score(query, passages)


def rerank_env(env):
    for i, body in enumerate(["kubernetes notes", "kubernetes kubernetes misc", "kubernetes rollout checklist steps"]):
        env.ing.handle(ev(f"e{i}", "2026-01-01T00:00:00Z", doc_id=f"K{i}", body=body))
    env.ix.drain_outbox()


def test_rerank_reorders_top_hits_and_scores_the_embedded_passage(env):
    rerank_env(env)
    rr = Recording()
    rt = Retriever(env.store, env.vx, env.emb, reranker=rr, rerank_depth=10)
    hits = rt.search("kubernetes rollout checklist", "jax@apexathletics.com", k=1, timings=(t := {}))
    assert hits[0]["doc_id"] == "apex-K2" and hits[0]["rerank_score"] == 3.0 and "rerank_ms" in t
    assert len(rr.seen[0]) == 3                                      # k=1 still re-scores the whole depth
    assert all(p.startswith("Page apex-K") or p.startswith("Page K") for p in rr.seen[0])  # header + chunk text


def test_rerank_depth_limits_what_is_reordered(env):
    rerank_env(env)
    plain = env.rt.search("kubernetes rollout checklist", "jax@apexathletics.com", k=3)
    rt = Retriever(env.store, env.vx, env.emb, reranker=FakeReranker(), rerank_depth=1)
    got = rt.search("kubernetes rollout checklist", "jax@apexathletics.com", k=3)
    assert [h["doc_id"] for h in got] == [h["doc_id"] for h in plain]  # depth 1: nothing to reorder
    assert "rerank_score" in got[0] and "rerank_score" not in got[1]


# ------------------------------------------------------------------ K12 / E15
def test_snippet_correct_between_edit_and_reindex(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", body=LONG))
    env.ix.drain_outbox()
    # insert text at the very start: every later offset shifts, but the index has not caught up yet
    env.ing.handle(ev("e2", "2026-01-02T00:00:00Z", body="## Preface\n" + "intro " * 300 + "\n\n" + LONG))
    hit = env.rt.search("word4_10", "jax@apexathletics.com", k=1)[0]
    assert "word4_10" in hit["text"]          # re-located by chunk_hash in the new body
    env.ing.handle(ev("e3", "2026-01-03T00:00:00Z", body="completely different text"))
    assert all("word4_10" not in h["text"] for h in env.rt.search("word4_10", "jax@apexathletics.com"))


def test_replace_is_one_commit_and_drops_vanished_chunks(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", body=LONG))
    env.ix.drain_outbox()
    assert len(lance_rows(env, "apex-X1")) > 1
    v0 = env.vx.table.version
    env.ing.handle(ev("e2", "2026-01-02T00:00:00Z", body="short now"))
    env.ix.drain_outbox()
    assert [r["chunk_no"] for r in lance_rows(env, "apex-X1")] == [0]   # no orphans from the old version
    assert env.vx.table.version == v0 + 1                                # a single commit
    assert env.store.reconcile() == []


def test_answer_time_window_and_quote_rules():
    from company_ai.query.answer import pick_window, quote_in, window_dates
    assert window_dates("recent", "2026-11-10") == ("2026-10-12", "2026-11-11")
    assert window_dates("none", "2026-11-10") is None
    assert pick_window("recent", "was there a production issue recently?") == "recent"
    assert pick_window("recent", "In the Feb 12, 2026 incident, what was the root cause?") == "none"
    assert pick_window("recent", "who approves STALE-ORPHAN terminations?") == "none"  # no relative words
    text = "Default limits: 10MiB per file, 50MiB per request. Configurable per tenant."
    assert quote_in("Default limits: 10MiB per file, 50MiB per request.", text)
    assert quote_in("default limits 10MiB per file, 50 MiB per request", text)  # small paraphrase: 0.85 rule
    assert not quote_in("The incident was classified Sev1.", text)


def test_retrieval_date_window_filters_both_legs(env):
    env.ing.handle(ev("e1", "2026-01-01T00:00:00Z", body="kubernetes rollout checklist"))  # dated 2026-01-02
    env.ix.drain_outbox()
    docs = lambda w: {h["doc_id"] for h in env.rt.search("kubernetes", "ceo@inazuma.com", window=w)}  # noqa: E731
    assert docs(None) == {"apex-X1"}
    assert docs(("2026-01-02", "2026-01-03")) == {"apex-X1"}   # from inclusive
    assert docs(("2026-01-03", "2026-02-01")) == set()         # outside, for vector AND keyword leg
    assert docs(("2025-12-01", "2026-01-02")) == set()         # to is exclusive


def test_yes_no_evidence_candidates_need_key_words():
    from company_ai.query.answer import candidates, key_words
    hits = [{"title": "[SEV1] FiskPay intermittent 504 spike", "text": "We are in a live campaign. It hurts production."},
            {"title": "Weekly notes", "text": "Severity was assessed as sev-1 by the on-call. Unrelated line here."}]
    assert key_words("Was it Sev1?") == {"sev1"}
    c = candidates("Was it Sev1?", hits)
    assert c[0] == (1, "[SEV1] FiskPay intermittent 504 spike")       # title counts as evidence
    assert (2, "Severity was assessed as sev-1 by the on-call.") in c  # "sev-1" == "sev1" without punctuation
    assert all("campaign" not in s for _, s in c)                      # no key word -> never a candidate
    assert candidates("Was the CEO informed?", hits) == []


def test_generic_words_are_not_evidence_and_no_needs_negation():
    from company_ai.query.answer import NEGATION, key_words
    assert key_words("Was this a Sev1 issue?") == {"sev1"}
    assert key_words("Was there a FiskPay incident recently?") == {"fiskpay"}
    assert NEGATION.search("No infra-manager approval was recorded.")
    assert NEGATION.search("It wasn't escalated.")
    assert not NEGATION.search("FiskPay is seeing intermittent 504s in production.")


def test_watch_mode_optimizes_only_after_writes_and_at_most_every_interval():
    from company_ai.index.indexer import OptimizeSchedule

    class VI:
        calls = 0

        def optimize(self):
            VI.calls += 1

    t = [0.0]
    opt = OptimizeSchedule(VI(), every_s=600, clock=lambda: t[0])
    t[0] = 700
    assert not opt.tick() and VI.calls == 0          # nothing written: no optimize
    opt.written(3)
    assert opt.tick() and VI.calls == 1              # writes + interval passed
    opt.written(2)
    t[0] = 900
    assert not opt.tick() and VI.calls == 1          # writes, but only 200 s since the last one
    t[0] = 1300
    assert opt.tick() and VI.calls == 2
    opt.written(0)
    t[0] = 5000
    assert not opt.tick() and VI.calls == 2          # an empty poll is not a write


def test_ann_index_build_and_search(tmp_path):
    import numpy as np
    from company_ai.index.vector_index import VectorIndex

    rng = np.random.default_rng(0)
    vx = VectorIndex(str(tmp_path), "m", 32, 1, nprobes=4, refine_factor=5)
    vecs = rng.standard_normal((2000, 32)).astype("float32")
    vx.table.add([dict(chunk_id=f"c{i}", doc_id=f"d{i}", doc_version=1, chunk_no=0, chunk_hash=str(i),
                       division="apex", source_type="doc", category="x", date="2026-01-01",
                       visibility="group" if i % 2 else "division", departments=[], participants=[],
                       vector=v.tolist()) for i, v in enumerate(vecs)])
    assert vx.ann_index() is None
    vx.build_ann_index(num_partitions=8, num_sub_vectors=4)
    assert vx.ann_index().index_type == "IvfPq"
    hits = vx.search(vecs[7], k=5)
    assert hits[0]["chunk_id"] == "c7"                      # refine re-scores with full vectors
    assert len(vx.search(vecs[8], k=5, where="visibility = 'group'")) == 5   # prefilter still fills k
    vx.exact = True
    assert vx.search(vecs[7], k=1)[0]["chunk_id"] == "c7"
