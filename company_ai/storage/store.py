"""DocStore: SQLite source of truth for documents, their bodies, the chunk map, and ingestion bookkeeping.

Tables
  documents         one SLIM row per document: identity, ACL, hashes, version, tombstone, pointers.
                    No text here, so ACL checks / scans never read through long bodies (overflow pages).
  document_body     doc_id -> full cleaned text, for bodies up to inline_max bytes (default 1 MB)
  data/blobs/       larger bodies as content-addressed files  <sha256[:2]>/<sha256>.txt   (documents.body_ref)
  chunks            chunk map: doc_id, version, char offsets into the body, chunk_hash   (filled by the indexer)
  chunks_fts        FTS5 keyword index over chunk text, contentless (text lives only in the body)
  processed_events  event_id -> outcome          (replay / duplicate guard)
  index_outbox      jobs for the indexer         (transactional outbox: written in the same txn as the doc)
  index_state       what the vector index holds  (lets reconcile() find drift)
  sync_cursors      where each feed/source left off (advanced in the same txn as the event)
  dead_letters      events that failed to validate / normalize
  meta              key/value (seed manifest, cut-offs)
  employees, hr_records  structured people data (never embedded)

Rules applied by apply_event() inside ONE transaction:
  * event_id already processed            -> duplicate_event (no-op)      [unless reprocess=True]
  * event older than the stored source_ts -> stale (ignored)              [out-of-order protection]
  * upsert, new doc                       -> inserted   + outbox index
  * upsert, content changed               -> updated    + outbox index (+ acl job first if ACL changed too)
  * upsert, only ACL changed              -> acl_updated + outbox acl (priority 0, no re-embedding)
  * upsert, only metadata/source_ref      -> meta_updated (row updated, nothing to re-index)
  * upsert, nothing changed               -> unchanged
  * upsert onto a tombstone (newer)       -> restored   + outbox index
  * delete                                -> deleted: body purged, tombstone kept, outbox delete (priority 0)
  * delete of an unknown doc              -> tombstone created so a late, older upsert cannot create it

Blob files are written BEFORE the transaction commits (named by content hash, so a retry rewrites the same
file). A rollback can therefore leave an unreferenced file; gc_blobs() removes those. Blobs released by a
committed change are removed right after the commit if nothing else references them.
"""
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone

from company_ai.core.documents import DOC_COLS, LIST_COLS, acl_hash, content_hash

INLINE_MAX_BYTES = 1_000_000  # bodies above this go to data/blobs/ (SQLite reads small values faster than files)
ROW_COLS = [c for c in DOC_COLS if c not in ("text", "metadata")]  # metadata is stored last (can be long)

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    division TEXT, dataset TEXT, source_type TEXT, category TEXT, doc_subtype TEXT,
    title TEXT, date TEXT, author TEXT,
    visibility TEXT, departments TEXT NOT NULL DEFAULT '[]', participants TEXT NOT NULL DEFAULT '[]',
    source_ref TEXT,                          -- original record under data/raw/ ("path" or "path#key")
    content_hash TEXT, acl_hash TEXT,
    version INTEGER NOT NULL DEFAULT 1,       -- bumps on every content change
    source_ts TEXT NOT NULL,                  -- when it last changed at the source (ordering key)
    deleted INTEGER NOT NULL DEFAULT 0,
    normalizer_version TEXT,
    origin TEXT,                              -- 'seed' or 'feed'
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_event_id TEXT,
    text_len INTEGER NOT NULL DEFAULT 0,      -- characters in the body
    body_ref TEXT,                            -- NULL = in document_body; 'blob:<sha256>' = file in data/blobs/
    metadata TEXT                             -- raw source leftovers (JSON); last column on purpose
);
CREATE INDEX IF NOT EXISTS documents_div_src ON documents(division, source_type);
CREATE INDEX IF NOT EXISTS documents_date ON documents(division, date);
CREATE INDEX IF NOT EXISTS documents_body_ref ON documents(body_ref) WHERE body_ref IS NOT NULL;

CREATE TABLE IF NOT EXISTS document_body (doc_id TEXT PRIMARY KEY, text TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_rowid INTEGER PRIMARY KEY,          -- integer key shared with chunks_fts
    chunk_id TEXT NOT NULL UNIQUE,            -- '<doc_id>#<n>'
    doc_id TEXT NOT NULL, doc_version INTEGER NOT NULL, chunk_no INTEGER NOT NULL,
    char_start INTEGER NOT NULL, char_end INTEGER NOT NULL,   -- chunk text = body[char_start:char_end]
    chunk_hash TEXT NOT NULL,                 -- embedding cache key (with the model name)
    chunker_version TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 2');

CREATE TABLE IF NOT EXISTS processed_events (
    event_id TEXT PRIMARY KEY, doc_id TEXT, op TEXT, outcome TEXT NOT NULL, processed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS index_outbox (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL, action TEXT NOT NULL CHECK (action IN ('index', 'acl', 'delete')),
    priority INTEGER NOT NULL,               -- 0 = security-relevant (delete / acl), 1 = content
    enqueued_at TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, done_at TEXT
);
CREATE INDEX IF NOT EXISTS outbox_pending ON index_outbox(done_at, priority, seq);
CREATE TABLE IF NOT EXISTS index_state (
    doc_id TEXT PRIMARY KEY, indexed_version INTEGER, indexed_acl_hash TEXT, chunk_count INTEGER,
    embed_model TEXT, chunker_version TEXT, indexed_at TEXT
);
CREATE TABLE IF NOT EXISTS sync_cursors (name TEXT PRIMARY KEY, position TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS dead_letters (
    event_id TEXT PRIMARY KEY, division TEXT, source TEXT, error TEXT NOT NULL, raw_path TEXT,
    failed_at TEXT NOT NULL, retried_at TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

OUTCOMES = ("duplicate_event", "stale", "inserted", "updated", "acl_updated", "meta_updated", "unchanged",
            "restored", "deleted", "delete_unknown", "ignored")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _row_values(d):
    return [json.dumps(d.get(c) or [], ensure_ascii=False) if c in LIST_COLS else d.get(c) for c in ROW_COLS]


class DocStore:
    def __init__(self, path, blob_dir=None, inline_max=INLINE_MAX_BYTES):
        self.path = path
        self.blob_dir = blob_dir or os.path.join(os.path.dirname(os.path.abspath(path)), "blobs")
        self.inline_max = inline_max
        self.db = sqlite3.connect(path, isolation_level=None, timeout=30)  # autocommit; we manage txns explicitly
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._released = []  # blob hashes a pending transaction stopped referencing

    def close(self):
        self.db.close()

    # ------------------------------------------------------------------ transactions
    def _begin(self):
        self.db.execute("BEGIN IMMEDIATE")  # take the write lock up front: no lost updates between read and write
        self._released = []

    def _commit(self):
        self.db.execute("COMMIT")
        released, self._released = self._released, []
        for h in released:
            self._remove_blob_if_unreferenced(h)

    def _rollback(self):
        self.db.execute("ROLLBACK")
        self._released = []

    def _enqueue(self, doc_id, action, t):
        self.db.execute("INSERT INTO index_outbox(doc_id, action, priority, enqueued_at) VALUES (?,?,?,?)",
                        (doc_id, action, 0 if action in ("delete", "acl") else 1, t))

    def _set_cursor(self, cursor, t):
        if cursor:
            name, position = cursor
            self.db.execute("INSERT INTO sync_cursors VALUES (?,?,?) ON CONFLICT(name) DO UPDATE SET "
                            "position=excluded.position, updated_at=excluded.updated_at", (name, str(position), t))

    # ------------------------------------------------------------------ bodies
    def _blob_path(self, h):
        return os.path.join(self.blob_dir, h[:2], f"{h}.txt")

    def _write_blob(self, data):
        h = hashlib.sha256(data).hexdigest()
        path = self._blob_path(h)
        if not os.path.exists(path):  # content-addressed: same text -> same file, safe to retry
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.tmp-{os.getpid()}"
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        return h

    def _store_body(self, doc_id, text, old_ref):
        """Write the body (inside the caller's transaction). Returns (body_ref, text_len)."""
        data = text.encode("utf-8")
        if len(data) > self.inline_max:
            ref = f"blob:{self._write_blob(data)}"
            self.db.execute("DELETE FROM document_body WHERE doc_id=?", (doc_id,))
        else:
            ref = None
            self.db.execute("INSERT INTO document_body(doc_id, text) VALUES (?,?) "
                            "ON CONFLICT(doc_id) DO UPDATE SET text=excluded.text", (doc_id, text))
        if old_ref and old_ref != ref:
            self._released.append(old_ref[5:])
        return ref, len(text)

    def _drop_body(self, doc_id, old_ref):
        self.db.execute("DELETE FROM document_body WHERE doc_id=?", (doc_id,))
        if old_ref:
            self._released.append(old_ref[5:])

    def _remove_blob_if_unreferenced(self, h):
        if not self.db.execute("SELECT 1 FROM documents WHERE body_ref=?", (f"blob:{h}",)).fetchone():
            try:
                os.remove(self._blob_path(h))
            except FileNotFoundError:
                pass

    def text_of(self, doc_id):
        r = self.db.execute("SELECT body_ref FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if r is None:
            return None
        if r["body_ref"]:
            with open(self._blob_path(r["body_ref"][5:]), encoding="utf-8") as f:
                return f.read()
        b = self.db.execute("SELECT text FROM document_body WHERE doc_id=?", (doc_id,)).fetchone()
        return b["text"] if b else ""

    def gc_blobs(self):
        """Remove blob files no document references (left behind by rolled-back transactions or crashes)."""
        live = {r[0][5:] for r in self.db.execute("SELECT body_ref FROM documents WHERE body_ref IS NOT NULL")}
        removed = 0
        if not os.path.isdir(self.blob_dir):
            return 0
        for dp, _, fs in os.walk(self.blob_dir):
            for f in fs:
                if f.split(".")[0] not in live or ".tmp-" in f:
                    os.remove(os.path.join(dp, f))
                    removed += 1
        return removed

    # ------------------------------------------------------------------ the core
    def seen(self, event_id):
        return self.db.execute("SELECT 1 FROM processed_events WHERE event_id=?", (event_id,)).fetchone() is not None

    def apply_event(self, event, doc, *, normalizer_version=None, reprocess=False, cursor=None):
        """Apply one event atomically. `doc` is the normalized Document for upserts (None if not a document)."""
        op, ts, eid = event["op"], event["source_ts"], event["event_id"]
        doc_id = (doc or {}).get("doc_id") or event.get("doc_id")
        t = now()
        self._begin()
        try:
            if not reprocess and self.seen(eid):
                outcome = "duplicate_event"
            else:
                cur = self.db.execute("SELECT version, source_ts, deleted, content_hash, acl_hash, metadata, "
                                      "source_ref, body_ref FROM documents WHERE doc_id=?",
                                      (doc_id,)).fetchone() if doc_id else None
                if op == "upsert":
                    outcome = self._upsert(cur, doc, ts, eid, normalizer_version, t)
                elif op == "delete":
                    outcome = self._delete(cur, event, doc_id, ts, eid, t)
                else:
                    raise ValueError(f"unknown op {op!r}")
                self.db.execute("INSERT OR REPLACE INTO processed_events VALUES (?,?,?,?,?)",
                                (eid, doc_id, op, outcome, t))
            self._set_cursor(cursor, t)
            self._commit()
        except BaseException:
            self._rollback()
            raise
        return outcome

    def _write_row(self, doc, cur, ts, eid, nv, t, body):
        ch, ah = content_hash(doc), acl_hash(doc)
        cols = ROW_COLS + ["content_hash", "acl_hash", "source_ts", "deleted", "normalizer_version", "updated_at",
                           "last_event_id", "metadata"]
        vals = _row_values(doc) + [ch, ah, ts, 0, nv, t, eid, doc.get("metadata")]
        if body is not None:
            cols += ["body_ref", "text_len"]
            vals += list(body)
        if cur is None:
            self.db.execute(f"INSERT INTO documents({','.join(cols)}, version, origin, created_at) "
                            f"VALUES ({','.join('?' * len(cols))}, 1, 'feed', ?)", vals + [t])
        else:
            bump = 1 if (cur["deleted"] or ch != cur["content_hash"]) else 0
            self.db.execute(f"UPDATE documents SET {', '.join(c + '=?' for c in cols)}, version=version+? "
                            f"WHERE doc_id=?", vals + [bump, doc["doc_id"]])

    def _upsert(self, cur, doc, ts, eid, nv, t):
        if doc is None or not (doc.get("text") or "").strip():
            return "ignored"
        if cur is not None and ts < cur["source_ts"]:
            return "stale"
        doc_id = doc["doc_id"]
        if cur is None:
            body = self._store_body(doc_id, doc["text"], None)
            self._write_row(doc, None, ts, eid, nv, t, body)
            self._enqueue(doc_id, "index", t)
            return "inserted"
        content_changed = content_hash(doc) != cur["content_hash"]
        acl_changed = acl_hash(doc) != cur["acl_hash"]
        if not (cur["deleted"] or content_changed or acl_changed):
            meta_changed = (doc.get("metadata"), doc.get("source_ref")) != (cur["metadata"], cur["source_ref"])
            self.db.execute("UPDATE documents SET metadata=?, source_ref=?, source_ts=?, normalizer_version=?, "
                            "last_event_id=?, updated_at=CASE WHEN ? THEN ? ELSE updated_at END WHERE doc_id=?",
                            (doc.get("metadata"), doc.get("source_ref"), ts, nv, eid, meta_changed, t, doc_id))
            return "meta_updated" if meta_changed else "unchanged"
        body = self._store_body(doc_id, doc["text"], cur["body_ref"]) if (cur["deleted"] or content_changed) else None
        self._write_row(doc, cur, ts, eid, nv, t, body)
        if acl_changed and not cur["deleted"]:
            self._enqueue(doc_id, "acl", t)  # priority 0: tighten access before re-embedding finishes
        if cur["deleted"] or content_changed:
            self._enqueue(doc_id, "index", t)
        return "restored" if cur["deleted"] else ("updated" if content_changed else "acl_updated")

    def _delete(self, cur, event, doc_id, ts, eid, t):
        if not doc_id:
            raise ValueError("delete event without doc_id")
        if cur is None:
            self.db.execute("INSERT INTO documents(doc_id, division, source_type, visibility, source_ts, deleted, "
                            "origin, created_at, updated_at, last_event_id) VALUES (?,?,?,'division',?,1,'feed',?,?,?)",
                            (doc_id, event.get("division"), event.get("source"), ts, t, t, eid))
            return "delete_unknown"
        if ts < cur["source_ts"]:
            return "stale"
        if cur["deleted"]:
            self.db.execute("UPDATE documents SET source_ts=?, last_event_id=? WHERE doc_id=?", (ts, eid, doc_id))
            return "unchanged"
        # Purge the content (deletion must really remove it), keep a tombstone for ordering.
        self._drop_body(doc_id, cur["body_ref"])
        self.db.execute("UPDATE documents SET deleted=1, title=NULL, metadata=NULL, participants='[]', "
                        "content_hash=NULL, body_ref=NULL, text_len=0, source_ts=?, updated_at=?, last_event_id=? "
                        "WHERE doc_id=?", (ts, t, eid, doc_id))
        self._enqueue(doc_id, "delete", t)
        return "deleted"

    def dead_letter(self, event, error, raw_path=None, cursor=None):
        t = now()
        self._begin()
        try:
            self.db.execute("INSERT OR REPLACE INTO dead_letters VALUES (?,?,?,?,?,?,NULL)",
                            (event.get("event_id"), event.get("division"), event.get("source"), error, raw_path, t))
            self._set_cursor(cursor, t)
            self._commit()
        except BaseException:
            self._rollback()
            raise

    # ------------------------------------------------------------------ bulk seed
    def bulk_seed(self, docs, *, normalizer_version, source_ts_of, batch=5000):
        """Load already-normalized docs (the Parquet seed). Existing doc_ids are left alone (idempotent re-run).
        No outbox jobs: the indexer backfills from reconcile(), which compares documents with index_state."""
        cols = ROW_COLS + ["content_hash", "acl_hash", "source_ts", "normalizer_version", "version", "deleted",
                           "origin", "created_at", "updated_at", "text_len", "body_ref", "metadata"]
        sql = f"INSERT OR IGNORE INTO documents({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        t, n, buf = now(), 0, []

        def flush():
            self._begin()
            try:
                for d, row in buf:
                    if self.db.execute(sql, row).rowcount:  # only new docs get a body
                        ref, _ = self._store_body(d["doc_id"], d["text"], None)
                        if ref:
                            self.db.execute("UPDATE documents SET body_ref=? WHERE doc_id=?", (ref, d["doc_id"]))
                self._commit()
            except BaseException:
                self._rollback()
                raise
            buf.clear()

        for d in docs:
            buf.append((d, _row_values(d) + [content_hash(d), acl_hash(d), source_ts_of(d), normalizer_version, 1, 0,
                                             "seed", t, t, len(d["text"]), None, d.get("metadata")]))
            n += 1
            if len(buf) >= batch:
                flush()
        if buf:
            flush()
        return n

    # ------------------------------------------------------------------ reads
    def get(self, doc_id, with_text=True):
        r = self.db.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        for c in LIST_COLS:
            d[c] = json.loads(d[c] or "[]")
        if with_text:
            d["text"] = self.text_of(doc_id)
        return d

    def access_of(self, doc_ids):
        """Current ACL + deleted flag, for the query-time re-check of retrieved chunks."""
        out = {}
        for i in range(0, len(doc_ids), 500):
            part = list(doc_ids[i:i + 500])
            for r in self.db.execute(f"SELECT doc_id, division, visibility, departments, participants, deleted "
                                     f"FROM documents WHERE doc_id IN ({','.join('?' * len(part))})", part):
                out[r["doc_id"]] = {"division": r["division"], "visibility": r["visibility"],
                                    "departments": json.loads(r["departments"]),
                                    "participants": json.loads(r["participants"]), "deleted": bool(r["deleted"])}
        return out

    def cursor(self, name):
        r = self.db.execute("SELECT position FROM sync_cursors WHERE name=?", (name,)).fetchone()
        return r["position"] if r else None

    def reset_cursor(self, name):
        self.db.execute("DELETE FROM sync_cursors WHERE name=?", (name,))

    def set_meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))

    def get_meta(self, key, default=None):
        r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(r["value"]) if r else default

    def counts(self):
        q = lambda s: self.db.execute(s).fetchone()[0]  # noqa: E731
        return {
            "documents": q("SELECT count(*) FROM documents WHERE deleted=0"),
            "tombstones": q("SELECT count(*) FROM documents WHERE deleted=1"),
            "blob_bodies": q("SELECT count(*) FROM documents WHERE body_ref IS NOT NULL"),
            "processed_events": q("SELECT count(*) FROM processed_events"),
            "outbox_pending": q("SELECT count(*) FROM index_outbox WHERE done_at IS NULL"),
            "dead_letters": q("SELECT count(*) FROM dead_letters WHERE retried_at IS NULL"),
        }

    # ------------------------------------------------------------------ indexer side (used by the indexer, next step)
    def claim_jobs(self, limit=100):
        """Pending outbox jobs, security-relevant first. Jobs are hints: the indexer reads current doc state."""
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM index_outbox WHERE done_at IS NULL ORDER BY priority, seq LIMIT ?", (limit,))]

    def complete_jobs(self, seqs):
        t = now()
        self.db.executemany("UPDATE index_outbox SET done_at=? WHERE seq=?", [(t, s) for s in seqs])

    def fail_job(self, seq, error):
        self.db.execute("UPDATE index_outbox SET attempts=attempts+1, last_error=? WHERE seq=?", (error, seq))

    def index_state_of(self, doc_ids):
        out = {}
        for i in range(0, len(doc_ids), 500):
            part = list(doc_ids[i:i + 500])
            for r in self.db.execute(f"SELECT * FROM index_state WHERE doc_id IN ({','.join('?' * len(part))})", part):
                out[r["doc_id"]] = dict(r)
        return out

    def apply_index_batch(self, *, indexed=(), acl_updated=(), removed=(), job_seqs=(), embed_model, chunker_version):
        """Record what the indexer just wrote to the vector index, in ONE transaction.

        indexed:     [(doc_id, version, acl_hash, [(chunk_id, chunk_no, start, end, chunk_hash, fts_text), ...])]
        acl_updated: [(doc_id, acl_hash)]        vector rows re-tagged, chunks unchanged
        removed:     [doc_id]                    deleted docs: chunk map, keyword index and state dropped
        The vector index is written BEFORE this commit: a crash in between leaves index_state behind, so the
        doc is simply redone (all writes are replace-by-doc, i.e. idempotent).
        """
        t = now()
        self._begin()
        try:
            for doc_id in [d[0] for d in indexed] + list(removed):
                old = [r[0] for r in self.db.execute("SELECT chunk_rowid FROM chunks WHERE doc_id=?", (doc_id,))]
                if old:
                    self.db.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(r,) for r in old])
                    self.db.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            for doc_id, version, acl, chunks in indexed:
                for chunk_id, no, s, e, h, fts_text in chunks:
                    cur = self.db.execute("INSERT INTO chunks(chunk_id, doc_id, doc_version, chunk_no, char_start, "
                                          "char_end, chunk_hash, chunker_version) VALUES (?,?,?,?,?,?,?,?)",
                                          (chunk_id, doc_id, version, no, s, e, h, chunker_version))
                    self.db.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?,?)", (cur.lastrowid, fts_text))
                self.db.execute("INSERT OR REPLACE INTO index_state VALUES (?,?,?,?,?,?,?)",
                                (doc_id, version, acl, len(chunks), embed_model, chunker_version, t))
            for doc_id, acl in acl_updated:
                self.db.execute("UPDATE index_state SET indexed_acl_hash=?, indexed_at=? WHERE doc_id=?", (acl, t, doc_id))
            for doc_id in removed:
                self.db.execute("DELETE FROM index_state WHERE doc_id=?", (doc_id,))
            if job_seqs:
                self.db.executemany("UPDATE index_outbox SET done_at=? WHERE seq=? AND done_at IS NULL",
                                    [(t, s) for s in job_seqs])
            self._commit()
        except BaseException:
            self._rollback()
            raise

    def mark_indexed(self, doc_id, version, acl, chunk_count, embed_model, chunker_version):
        self.db.execute("INSERT OR REPLACE INTO index_state VALUES (?,?,?,?,?,?,?)",
                        (doc_id, version, acl, chunk_count, embed_model, chunker_version, now()))

    def unmark_indexed(self, doc_id):
        self.db.execute("DELETE FROM index_state WHERE doc_id=?", (doc_id,))

    def reconcile(self, where="1=1", params=(), limit=None):
        """Doc ids whose index state differs from the truth: (doc_id, action)."""
        sql = f"""
            SELECT d.doc_id, CASE
                WHEN d.deleted = 1 THEN 'delete'
                WHEN s.doc_id IS NULL OR s.indexed_version != d.version THEN 'index'
                ELSE 'acl' END AS action
            FROM documents d LEFT JOIN index_state s ON s.doc_id = d.doc_id
            WHERE ({where}) AND (
                (d.deleted = 1 AND s.doc_id IS NOT NULL) OR
                (d.deleted = 0 AND (s.doc_id IS NULL OR s.indexed_version != d.version
                                    OR s.indexed_acl_hash != d.acl_hash)))
            {'LIMIT ' + str(int(limit)) if limit else ''}"""
        return [(r[0], r[1]) for r in self.db.execute(sql, params)]
