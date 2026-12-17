---
title: "4. Ingestion and the source of truth"
nav_order: 5
---

# Chapter 4. Ingestion and the source of truth

Ingestion turns at-least-once, possibly out-of-order connector events into an exactly-once effect on one database, and hands index work to a transactional outbox instead of writing to two stores. Replaying the 23,716-event live feed twice produced 0 mismatches against an independently computed expected state, and the second replay changed nothing.

## 4.1 The event

Every change arrives as one event. The fields that make exactly-once possible are the event id (stable across redeliveries) and the source timestamp (when it changed at the source, the ordering key):

```json
{ "event_id":  "slack:T123:1710501234.000200",
  "op":        "upsert",
  "division":  "redwood", "source": "slack",
  "doc_id":    "dsid_...",
  "source_ts": "2030-10-21T09:00:00Z",
  "payload":   { "path": "slack/...json", "record": { } } }
```

Access changes arrive as upserts of the new record; deletes carry only the id. The payload is the raw source record, so the bulk seed and the live feed run through the same normalisers.

## 4.2 The path of one event

1. **Validate.** Bad ids, unknown operations and unsafe paths go to a dead-letter table; the stream continues.
2. **Land.** The raw event is written to `data/raw_events/` (temp file, fsync, atomic rename). A normaliser bug is fixed by replaying these files, never by re-fetching from the source.
3. **Normalise.** One function per source maps the raw record to the unified document model: id, division, source type, category, title, text, date, author, the four access fields, and `source_ref`, a pointer back to the original record for citations.
4. **Apply in one transaction.** `BEGIN IMMEDIATE` takes the write lock before reading the current state, then decides the outcome, writes the row, the body and the outbox job, marks the event processed and advances the connector cursor. Either all of that commits or none of it does.

![One transaction writes the document and its index job together, or nothing](assets/fig-04.svg)

Everything after normalising happens inside one transaction, so a crash leaves either the whole change or none of it; the indexer never sees a half-applied event.

```python
def apply_event(self, event, doc, *, normalizer_version=None, reprocess=False, cursor=None):
    self._begin()                                   # BEGIN IMMEDIATE
    try:
        if not reprocess and self.seen(event["event_id"]):
            outcome = "duplicate_event"
        else:
            cur = self.db.execute("SELECT version, source_ts, deleted, content_hash, acl_hash, ... "
                                  "FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
            outcome = (self._upsert(cur, doc, ts, eid, nv, t) if op == "upsert"
                       else self._delete(cur, event, doc_id, ts, eid, t))
            self.db.execute("INSERT OR REPLACE INTO processed_events VALUES (?,?,?,?,?)", ...)
        self._set_cursor(cursor, t)                 # cursor moves in the same transaction
        self._commit()
    except BaseException:
        self._rollback()
        raise
    return outcome
```

## 4.3 Two hashes decide what work follows

The store keeps two hashes per document. `content_hash` covers only what the index is built from (title, text, category, date, author, source type); `acl_hash` covers division, visibility, departments and participants. Comparing them tells the ingestor exactly what changed:

```python
content_changed = content_hash(doc) != cur["content_hash"]
acl_changed = acl_hash(doc) != cur["acl_hash"]
...
if acl_changed and not cur["deleted"]:
    self._enqueue(doc_id, "acl", t)    # priority 0: tighten access before re-embedding finishes
if cur["deleted"] or content_changed:
    self._enqueue(doc_id, "index", t)
```

Source metadata is deliberately left out of the content hash: raw fields such as `confidentiality` change together with access, and including them would re-embed documents whose text never changed.

| Situation | Outcome | Work queued |
| --- | --- | --- |
| New document | inserted | index |
| Event id already processed | duplicate\_event | none |
| Older `source_ts` than stored | stale | none |
| Nothing index-relevant changed | unchanged or meta\_updated | none |
| Text changed | updated (version + 1) | index |
| Only access changed | acl\_updated | acl, priority 0, no re-embedding |
| Delete | deleted: body and chunks purged, tombstone kept | delete, priority 0 |
| Delete of an unknown document | tombstone created, so a late older upsert cannot create it | none |
| Newer upsert onto a tombstone | restored (version + 1) | index |
| Validation or normaliser error | failed, to dead letters | none |

## 4.4 The transactional outbox

The classic failure in RAG ingestion is the dual write: update the database, then update the vector store, and crash in between. Here the ingestor never touches the vector store. It writes an index job to an `index_outbox` table in the same transaction as the document, and the indexer drains that table. Jobs are hints, not instructions: the indexer reads the document's current state when it runs, so twenty edits in a minute collapse into one re-index, and access and delete jobs (priority 0) are claimed before content jobs.

**Race conditions and how they are handled.** The outbox jobs are thin (trigger-only) events: a job says only that a document changed, never what it now contains. That choice, plus a few standard techniques, covers the race conditions an asynchronous indexer faces:

| Problem | Solution | What we do |
| --- | --- | --- |
| Stale read | Thin events (vs Fat events that also carry details of what needs to be changed) Read details from the source of truth. | the indexer ignores the job's details and reads the current document from SQLite |
| Out-of-order processing | Versioning | whatever version is current gets indexed, so arrival order doesn't matter. old event version from what the document table has is ignored since the recent versioned event is queued already waiting to be processed next. |
| Out-of-order processing | Per-key ordering | there is only one indexer so not an issue yet. |
| Lost update | Optimistic concurrency control | Not needed yet: one indexer cannot overwrite newer work. Needed once two or more indexers run |
| Duplicate delivery | Idempotent consumer | Transaction auto fails with duplicate event-key error. |
| Eventual consistency lag | Reconciliation | unecessary in our case but in any case a `reconcile()` finds documents whose indexed copy is older than the stored one. The reconcile() happens everytime the indexer restarts (as if starting from a last crash). |
| Stale permissions in the index | Read-time authorization | every search re-checks access against SQLite (Chapter 5) |

## 4.5 Identity and storage details

- **Stable identity from the source's own key.** Redwood keeps its `dsid_` ids, Apex `apex-{id}`, Inazuma `inz-{source}-{key}`. One weakness found: 31,582 Inazuma records have no explicit key so the normaliser version 4 either sourced source keys from some unique attribute of the source documents, or took a hash of identifying fields where a source has none.
- **Bodies apart from rows.** The `documents` table row is slim (identity, access, hashes, version, `source_ref`); the text lives in `document_body` table, or in a content-addressed file when over 1 MB.
- **Deletes really delete.** A delete purges the body and the chunk map in the same transaction and keeps only a tombstone just to handle out of order events; a priority-0 job removes vectors and keyword rows. Tombstones can still be purged after a safe window, for example 7 days, once no late event could still arrive.

## 4.6 Measured

| Run | Result |
| --- | --- |
| Bulk seed of 563,426 documents | about 90 s; writes rows and bodies, no outbox jobs (the indexer backfills via `reconcile()`) |
| Live feed of 23,716 events (inserts, edits, stale, access changes, deletes, restores, duplicates, poison) | every outcome count as expected; 0 mismatches in content, access and deleted state |
| Crash test: stopped at event 5,000, resumed | resumed exactly at 5,001 |
| Second full replay | 23,711 duplicates + 5 dead letters, no changes |
| Throughput | about 100 events/s, bounded by one fsync and one commit per event |

**Trade-off.** One commit per event is slow for bulk loads but makes every event independently recoverable; the bulk seed uses its own batched loader instead. At larger scale the per-event fsync would be batched per connector page.
