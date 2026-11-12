"""One-off migration to normalizer v4 (E14): Inazuma ids from record keys instead of file positions.

For every Inazuma record whose id changes (posts, GitHub, clients, customers, products; 3,562 docs):
  * company.db: through the normal store path, so the outbox drives the index:
      upsert the CURRENT stored doc (edits/ACL changes from the feed kept) under the new id,
      then delete the old id (tombstone + 'delete' job: vectors, chunks and keyword rows go away)
  * source_ref of every Inazuma JSON doc rewritten to the key form (metadata only, no re-index)
  * index_scope, the feed (events.jsonl + manifest.json) and the Parquet seed file remapped, so a fresh
    seed + replay still verifies
Idempotent: re-running skips pairs already migrated. The old->new map is written to data/id_map_v4.json.

Usage (project root): python -I scripts/ingest/migrate_ids_v4.py data [--dry-run]
"""
import argparse
import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from company_ai.ingest.normalize import NORMALIZER_VERSION, Context, normalize  # noqa: E402
from company_ai.ingest.sources import inazuma_records  # noqa: E402
from company_ai.core.documents import DOC_COLS  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402

assert NORMALIZER_VERSION == "4"
OLD_ID = {"social_post": "inz-post-{}", "github": "inz-github-{}", "client": "inz-client-{}",
          "customer": "inz-customer-{}", "product": "inz-product-{}", "sale": "inz-sale-{}",
          "support_chat": "inz-support_chat-{}", "product_review": "inz-product_review-{}"}

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
DATA = os.path.abspath(args.data)


def atomic_write(path, write):
    tmp = path + ".tmp"
    write(tmp)
    os.replace(tmp, path)


# ---- 1. the map, from the v4 normalizer (first occurrence wins, as in the seed: K8)
ctx = Context(f"{DATA}/raw")
id_map, new_ref, seen = {}, {}, set()
for div, src, payload in inazuma_records(ctx):
    d = normalize(ctx, div, src, payload)
    if d is None or not (d.get("text") or "").strip() or d["doc_id"] in seen:
        continue
    seen.add(d["doc_id"])
    if "record" in payload:
        new_ref[d["doc_id"]] = d["source_ref"]
        old = OLD_ID[src].format(payload["index"]) if src in OLD_ID else d["doc_id"]
        if old != d["doc_id"]:
            id_map[old] = d["doc_id"]
assert len(set(id_map.values())) == len(id_map)
print(f"ids changing: {len(id_map):,}   source_refs to rewrite: {len(new_ref):,}")
if args.dry_run:
    sys.exit(0)
atomic_write(f"{DATA}/id_map_v4.json", lambda p: json.dump(id_map, open(p, "w"), indent=0))

# ---- 2. company.db, through the store
store = DocStore(f"{DATA}/company.db")
moved = skipped = tomb = 0
for old, new in id_map.items():
    cur = store.get(old)
    if cur is None or store.get(new, with_text=False) is not None:
        skipped += 1
        continue
    ts = cur["source_ts"]
    if cur["deleted"]:  # deleted in the feed: carry the tombstone over
        store.apply_event({"event_id": f"migrate-v4:{new}", "op": "delete", "doc_id": new, "source_ts": ts,
                           "division": "inazuma", "source": cur["source_type"]}, None, normalizer_version="4")
        tomb += 1
        continue
    doc = {c: cur[c] for c in DOC_COLS} | {"doc_id": new, "source_ref": new_ref.get(new, cur["source_ref"])}
    store.apply_event({"event_id": f"migrate-v4:{new}", "op": "upsert", "source_ts": ts}, doc,
                      normalizer_version="4")
    store.db.execute("UPDATE documents SET origin=?, created_at=? WHERE doc_id=?",
                     (cur["origin"], cur["created_at"], new))
    store.apply_event({"event_id": f"migrate-v4-delete:{old}", "op": "delete", "doc_id": old, "source_ts": ts,
                       "division": "inazuma", "source": cur["source_type"]}, None, normalizer_version="4")
    moved += 1
print(f"db: moved {moved:,}, tombstones carried {tomb}, skipped (absent / already done) {skipped:,}")

db = store.db
db.execute("BEGIN IMMEDIATE")
n_ref = db.executemany("UPDATE documents SET source_ref=? WHERE doc_id=? AND deleted=0 AND source_ref IS NOT ?",
                       [(r, i, r) for i, r in new_ref.items()]).rowcount
if db.execute("SELECT 1 FROM sqlite_master WHERE name='index_scope'").fetchone():
    db.executemany("UPDATE OR IGNORE index_scope SET doc_id=? WHERE doc_id=?", [(n, o) for o, n in id_map.items()])
db.execute("COMMIT")
print(f"db: source_ref rewritten on {n_ref:,} docs; index_scope remapped")

# ---- 3. feed: events.jsonl + manifest.json
feed = f"{DATA}/feed"
events = [json.loads(line) for line in open(f"{feed}/events.jsonl")]
n_ev = 0
for e in events:
    if e.get("doc_id") in id_map:
        e["doc_id"] = id_map[e["doc_id"]]
        n_ev += 1
atomic_write(f"{feed}/events.jsonl", lambda p: open(p, "w").writelines(json.dumps(e) + "\n" for e in events))
man = json.load(open(f"{feed}/manifest.json"))
n_man = sum(k in id_map for k in man["expected"])
man["expected"] = {id_map.get(k, k): v for k, v in man["expected"].items()}
atomic_write(f"{feed}/manifest.json", lambda p: json.dump(man, open(p, "w")))
print(f"feed: {n_ev} event doc_ids and {n_man} manifest keys remapped")

# ---- 4. Parquet seed file (content is identical under v4: checked by the parity run)
path = f"{DATA}/unified/documents.parquet"
t = pq.read_table(path)
ids = t.column("doc_id").to_pylist()
refs = t.column("source_ref").to_pylist()
t = t.set_column(t.schema.get_field_index("doc_id"), "doc_id", pa.array([id_map.get(i, i) for i in ids]))
t = t.set_column(t.schema.get_field_index("source_ref"), "source_ref",
                 pa.array([new_ref.get(id_map.get(i, i), r) for i, r in zip(ids, refs)]))
atomic_write(path, lambda p: pq.write_table(t, p))
print(f"parquet: {sum(i in id_map for i in ids):,} doc_ids remapped")

store.set_meta("id_migration_v4", {"ids_changed": len(id_map), "moved": moved, "tombstones": tomb,
                                   "source_refs": n_ref, "feed_events": n_ev})
print("done. The indexer picks up the jobs from the outbox (delete jobs first).")
