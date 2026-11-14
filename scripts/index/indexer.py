"""Indexer worker: drain the index_outbox (security jobs first), then backfill the scope via reconcile().

Scope 'subset' (the first milestone) = every Inazuma and Apex doc + every Redwood doc expected by an eval
question + a deterministic sample of seeded Redwood docs (50,000 by default). Feed docs arrive through the
outbox regardless of scope. Scope 'all' = everything.

Usage (from the project root):
  python -I scripts/index/indexer.py data --estimate                 # chunks / ETA for the remaining work, no embedding
  python -I scripts/index/indexer.py data                            # outbox, then backfill the subset
  python -I scripts/index/indexer.py data --max-docs 200             # small smoke run
  python -I scripts/index/indexer.py data --scope all
  python -I scripts/index/indexer.py data --watch 5                  # keep running: poll the outbox every 5 s
                                                                     # (optimizes every --optimize-every s after writes)
  COMPANY_AI_OLLAMA=http://127.0.0.1:11435 python -I scripts/index/indexer.py data   # use another Ollama
"""
import argparse
import os
import sys
import time

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from company_ai.index.chunking import CHUNKER_VERSION, spans  # noqa: E402
from company_ai.index.embedding import OllamaEmbedder  # noqa: E402
from company_ai.index.indexer import Indexer, OptimizeSchedule, Progress  # noqa: E402
from company_ai.storage.store import DocStore, now  # noqa: E402
from company_ai.index.vector_index import VectorIndex  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--scope", choices=["subset", "all"], default="subset")
ap.add_argument("--redwood-sample", type=int, default=50_000)
ap.add_argument("--max-docs", type=int, default=None)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--watch", type=float, default=0, help="keep polling the outbox every N seconds")
ap.add_argument("--optimize-every", type=float, default=600,
                help="watch mode: optimize the vector store at most this often (s), only after writes (K28)")
ap.add_argument("--estimate", action="store_true")
ap.add_argument("--no-outbox", action="store_true")
ap.add_argument("--no-backfill", action="store_true")
args = ap.parse_args()

DATA = os.path.abspath(args.data)
store = DocStore(f"{DATA}/company.db")
emb = OllamaEmbedder()


def build_subset_scope():
    have = store.get_meta("index_scope")
    want = {"kind": "subset", "redwood_sample": args.redwood_sample}
    if have and {k: have.get(k) for k in want} == want:
        return
    q = pq.read_table(f"{DATA}/unified/questions.parquet", columns=["expected_doc_ids"]).column(0).to_pylist()
    eval_ids = sorted({i for ids in q for i in ids})
    db = store.db
    db.execute("BEGIN IMMEDIATE")
    db.execute("CREATE TABLE IF NOT EXISTS index_scope (doc_id TEXT PRIMARY KEY)")
    db.execute("DELETE FROM index_scope")
    db.execute("INSERT INTO index_scope SELECT doc_id FROM documents WHERE division IN ('inazuma', 'apex')")
    db.executemany("INSERT OR IGNORE INTO index_scope VALUES (?)", [(i,) for i in eval_ids])
    # dsid_ ids are random UUIDs, so ordering by id is a deterministic random sample
    db.execute("INSERT OR IGNORE INTO index_scope SELECT doc_id FROM documents WHERE division='redwood' "
               "AND origin='seed' AND deleted=0 ORDER BY doc_id LIMIT ?", (args.redwood_sample,))
    db.execute("COMMIT")
    n = db.execute("SELECT count(*) FROM index_scope").fetchone()[0]
    store.set_meta("index_scope", want | {"eval_docs": len(eval_ids), "docs": n, "built_at": now()})
    print(f"subset scope: {n:,} docs ({len(eval_ids)} eval-expected docs included)")


if args.scope == "subset":
    build_subset_scope()
    where = "d.doc_id IN (SELECT doc_id FROM index_scope)"
else:
    where = "1=1"

if args.estimate:
    pending = {r[0] for r in store.db.execute("SELECT DISTINCT doc_id FROM index_outbox WHERE done_at IS NULL")}
    work = pending | {d for d, _ in store.reconcile(where)}
    n_chunks, t0 = 0, time.time()
    for doc_id in work:
        d = store.get(doc_id, with_text=False)
        if d and not d["deleted"]:
            n_chunks += len(spans(store.text_of(doc_id), d["source_type"]))
    print(f"remaining: {len(work):,} docs ({len(pending):,} from the outbox) -> ~{n_chunks:,} chunks "
          f"(counted in {time.time() - t0:.0f}s)")
    for rate in (3.7, 50, 200):
        print(f"   at {rate:>5} chunks/s: {n_chunks / rate / 3600:6.1f} h")
    sys.exit(0)

vx = VectorIndex(f"{DATA}/index", emb.name, emb.dims, CHUNKER_VERSION)
ix = Indexer(store, vx, emb)
prog = Progress(ix)
opt = OptimizeSchedule(vx, args.optimize_every)
print(f"index table: {vx.name}  rows: {vx.count():,}  embedder: {emb.name} @ {emb.url}")
t0 = time.time()
try:
    while True:
        left = args.max_docs
        if not args.no_outbox:
            done = ix.drain_outbox(batch_docs=args.batch, max_docs=left, progress=prog)
            opt.written(done)
            left = None if left is None else max(left - done, 0)
        if not args.no_backfill and not args.watch and (left is None or left > 0):
            ix.backfill(where, batch_docs=args.batch, max_docs=left, progress=prog)
        if not args.watch:
            break
        if opt.tick():
            print(f"optimized the vector store  rows: {vx.count():,}", flush=True)
        time.sleep(args.watch)
except KeyboardInterrupt:  # stopping a --watch run: still fold in what it wrote
    print("stopping")
vx.optimize()
print(f"done in {(time.time() - t0) / 60:.1f} min  stats: {dict(ix.stats)}")
print(f"index rows: {vx.count():,}   store: {store.counts()}   still to reconcile: {len(store.reconcile(where))}")
