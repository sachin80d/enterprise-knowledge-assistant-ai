"""Indexer: brings the search index in line with the document store, one batch of docs at a time.

Work comes from two places (see INFO.md N18/N19):
  * index_outbox jobs  - written by the Ingestor in the same transaction as each change (security jobs first)
  * reconcile()        - docs not indexed / indexed at an old version or ACL (seed backfill, safety net)
Jobs are only hints: for every doc the indexer reads the CURRENT state from SQLite and decides:

  doc missing / deleted                      -> remove its vectors, chunks, keyword rows, index_state
  indexed at this version+model+chunker      -> ACL differs? re-tag vector rows (no re-embedding) : nothing
  otherwise                                  -> chunk, reuse vectors whose chunk_hash is unchanged, embed the
                                                rest, replace the doc's rows everywhere

Write order per batch: LanceDB first, then ONE SQLite transaction (chunks, chunks_fts, index_state, jobs done).
A crash between the two leaves index_state stale, so the batch is simply redone; every write is
replace-by-doc, i.e. idempotent.
"""
import time
from collections import Counter

from company_ai.index.chunking import CHUNKER_VERSION, chunk_document


class Indexer:
    def __init__(self, store, vindex, embedder):
        self.store, self.vindex, self.embedder = store, vindex, embedder
        self.stats = Counter()

    def _current(self, st, d):
        return (st and st["indexed_version"] == d["version"] and st["embed_model"] == self.embedder.name
                and st["chunker_version"] == CHUNKER_VERSION)

    def index_docs(self, doc_ids, job_seqs=()):
        doc_ids = list(dict.fromkeys(doc_ids))
        state = self.store.index_state_of(doc_ids)
        removed, acl_only, to_index, docs = [], [], [], {}
        for doc_id in doc_ids:
            d = self.store.get(doc_id)
            if d is None or d["deleted"]:
                removed.append(doc_id)
            elif self._current(state.get(doc_id), d):
                if state[doc_id]["indexed_acl_hash"] != d["acl_hash"]:
                    acl_only.append(doc_id)
                    docs[doc_id] = d
                else:
                    self.stats["already_current"] += 1
            else:
                to_index.append(doc_id)
                docs[doc_id] = d

        # ---- chunk + embed (reusing vectors of unchanged chunks)
        chunked = {doc_id: chunk_document(docs[doc_id], docs[doc_id]["text"]) for doc_id in to_index}
        reuse = self.vindex.vectors_for(to_index) if to_index else {}
        need = {}
        for chunks in chunked.values():
            for c in chunks:
                if c.chunk_hash not in reuse:
                    need.setdefault(c.chunk_hash, c.embed_text)
        if need:
            hashes = list(need)
            vecs = self.embedder.embed_documents([need[h] for h in hashes])
            reuse.update(zip(hashes, vecs))
        n_chunks = sum(len(v) for v in chunked.values())
        self.stats["embedded"] += len(need)
        self.stats["reused"] += n_chunks - len(need)

        # ---- vector rows
        rows = []
        for doc_id, chunks in chunked.items():
            d = docs[doc_id]
            for c in chunks:
                rows.append(self._row(d, c.chunk_no, c.chunk_hash, reuse[c.chunk_hash]))
        for r in self.vindex.rows_for(acl_only):
            d = docs[r["doc_id"]]
            rows.append(self._row(d, r["chunk_no"], r["chunk_hash"], r["vector"], version=r["doc_version"]))
        self.vindex.replace(to_index + acl_only + removed, rows)

        # ---- SQLite bookkeeping, one transaction
        indexed = []
        for doc_id, chunks in chunked.items():
            d = docs[doc_id]
            indexed.append((doc_id, d["version"], d["acl_hash"],
                            [(f"{doc_id}#{c.chunk_no}", c.chunk_no, c.char_start, c.char_end, c.chunk_hash,
                              c.embed_text) for c in chunks]))
        self.store.apply_index_batch(indexed=indexed, acl_updated=[(i, docs[i]["acl_hash"]) for i in acl_only],
                                     removed=removed, job_seqs=job_seqs, embed_model=self.embedder.name,
                                     chunker_version=CHUNKER_VERSION)
        self.stats.update(indexed_docs=len(to_index), acl_retagged=len(acl_only), removed=len(removed),
                          chunks=n_chunks)
        return len(doc_ids)

    @staticmethod
    def _row(d, chunk_no, chunk_hash, vector, version=None):
        return {"chunk_id": f"{d['doc_id']}#{chunk_no}", "doc_id": d["doc_id"],
                "doc_version": d["version"] if version is None else version, "chunk_no": chunk_no,
                "chunk_hash": chunk_hash, "division": d["division"], "source_type": d["source_type"],
                "category": d["category"], "date": d["date"], "visibility": d["visibility"],
                "departments": d["departments"], "participants": d["participants"], "vector": vector}

    # ------------------------------------------------------------------ drivers
    def drain_outbox(self, batch_docs=64, max_docs=None, progress=None):
        """Process pending jobs (security-relevant first) until the outbox is empty."""
        done = 0
        while max_docs is None or done < max_docs:
            jobs = self.store.claim_jobs(limit=batch_docs * 4)
            if not jobs:
                break
            by_doc = {}
            for j in jobs:
                by_doc.setdefault(j["doc_id"], []).append(j["seq"])
            doc_ids = list(by_doc)[:batch_docs]
            self.index_docs(doc_ids, job_seqs=[s for d in doc_ids for s in by_doc[d]])
            done += len(doc_ids)
            if progress:
                progress("outbox", done)
        return done

    def backfill(self, where="1=1", params=(), batch_docs=64, max_docs=None, progress=None, optimize_every=200):
        """Index every doc that reconcile() reports as missing / outdated (e.g. the seed)."""
        work = [doc_id for doc_id, _ in self.store.reconcile(where, params, limit=max_docs)]
        for n, i in enumerate(range(0, len(work), batch_docs), start=1):
            self.index_docs(work[i:i + batch_docs])
            if progress:
                progress("backfill", min(i + batch_docs, len(work)), len(work))
            if n % optimize_every == 0:
                self.vindex.optimize()
        return len(work)


class OptimizeSchedule:
    """Watch mode (K28): run VectorIndex.optimize() at most every `every_s` seconds, and only after writes.

    optimize() merges the small files each outbox batch writes, drops old versions, and adds new rows to an
    existing vector index (no retraining). Rows written since the last optimize are already searchable;
    until then they are scanned exactly, so search stays correct and only gets slower as they pile up.
    """

    def __init__(self, vindex, every_s=600.0, clock=time.monotonic):
        self.vindex, self.every_s, self.clock = vindex, every_s, clock
        self.last, self.pending = clock(), 0

    def written(self, n_docs):
        self.pending += n_docs

    def tick(self):
        """Optimize if docs were written and the interval has passed. Returns True if it ran."""
        if not self.pending or self.clock() - self.last < self.every_s:
            return False
        self.vindex.optimize()
        self.last, self.pending = self.clock(), 0
        return True


class Progress:
    def __init__(self, indexer, every=10.0):
        self.ix, self.every, self.t0, self.last = indexer, every, time.time(), 0

    def __call__(self, phase, done, total=None):
        t = time.time()
        if t - self.last < self.every and done != total:
            return
        self.last = t
        s = self.ix.stats
        rate = s["embedded"] / max(t - self.t0, 1e-9)
        eta = ""
        if total:
            docs_rate = done / max(t - self.t0, 1e-9)
            eta = f"  ETA {(total - done) / max(docs_rate, 1e-9) / 60:.0f} min"
        print(f"   [{phase}] {done:,}{'/' + format(total, ',') if total else ''} docs  chunks={s['chunks']:,} "
              f"embedded={s['embedded']:,} reused={s['reused']:,} ({rate:.1f} emb/s){eta}", flush=True)
