"""Hybrid retrieval: vector (LanceDB) + keyword (SQLite FTS5) -> reciprocal-rank fusion -> ACL re-check -> text
-> optional cross-encoder rerank of the top hits (D49, rerank.py).

    Retriever(store, vindex, embedder).search("how do I rotate GPU node certs?", "aisha.patel@...", k=8)

Both legs filter by the user's access INSIDE the search. The fused candidates are then re-checked against
the CURRENT ACL and deleted flag in SQLite (D15), which closes the window where the vector index still
carries an old ACL copy. Chunk text is read from the body by offsets; it is not stored in the index.

K12: between an edit's commit and its re-index, the chunk offsets belong to the OLD version while the body is
already the NEW one. On a version mismatch the current body is re-chunked on the fly (milliseconds) and the
chunk with the same chunk_hash is used (its text is unchanged, only its position may have moved); if no such
chunk exists the content the hit matched is gone, so the hit is dropped.
"""
import re
import time

from company_ai.index.chunking import chunk_document, header
from company_ai.core.access import can_read, lance_filter, sql_filter, user_from_email
from company_ai.index.vector_index import in_list, quote

RRF_K = 60
TOKEN = re.compile(r"[\w][\w\-./]*", re.UNICODE)


def fts_query(text):
    """Free text -> safe FTS5 query: each token quoted (hyphenated IDs become phrases), OR-ed together."""
    toks = [t.strip(".-/") for t in TOKEN.findall(text)]
    toks = list(dict.fromkeys(t for t in toks if len(t) > 1))
    return " OR ".join('"' + t.replace('"', '') + '"' for t in toks)


def lance_window(window):
    if not window:
        return None
    return f"date >= {quote(window[0])} AND date < {quote(window[1])}"


def _by_division(sources):
    out = {}
    for div, st in sources:
        out.setdefault(div, []).append(st)
    return out


def lance_sources(sources):
    """[(division, source_type), ...] -> LanceDB filter; None = all sources."""
    if not sources:
        return None
    return " OR ".join(f"(division = {quote(d)} AND {in_list('source_type', ts)})" for d, ts in _by_division(sources).items())


def sql_sources(sources):
    if not sources:
        return "", []
    parts, params = [], []
    for d, ts in _by_division(sources).items():
        parts.append(f"(d.division = ? AND d.source_type IN ({','.join('?' * len(ts))}))")
        params += [d] + ts
    return " AND (" + " OR ".join(parts) + ")", params


class Retriever:
    def __init__(self, store, vindex, embedder, reranker=None, rerank_depth=10):
        """reranker: None = hybrid order only; else re-scores the top rerank_depth fused hits (D49)."""
        self.store, self.vindex, self.embedder = store, vindex, embedder
        self.reranker, self.rerank_depth = reranker, rerank_depth

    def vector_hits(self, query, user, k, timings=None, window=None, sources=None):
        t0 = time.perf_counter()
        vec = self.embedder.embed_query(query)
        t1 = time.perf_counter()
        where = " AND ".join(f"({w})" for w in (lance_filter(user), lance_window(window), lance_sources(sources)) if w) or None
        hits = [h["chunk_id"] for h in self.vindex.search(vec, k, where)]
        if timings is not None:
            timings["embed_ms"] = (t1 - t0) * 1000
            timings["vector_ms"] = (time.perf_counter() - t1) * 1000
        return hits

    def keyword_hits(self, query, user, k, window=None, sources=None):
        q = fts_query(query)
        if not q:
            return []
        acl_sql, params = sql_filter(user)
        if window:
            acl_sql += " AND d.date >= ? AND d.date < ?"
            params = params + [window[0], window[1]]
        src_sql, src_params = sql_sources(sources)
        acl_sql, params = acl_sql + src_sql, params + src_params
        # CROSS JOIN pins the join order: FTS match first, then chunks and documents by key. With a plain JOIN and a
        # source filter, SQLite started from documents and re-ran the MATCH per chunk (260 s vs 0.36 s, K29,
        # 2026-11-14); same rows either way.
        rows = self.store.db.execute(
            f"SELECT c.chunk_id FROM chunks_fts CROSS JOIN chunks c ON c.chunk_rowid = chunks_fts.rowid "
            f"CROSS JOIN documents d ON d.doc_id = c.doc_id WHERE chunks_fts MATCH ? AND {acl_sql} "
            f"ORDER BY bm25(chunks_fts) LIMIT ?", [q] + params + [k])
        return [r[0] for r in rows]

    def read_docs(self, doc_ids, user_email):
        """Whole documents by id (K23): the records a table step found are read directly, whether or not they are in
        the search index. Same access check as search; returned as hits with via ['record']."""
        user = user_from_email(self.store, user_email)
        ids = list(dict.fromkeys(d for d in doc_ids if d))
        acl = self.store.access_of(ids)
        out = []
        for did in ids:
            if not can_read(user, acl.get(did, {"deleted": True})):
                continue
            d = self.store.get(did, with_text=False)
            if d is None:
                continue
            out.append({"chunk_id": f"doc:{did}", "doc_id": did, "title": d["title"], "source_type": d["source_type"],
                        "division": d["division"], "date": d["date"], "source_ref": d["source_ref"], "score": None,
                        "via": ["record"], "text": self.store.text_of(did) or ""})
        return out

    def search(self, query, user_email, k=8, k_each=40, timings=None, window=None, sources=None):
        """timings: optional dict, filled with per-stage milliseconds (embed, vector, keyword, fuse+ACL+text).
        window: optional (from, to_exclusive) ISO dates; only docs dated inside it (undated docs drop out).
        sources: optional [(division, source_type), ...] to search (the planner's collections, N40); None = all."""
        user = user_from_email(self.store, user_email)
        vec = self.vector_hits(query, user, k_each, timings, window, sources)
        t0 = time.perf_counter()
        kw = self.keyword_hits(query, user, k_each, window, sources)
        t1 = time.perf_counter()
        if timings is not None:
            timings["keyword_ms"] = (t1 - t0) * 1000
        n = max(k, self.rerank_depth) if self.reranker else k
        hits = self._fuse(query, user, {"vector": vec, "keyword": kw}, n)
        t2 = time.perf_counter()
        if timings is not None:
            timings["fuse_acl_text_ms"] = (t2 - t1) * 1000
        if self.reranker and hits:
            hits = self.rerank(query, hits)
            if timings is not None:
                timings["rerank_ms"] = (time.perf_counter() - t2) * 1000
        return hits[:k]

    def rerank(self, query, hits):
        """Re-score the top rerank_depth hits with the cross-encoder; the rest keep their hybrid order (as in E22).
        The passage is the chunk as it was embedded: context header + chunk text."""
        top, rest = hits[:self.rerank_depth], hits[self.rerank_depth:]
        scores = self.reranker.score(query, [f"{header(h)}\n\n{h['text']}" if header(h) else h["text"] for h in top])
        for h, s in zip(top, scores):
            h["rerank_score"] = round(s, 4)
        order = sorted(range(len(top)), key=lambda i: -scores[i])  # stable: ties keep hybrid order
        return [top[i] for i in order] + rest

    def _fuse(self, query, user, legs, k):
        scores, via = {}, {}
        for leg, hits in legs.items():
            for rank, cid in enumerate(hits):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
                via.setdefault(cid, []).append(leg)
        ranked = sorted(scores, key=scores.get, reverse=True)
        if not ranked:
            return []
        meta = {r["chunk_id"]: dict(r) for r in self.store.db.execute(
            f"SELECT chunk_id, doc_id, doc_version, char_start, char_end, chunk_hash FROM chunks WHERE chunk_id IN "
            f"({','.join('?' * len(ranked))})", ranked)}
        acl = self.store.access_of(list({m["doc_id"] for m in meta.values()}))
        out, bodies, docs, rechunked = [], {}, {}, {}
        for cid in ranked:
            m = meta.get(cid)
            if m is None or not can_read(user, acl.get(m["doc_id"], {"deleted": True})):
                continue  # chunk map lagging the vector index, doc deleted, or ACL tightened since indexing
            if m["doc_id"] not in docs:
                docs[m["doc_id"]] = self.store.get(m["doc_id"], with_text=False)
                bodies[m["doc_id"]] = self.store.text_of(m["doc_id"])
            d = docs[m["doc_id"]]
            if m["doc_version"] != d["version"]:  # K12: edited since indexing, offsets are stale
                if m["doc_id"] not in rechunked:
                    rechunked[m["doc_id"]] = {c.chunk_hash: (c.char_start, c.char_end)
                                              for c in chunk_document(d, bodies[m["doc_id"]])}
                span = rechunked[m["doc_id"]].get(m["chunk_hash"])
                if span is None:
                    continue  # that chunk's content no longer exists
                m = dict(m, char_start=span[0], char_end=span[1])
            out.append({"chunk_id": cid, "doc_id": m["doc_id"], "title": d["title"], "source_type": d["source_type"],
                        "category": d["category"], "division": d["division"], "date": d["date"], "source_ref": d["source_ref"],
                        "score": round(scores[cid], 5), "via": via[cid],
                        "text": bodies[m["doc_id"]][m["char_start"]:m["char_end"]]})
            if len(out) >= k:
                break
        return out
