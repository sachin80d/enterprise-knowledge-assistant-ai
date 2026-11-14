"""VectorIndex: LanceDB table of chunk vectors + copied filter/ACL columns. No chunk text (it lives in SQLite).

One table per (embedding model, chunker version), e.g. chunks__nomic-embed-text-v1.5__c1. Changing either
creates a NEW table alongside the old one; the app switches only after evals pass.

All writes are replace-by-doc (delete the doc's rows, insert the new ones), so retries are idempotent.

Approximate (ANN) index (D50, E34): optional IVF-PQ on the vector column, built by scripts/index/build_ann.py.
Without it every search is an exact scan. With it, a search probes the `nprobes` nearest clusters and re-scores
`refine_factor` x k candidates with the full vectors. Rows written after the build are scanned exactly until
optimize() adds them to the index (K28); a full rebuild retrains the clusters after large growth.
"""
import math
import re

import lancedb
from lancedb.index import IvfPq
import numpy as np
import pyarrow as pa

FILTER_COLS = ["division", "source_type", "category", "date", "visibility"]


def quote(s):
    return "'" + str(s).replace("'", "''") + "'"


def in_list(col, values):
    return f"{col} IN ({', '.join(quote(v) for v in values)})"


class VectorIndex:
    def __init__(self, path, model_name, dims, chunker_version, nprobes=None, refine_factor=50, search_effort=1.0,
                 exact=False):
        """ANN settings apply only when an index exists; exact=True ignores the index.

        Defaults from E34: search_effort 1.0 (scan every cluster's PQ codes) + refine_factor 50 (re-score 50 x k
        candidates with full vectors). Fewer probes lost most of the true neighbours for narrow-ACL users, whose
        visible chunks sit in clusters far from the question.
        """
        self.db = lancedb.connect(path)
        self.nprobes, self.refine_factor, self.search_effort, self.exact = nprobes, refine_factor, search_effort, exact
        self.dims = dims
        self.name = f"chunks__{re.sub(r'[^A-Za-z0-9.-]+', '-', model_name)}__c{chunker_version}"
        self.schema = pa.schema(
            [("chunk_id", pa.string()), ("doc_id", pa.string()), ("doc_version", pa.int32()), ("chunk_no", pa.int32()),
             ("chunk_hash", pa.string())] + [(c, pa.string()) for c in FILTER_COLS] +
            [("departments", pa.list_(pa.string())), ("participants", pa.list_(pa.string())),
             ("vector", pa.list_(pa.float32(), dims))])
        listed = self.db.list_tables()
        if self.name in list(getattr(listed, "tables", listed)):
            self.table = self.db.open_table(self.name)
        else:
            self.table = self.db.create_table(self.name, schema=self.schema)

    def count(self):
        return self.table.count_rows()

    def _scan(self, where, cols, limit=10_000_000):
        return self.table.search().where(where).select(cols).limit(limit).to_arrow()

    def vectors_for(self, doc_ids):
        """{chunk_hash: vector} of what is already indexed for these docs (embedding reuse on re-index)."""
        out = {}
        for i in range(0, len(doc_ids), 500):
            t = self._scan(in_list("doc_id", doc_ids[i:i + 500]), ["chunk_hash", "vector"])
            for h, v in zip(t.column("chunk_hash").to_pylist(), t.column("vector").to_numpy(zero_copy_only=False)):
                out[h] = np.asarray(v, dtype=np.float32)
        return out

    def rows_for(self, doc_ids):
        out = []
        for i in range(0, len(doc_ids), 500):
            out.extend(self._scan(in_list("doc_id", doc_ids[i:i + 500]), self.schema.names).to_pylist())
        return out

    def replace(self, doc_ids, rows):
        """Make `rows` the complete set of rows of doc_ids (rows must only belong to those docs).

        One merge_insert per slice = one commit (E15): changed chunks updated, new ones inserted, chunks that
        disappeared deleted. A search sees the old rows or the new ones, never a doc without vectors.
        """
        by_doc = {}
        for r in rows:
            by_doc.setdefault(r["doc_id"], []).append(r)
        doc_ids = list(dict.fromkeys(doc_ids))
        for i in range(0, len(doc_ids), 500):
            part = doc_ids[i:i + 500]
            new = [r for d in part for r in by_doc.get(d, [])]
            if not new:
                self.table.delete(in_list("doc_id", part))
                continue
            (self.table.merge_insert("chunk_id")
                 .when_matched_update_all()
                 .when_not_matched_insert_all()
                 .when_not_matched_by_source_delete(in_list("doc_id", part))
                 .execute(pa.Table.from_pylist(new, schema=self.schema)))

    def search(self, vector, k=20, where=None):
        q = self.table.search(np.asarray(vector, dtype=np.float32)).metric("cosine")
        if self.exact:
            q = q.bypass_vector_index()
        else:
            if self.nprobes:  # probe at least this many clusters ...
                q = q.minimum_nprobes(self.nprobes)
            q = q.maximum_nprobes(0)  # ... and more while a narrow ACL filter leaves fewer than k results (E34)
            if self.search_effort is not None:
                q = q.search_effort(self.search_effort)
            if self.refine_factor:
                q = q.refine_factor(self.refine_factor)
        if where:
            q = q.where(where, prefilter=True)  # filter INSIDE the search, so k results are all readable
        return q.select(["chunk_id", "doc_id", "doc_version", "chunk_no", "division", "source_type", "date", "_distance",
                         "visibility", "departments", "participants"]).limit(k).to_list()

    def ann_index(self):
        """The vector column's ANN index config, or None (exact search)."""
        return next((i for i in self.table.list_indices() if "vector" in i.columns), None)

    def build_ann_index(self, num_partitions=None, num_sub_vectors=None, sample_rate=256):
        """(Re)build IVF-PQ: k-means into ~sqrt(N) clusters, PQ codes of dims/8 bytes per vector (96 at 768-d)."""
        n = self.count()
        cfg = IvfPq(distance_type="cosine", num_partitions=num_partitions or max(1, round(math.sqrt(n))),
                    num_sub_vectors=num_sub_vectors or self.dims // 8, sample_rate=sample_rate)
        self.table.create_index("vector", config=cfg, replace=True)  # new API: first arg is the column

    def optimize(self):
        """Compact the small fragments that many small writes create, and drop old versions."""
        self.table.optimize()
