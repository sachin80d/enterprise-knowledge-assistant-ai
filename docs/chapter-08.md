---
title: "8. The vector store and the IVF-PQ index"
nav_order: 9
---

# Chapter 8. The vector store and the IVF-PQ index

The vector store is a LanceDB table of chunk vectors plus copied access columns, searched with an IVF-PQ index. At 365,623 vectors the index cut the vector search step from 290–510 ms to 55–112 ms with no measurable loss of relevance, but only after its settings were tuned for users with narrow access.

## 8.1 What a row holds

| Column | Purpose |
| --- | --- |
| `chunk_id`, `doc_id`, `doc_version`, `chunk_no`, `chunk_hash` | identity, staleness check, vector reuse |
| `division`, `source_type`, `category`, `date` | filters for planner-chosen collections and time windows |
| `visibility`, `departments[]`, `participants[]` | access filter inside the search |
| `vector` (768 × float32, 3 KB) | similarity |

No chunk text is stored here. Writes replace a document's rows in one `merge_insert` per batch, so readers never see a document with no vectors.

## 8.2 Exact search, and why it stops scaling

Without an index, every search compares the question with every vector the filter allows: perfect recall, cost linear in the vector count. Measured: 67 ms at 53k vectors, about 590 ms at 366k. Extrapolated: about 3.3 s at the full corpus (2.05M chunks) and about 160 s at 100M.

## 8.3 How IVF-PQ works

- **IVF (inverted file):** k-means groups the vectors into about √N clusters (605 here). A search compares the question with the cluster centres and scans only the clusters it chooses.
- **PQ (product quantisation):** each 768-number vector is split into 96 pieces of 8 numbers; each piece is replaced by the id of its nearest entry in a learned 256-entry codebook. A 3,072-byte vector becomes 96 bytes, so scanning is about 32 times cheaper.
- **Refine:** compressed distances are approximate, so the best `refine_factor × k` candidates are re-scored with the full vectors.

![IVF picks which clusters to scan; PQ makes each scan 32 times cheaper](assets/fig-08.svg)

The clusters decide where to look and the codes make looking cheap; the refine step pays back the accuracy that compression costs by re-scoring a short list with the full vectors.

Building it reads the stored vectors only, with no re-embedding: 32 s on the CPU, 39 MB on disk.

```python
def build_ann_index(self, num_partitions=None, num_sub_vectors=None, sample_rate=256):
    n = self.count()
    cfg = IvfPq(distance_type="cosine", num_partitions=num_partitions or max(1, round(math.sqrt(n))),
                num_sub_vectors=num_sub_vectors or self.dims // 8, sample_rate=sample_rate)
    self.table.create_index("vector", config=cfg, replace=True)

def search(self, vector, k=20, where=None):
    q = self.table.search(np.asarray(vector, dtype=np.float32)).metric("cosine")
    if self.exact:
        q = q.bypass_vector_index()
    else:
        if self.nprobes:
            q = q.minimum_nprobes(self.nprobes)   # probe at least this many clusters ...
        q = q.maximum_nprobes(0)                  # ... and more while a narrow filter leaves < k results
        if self.search_effort is not None:
            q = q.search_effort(self.search_effort)
        if self.refine_factor:
            q = q.refine_factor(self.refine_factor)
    if where:
        q = q.where(where, prefilter=True)        # access filter INSIDE the search
    return q.limit(k).to_list()
```

## 8.4 Choosing the settings: the narrow-access trap

The settings were chosen on a copy of the store, measuring the vector step alone for four users: 570 golden questions in original and paraphrased wording (1,140 searches each), top 40, compared with the exact top 40 for the same user.

| Setting | Group CEO (365,623 visible) | Redwood Ops/IT (161,890) | Apex HR (7,315) | Inazuma BPO (47,073) |
| --- | --- | --- | --- | --- |
| 20 clusters, no refine | 0.62 | 0.59 | 0.41 | 0.05 |
| 20 clusters, refine 10 | 0.97 | 0.96 | 0.79 | 0.08 |
| **All clusters, refine 50 (chosen)** | **1.000** | **1.000** | **1.000** | **0.998** |

*Recall@10 against exact search: the share of the exact top 10 the index also returns.*

The common default worked for broad-access users and failed badly for one ordinary employee. The chunks that BPO employee may read sit in clusters far from most questions, so probing the 20 (or even 100) nearest clusters finds 40 readable chunks, but worse ones: their best distance was 0.42 against 0.39 for exact search. Probing all 605 clusters brought recall to 0.71; the rest of the loss was compression noise among candidates of very similar distance, removed by re-scoring 50 × k. A first symptom, fixed along the way, was short result lists: with a fixed probe count, a narrow filter left fewer than k readable chunks in the probed clusters, so probing now continues until k are found.

**Lesson:** benchmark an approximate index per access profile, not only as an administrator. An evaluation run with no filter would have shipped the failing setting.

## 8.5 Results

![IVF-PQ cuts the vector search step 5 to 7 times for every user](assets/fig-09.svg)

The whole search, measured end to end as the Group CEO with the reranker off, kept every relevance metric identical to three decimals (hit@1 0.632, MRR 0.709, hit@10 0.851 on original wording; 0.609, 0.685, 0.832 paraphrased). It got only 0.15–0.45 s faster, because vector search was about a fifth of the search time; nearly all the rest is keyword search (Chapter 15).

## 8.6 Keeping the index current

- **Writes are not slowed.** New and changed chunks are written as before and are searchable at once: LanceDB scans not-yet-indexed rows exactly and merges them with the index results.
- **`optimize()` folds them in.** It merges small data files, drops old table versions and assigns new rows to the existing clusters without retraining. The always-on indexer runs it at most every 10 minutes, and only after writes.
- **Retraining is a separate, rare job.** After large growth (say 20–30% more vectors, or a new firm) the clusters no longer fit and recall slowly drops; the index is rebuilt in full while searches keep using the old one, and accepted only if it passes the same recall checks.

## 8.7 Trade-offs

- **Scanning every cluster still grows linearly**, just 32 times more slowly than an exact scan. It stays well under a second at the full corpus; at 100M chunks, narrow-access users need partitioning by firm rather than more probing (Chapter 17).
- **The application owns index upkeep.** With LanceDB the code must call `optimize()` and schedule rebuilds; a server such as Qdrant does this itself.
- **Answer recall for narrow-access users is not measured yet.** None of the golden questions has an expected document visible to the Apex HR or Inazuma BPO employee, so only agreement with exact search was measured for them.
