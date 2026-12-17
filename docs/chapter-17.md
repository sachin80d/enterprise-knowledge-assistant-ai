---
title: "17. Scaling to 100M chunks"
nav_order: 18
---

# Chapter 17. Scaling to 100M chunks

At 100M chunks (about 49 times this corpus) the design keeps its shape (one source of truth, rebuildable projections, access re-checked live) but every store changes engine: Postgres for the truth, a search engine for keywords, a pool of GPU workers for embedding, and either LanceDB on object storage or a Qdrant cluster for vectors. The choice between the last two is decided by concurrency and cost, not by single-query latency.

![At 100M chunks every store changes engine, but the shape stays](assets/fig-20.svg)

Each replacement can happen on its own, in the order of 17.6, because every searchable store is still a projection rebuilt from the source of truth.

## 17.1 What breaks first

These are linear extrapolations from the measured cohort:

| Quantity | Measured today | At 100M chunks | Consequence |
| --- | --- | --- | --- |
| Vectors (768-d float32) | 1.1 GB for 366k | 307 GB raw; 77 GB int8; \~10 GB as PQ codes | compression is required |
| Exact vector search | \~590 ms for 366k | \~160 s per query | an ANN index is mandatory |
| Keyword index (FTS5) | 202 MB for 366k | \~55 GB in one file with one writer | move keywords to a search engine or the vector database's sparse index |
| Source of truth | 3.9 GB for 590k documents | \~190 GB for \~29M documents | Postgres |
| Embedding | 63 chunks/s per laptop GPU, \~13 throttled | \~18 days on one such GPU | a pool of GPU workers; time divides by worker count |
| Reranker | 5–14 s per query on CPU | unchanged per query | serve it on a GPU |

## 17.2 The vector tier: two paths

| Concern | Path A: LanceDB, embedded, object storage | Path B: Qdrant cluster |
| --- | --- | --- |
| Index | IVF-PQ: clusters plus compressed codes, read from disk | HNSW graph with scalar or binary quantisation |
| Memory at 100M | small; partitions read per query | graph wants RAM; \~32–128 GB with quantisation and on-disk storage (reported) |
| Latency (reported) | \~40–60 ms warm; 100–300 ms or more from cold object storage | \~20–30 ms; under 50 ms sharded under load |
| Concurrency | low to moderate; read replicas | high; shards and replicas |
| Index upkeep | the application calls optimise and schedules retraining | the server builds and maintains the graph |
| Access filters | prefilter on copied columns; selective filters need more probing | payload indexes filter inside the graph walk |
| Operations and cost | a library; storage-priced | a cluster to run; RAM and NVMe nodes |

The published recall figure often quoted for IVF-PQ (about 88% at default settings) is not what this build measured: with every cluster's codes scanned and the top 50 × k re-scored, recall@10 against exact was 0.998–1.000 at 366k (Chapter 8). The open question at 100M is cost: scanning every cluster grows linearly, so narrow-access users will need the partitioning below rather than more probing.

## 17.3 Moving vectors without re-embedding

Because the vector store holds the vectors and their access columns, moving to another engine copies them across; nothing is re-embedded unless the model changes:

| Step | Rough time at 100M |
| --- | --- |
| Read vectors and access columns (\~307 GB sequential) | under an hour |
| Upload to Qdrant with indexing off | \~0.5–3 h at 10k–50k points/s |
| Build the HNSW graph | several hours per shard; the slowest step |
| Payload indexes on access fields | minutes to an hour |
| Switch reads; old store kept for rollback | minutes |
| **Total** | **about half a day to a day of machine time** |
| Re-embed everything (only if the model changes) | \~18 days on one laptop-class GPU; divides by GPU count |

## 17.4 Partitioning by firm

Most questions carry a firm, and access already follows firm lines. On Path A each firm gets its own table (smaller indexes, rebuilt independently, narrow-access searches stay small); on Path B the firm becomes the shard key. Cross-firm questions, such as the Group CEO's, query each partition and fuse the results with the same RRF.

## 17.5 What does not change

- **The source of truth decides.** Changing the vector tier is a re-index through `reconcile()`, not a data migration.
- **Access is re-checked live.** Filters inside any engine are a speed-up; every hit is still checked against the current access fields.
- **Writes stay idempotent.** The outbox and replace-by-document writes work against any store.
- **The gate stays.** A candidate is accepted only if hit@10 and recall@10 stay within an agreed tolerance of exact search on the golden and paraphrased sets, and p95 latency meets the target at peak concurrency.

## 17.6 Order of work

1. ANN on LanceDB, checked against the gate (done at the cohort; repeat at full corpus).
2. Source of truth on Postgres; connectors on a durable log.
3. Keyword leg moved out of SQLite.
4. Embedding worker pool and a GPU-served reranker.
5. Load test at target concurrency; choose Path A or Path B.
6. Re-index into the chosen vector tier from the source of truth.

Figures marked "reported" come from published LanceDB and Qdrant comparisons, not from this system; they are re-measured with the gate before any decision.
