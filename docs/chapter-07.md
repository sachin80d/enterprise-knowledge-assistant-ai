---
title: "7. Embedding and incremental indexing"
nav_order: 8
---

# Chapter 7. Embedding and incremental indexing

The indexer keeps the vector store and keyword index in step with the source of truth, one batch of 64 documents at a time, and re-embeds only chunks whose content changed. The first rollout cohort, 365,623 chunks from 145,646 documents, took 6 h 43 min of GPU time (about 15 chunks/s on average, because the GPU throttled from heat). And this first rollout cohort was mere 18% of the entire chunks corpus.

## 7.1 The encoder

`nomic-embed-text` v1.5 is a pre-trained embedding model, used as downloaded and never fine-tuned on this corpus. Its training (general language pre-training, then contrastive training on hundreds of millions of related text pairs) taught it to place texts of similar meaning close together as 768-number vectors. That general knowledge transfers to business text; what it never saw (ticket numbers, SKUs, internal project names) is left to keyword search.

The model was trained with task prefixes namely "search\_document" and "search\_query" and forgetting them silently degrades retrieval, so the embedder adds them itself:

```python
class OllamaEmbedder:
    name = "nomic-embed-text-v1.5"
    dims = 768
    doc_prefix, query_prefix = "search_document: ", "search_query: "

    def embed_documents(self, texts):
        return self._embed([self.doc_prefix + t for t in texts])   # batches of 32 to Ollama /api/embed

    def embed_query(self, text):
        return self._embed([self.query_prefix + text])[0]
```

Vectors are L2-normalised, so cosine similarity is a dot product.

## 7.2 Where work comes from

Work reaches the indexer from two places. The outbox holds jobs written by the ingestor in the same transaction as each change, claimed access and delete jobs first. `reconcile()` compares every document with the `index_state` table and lists documents never indexed or indexed at an old version, model, chunker or access hash; that is how the bulk seed was backfilled and the safety net for anything missed. For each document the indexer reads the *current* row and decides:

| Current state | Action |
| --- | --- |
| Missing or deleted | remove its vectors, chunks, keyword rows and index state |
| Indexed at this version, model and chunker; access differs | re-tag the vector rows with the new access fields, no embedding |
| Indexed at this version, model and chunker; access same | nothing |
| Anything else | re-chunk, reuse unchanged vectors, embed the rest, replace the document's rows everywhere |

![Only changed chunks reach the GPU; the rest is reused or re-tagged](assets/fig-07.svg)

Deletes, access-only changes and unchanged documents never touch the embedding model. A document whose content changed is re-chunked, and its existing vectors are reused wherever a chunk's hash matches.

## 7.3 Re-embed only what changed

Each chunk's `chunk_hash` is the hash of exactly what is embedded (header plus text). Before calling the model, the indexer looks every new hash up among the vectors already stored for the document, and embeds only the misses:

```python
reuse = self.vindex.vectors_for(to_index) if to_index else {}     # {chunk_hash: vector} already stored
need = {}
for chunks in chunked.values():
    for c in chunks:
        if c.chunk_hash not in reuse:
            need.setdefault(c.chunk_hash, c.embed_text)
if need:
    hashes = list(need)
    vecs = self.embedder.embed_documents([need[h] for h in hashes])
    reuse.update(zip(hashes, vecs))
```

Matching by content rather than chunk number means a paragraph that merely moved is still a hit. A runbook that gains an appendix goes from 5 to 6 chunks and re-embeds only 2 of them. A changed title, date or category changes the header, so every chunk of that document re-embeds. The existing vectors are the cache; a separate cache table would have duplicated about 6 GB at full scale.

## 7.4 Write order and crash safety

Per batch, the indexer writes LanceDB first (one `merge_insert` per 500 documents, so a search sees the old rows or the new ones, never a document without vectors), then one SQLite transaction that replaces the chunk map and keyword rows, updates `index_state` and marks the jobs done. A crash between the two leaves `index_state` stale, so the batch is simply redone; every write replaces a document's rows whole, so redoing is harmless.

## 7.5 Staged indexing: why only 18% first

The first cohort indexed 145,646 documents (25% of the corpus, about 18% of its chunks): every Inazuma and Apex document, every Redwood document an evaluation question expects, a deterministic random sample of 50,000 other Redwood documents, and all live-feed documents. Embedding the full corpus of about 2.05M chunks would take about 9 hours at the peak rate and much longer throttled. Indexing a cohort first made the analysis manageable, traceable and iterable: the chunker, the retrieval, the planner and the evaluation could be tuned on a corpus that rebuilds in hours, and only then frozen for the full run.

## 7.6 Throughput and what limits it

| Path | Throughput | Notes |
| --- | --- | --- |
| GPU, cold, full clock (benchmark) | 70 chunks/s | 256 chunks of 1,600 characters |
| GPU, first minute of the production run | 31 chunks/s | about 60/s in the first seconds; throttling starts within a minute |
| GPU, sustained, thermally throttled | 11–17 chunks/s, median 12.4 | 90 °C, clock pinned at 210 of 2,100 MHz |
| CPU only | 2.3–3.7 chunks/s | all 16 threads |
| GPU before a driver upgrade | under 1 chunk/s | the runtime fell back to a software device |

- **Heat, not compute, set the pace.** The GPU shares a cooler with the CPU, so a busy CPU heat-soaks it too. Long index-writing runs use a thermal guard that pauses at 87 °C and resumes at 75 °C.
- **Indexing and querying share one model server.** During bulk indexing a 10 ms query embedding waited behind 32-chunk indexing batches, and search p50 rose to 2.4 s. A separate online lane (a second model server, or priorities) fixes this; until then, bulk runs and interactive use are kept apart.
- **The whole corpus is a planned run, not a background task.** At about 15 chunks/s sustained, 2.05M chunks is about 38 hours on this machine; on a data-centre GPU it is a few hours (Chapter 17).
