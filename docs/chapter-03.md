---
title: "3. High-level design"
nav_order: 4
---

# Chapter 3. High-level design

The design uses three stores with one job each: an immutable event log for replay, SQLite as the transactional source of truth, and LanceDB as a rebuildable vector projection. Every model runs locally through Ollama or ONNX, and each store sits behind a small interface so it can be swapped without touching the rest.

## 3.1 Components

![Ingestion and questions meet only at the two stores](assets/fig-03.svg)

The ingestor writes only to the document store; the indexer picks jobs off its outbox and writes the vectors. A question goes from the planner to the retriever, which reads both stores and re-checks access live, and the answerer returns a cited answer to the playground.

| Component | Responsibility | Implementation |
| --- | --- | --- |
| Raw event log | Every connector event exactly as received; replay after a normaliser fix without re-fetching | JSON files in `data/raw_events/` (135 MB) |
| Ingestor | Normalise, deduplicate, order, upsert documents, apply deletes and access changes, enqueue index jobs | `company_ai/ingest/` |
| Document store | Documents, bodies, access fields, versions, chunk map, keyword index, outbox, structured tables | SQLite `data/company.db` (3.9 GB) behind `DocStore` |
| Indexer | Drain the outbox, chunk, embed, write vectors and keywords, reconcile | `company_ai/index/indexer.py` |
| Vector store | Chunk vectors with copied access columns; IVF-PQ index | LanceDB `data/index/` behind `VectorIndex` |
| Retriever | Hybrid search as a user: vector + keyword, fusion, live access re-check, optional rerank | `company_ai/retrieval/` |
| Planner | Turn a question into validated table and document steps | `company_ai/query/` |
| Answerer | Write the grounded, cited answer | local model through Ollama |
| Playground | Web UI with per-stage timings and citations | `scripts/playground/` on 127.0.0.1:8790 |

## 3.2 Technology choices and why

**SQLite as the source of truth.** Ingestion needs transactions: a document, its body, its index job and the connector cursor must commit together or not at all. SQLite gives that with no server, and FTS5 gives ranked keyword search in the same file. Postgres with pgvector is the documented migration path once more than one writer is needed.

**Bodies split from document rows.** SQLite reads a row's columns left to right, so an access check on a row whose long text sat before the access columns walked the text's overflow pages. Moving bodies to their own table made 2,000 random access lookups go from 48 ms to 16 ms and a full scan on visibility from 0.9 s to 0.20 s. Bodies over 1 MB go to content-addressed files.

**LanceDB rather than the more popular Chroma.** The deciding reason is list-valued access filtering *inside* the vector search: `departments` and `participants` are lists, and filtering after the search can return ten hits of which the user may read none. LanceDB is also disk-based and memory-mapped (it does not compete with the models for RAM) and versions every write.

**Chunk text is never copied.** The chunk map stores character offsets into the body, the keyword index is contentless, and the vector store holds only ids, vectors and filter columns. One copy of the text means one place to delete it (R6).

**nomic-embed-text v1.5 at 768 dimensions.** A widely used open embedding model that runs on a 4 GB GPU. The dimension is fixed by the model; 768 is where gains flatten, and the vectors (3 KB each) can be compressed by the index.

**Small local models for answers, a configurable planner.** 

- Answers come from `llama3.2:3b` (3 billion parameter, 2.0 GB, fits the GPU). 
- Planning turned out to need a stronger model (Chapter 11), so the planner backend is a setting: Claude Sonnet by default, `qwen2.5:7b` (7 billion parameter, 4GB) for a fully local deployment.

## 3.3 Hardware budget

| Resource | Capacity | Main consumers |
| --- | --- | --- |
| CPU | 16 threads | keyword search, exact or ANN vector search, reranker (ONNX), SQLite |
| GPU | 4 GB VRAM | embedding (`nomic-embed-text`, 274 MB), answer model (`llama3.2:3b`, 2.0 GB); 7B models partly spill to the CPU |
| RAM | 30 GB | memory-mapped vector store, SQLite page cache, models not on the GPU, reranker (\~0.6 GB) |
| Disk | 720 GB volume | raw originals 6.7 GB, SQLite 3.9 GB, vector store 8.9 GB with old versions (\~1.2 GB live), reranker 561 MB |

The GPU is shared between embedding and answering, and its cooler is shared with the CPU. Both facts shape operations: indexing and answering compete, and sustained load throttles clocks (Chapter 15).

## 3.4 Interfaces that keep choices reversible

- `DocStore`: everything the ingestor, indexer and retriever need from the source of truth. Swapping SQLite for Postgres is contained here.
- `VectorIndex`: `replace(doc_ids, rows)`, `search(vector, k, where)`, `optimize()`, `build_ann_index()`. Swapping LanceDB for Qdrant is contained here.
- One vector table per (embedding model, chunker version), for example `chunks__nomic-embed-text-v1.5__c1`. A new model or chunker builds a new table beside the old one; the app switches only after the evaluation passes (R10).

## 3.5 RAG design patterns used

The build uses five of the ten common RAG design patterns (one of them optional), two in part and three not at all. The table maps each pattern to the component that implements it. Section 18.3 says whether the missing ones are worth adding.

| # | Pattern | What it does | In our build | Used? |
| --- | --- | --- | --- | --- |
| 1 | Basic RAG | Embed the question, fetch similar chunks, pass them to an LLM | The core read path: nomic-embed-text query vector, LanceDB search, local answer model (Chapters 7, 8 and 12) | Yes |
| 2 | Hybrid search | Run vector and keyword search together and merge the lists | Vector search plus SQLite FTS5 (BM25), merged by reciprocal-rank fusion (Chapter 9) | Yes |
| 3 | Query rewriting | Turn a vague question into a clearer search query | The planner rewrites the question into search text and filters before any search runs (Chapter 11) | Yes |
| 4 | Multi-query retrieval | Search several variants of the question and merge the results | A plan can hold up to three steps, each its own search or table lookup, and their hits are merged. It does not search paraphrases of one question (Chapter 11) | Partly |
| 5 | Reranking | Re-score the top hits with a cross-encoder so the most relevant come first | Optional cross-encoder over the top hits, off by default: +8–11 points of hit@1 for 10–14 s on CPU (Chapter 10) | Yes, optional |
| 6 | Parent-child retrieval | Match on small chunks, then hand the model the larger parent text | Records found by a table step are read as whole documents. Search hits pass only the matched chunk, about 400 tokens (Chapters 6 and 11) | Partly |
| 7 | Contextual compression | Cut retrieved passages down to the sentences that matter before generation | Not used: about eight passages go to the answer model as found (Chapter 12) | No |
| 8 | Metadata filtering | Narrow the search by fields such as date, department or type | Access rules applied inside both searches, plus the planner's date window and source collections (Chapters 5 and 11) | Yes |
| 9 | Iterative RAG | Retrieve, judge the result, refine the query and search again | Not used: one fixed plan runs once with no evaluate-and-retry loop (Chapter 11) | No |
| 10 | GraphRAG | Link entities and concepts across documents to answer multi-hop questions | Not used: relationships are answered by table lookups over structured records (Chapter 11) | No |

Two things the build adds that the list leaves out are a context header (title, source, category, date) embedded with every chunk (Chapter 6) and answer guarantees in code, such as numbers from SQL and verdicts backed by quotes (Chapter 12).
