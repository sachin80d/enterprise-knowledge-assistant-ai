---
title: "18. Trade-offs, lessons and glossary"
nav_order: 19
---

# Chapter 18. Trade-offs, lessons and glossary

The build's main lesson is that enterprise RAG quality is decided mostly outside the model: by how data is identified, versioned and access-controlled, by measuring with the right questions and the right users, and by putting guarantees in code rather than prompts.

![Enterprise RAG quality is decided mostly outside the model](assets/fig-21.svg)

The numbers match the lessons in 18.2; each pillar rests on the same design choice, a source of truth that every index can be rebuilt from.

## 18.1 The trade-offs, in one table

| Decision | Chosen | Given up | Why |
| --- | --- | --- | --- |
| Source of truth | SQLite with outbox | multi-writer scale (Postgres) | transactions with no server; migration path kept |
| Vector engine | LanceDB, embedded | server-side index upkeep, high concurrency | access filters on list columns inside the search; low RAM |
| Chunking | structure-aware, \~400 tokens, small overlap | simplicity of fixed windows | sharper matches, whole messages, cheap re-indexing |
| Retrieval | hybrid vector + BM25 with RRF | one engine | keyword search was the stronger leg (hit@10 0.837 vs 0.704) |
| Vector search | IVF-PQ, all clusters, refine 50 | the last 5–7× of speed | narrow-access users kept full recall |
| Reranker | optional, off by default | +8–11 points of hit@1 | 10–14 s per search on CPU |
| Planner | frontier model by default, local selectable | strict data locality and zero per-query cost | local models planned 0–3 of 5–6 correctly |
| Answers | 3B local model, guarantees in code | fluency | fits the GPU; code prevents guesses |
| Indexing | 25% cohort first | full-corpus numbers early | fast iteration on chunking, retrieval and evaluation |

## 18.2 Lessons that carry over

1. **Make the vector store disposable.** Keep a transactional source of truth and treat every index as a projection that can be rebuilt. It turned a corrupted vector store after a power loss into a rollback, and makes changing engines a re-index.
2. **Never dual-write.** Commit the change and the index job together (an outbox) and make every index write replace a document whole.
3. **Enforce access inside the search and again at read time.** A post-filter returns empty pages to narrow users; an index copy alone lags revocations.
4. **Keep keyword search.** Real corpora are full of ids, codes and names that embeddings blur.
5. **Evaluate with paraphrased questions.** Questions written from the documents flatter keyword search and hide where users will struggle.
6. **Benchmark per access profile.** An approximate index tuned as an administrator failed an ordinary employee completely.
7. **Freeze the prompt, judge the model.** Tuning a prompt question by question does not generalise; once a strong model succeeds with a prompt, failures of weaker models are capability limits.
8. **Put guarantees in code.** Numbers from SQL, verdicts backed by quotes found in the passage, dates computed, plans validated against allow-lists.
9. **Measure the machine, not just the algorithm.** Heat cut throughput by 80% and a silent fallback by 99%; both looked like slow software.
10. **Make expensive quality optional and measured both ways.** Publish results with and without the reranker, and let the deployment choose.

## 18.3 Advanced RAG topics: which this build needs

Courses and vendor material list a standard set of advanced RAG techniques. Each is worth adding only when a measurement shows the problem it solves; the last column says whether this build's data and numbers point to one.

| Topic | Status | In our build | Do we need it? |
| --- | --- | --- | --- |
| Hybrid search | Done | Vector and keyword search, merged by reciprocal-rank fusion (Chapter 9) | Yes: keyword search finds ids and technical terms that embeddings miss |
| Reranking | Done | Cross-encoder over the top hits, optional (Chapter 10) | Yes, when relevance matters more than speed: first-result rate 63% to 74% at 10–14 s |
| Performance | Done | IVF-PQ index, per-stage timings (Chapters 8 and 15) | Yes: needed to keep search near two seconds as the corpus grows |
| Versioning | Done | One vector table per embedding model and chunker version; document versions (Chapters 4 and 7) | Yes: a model change becomes a rebuild beside the old index, not a migration |
| RAG with agents | Partly | The planner chooses tools (table lookup, document search) in up to three steps, as one fixed plan without a reasoning loop (Chapter 11) | Not yet: one plan answers the golden questions; a loop adds latency and failure modes and is worth it only for questions that need several rounds |
| Federated RAG | Partly | Three firms in one index, separated by access rules rather than queried as separate systems (Chapter 5) | No while one index can hold everything; yes if a client's data must stay in its own system |
| Query expansion | Partly | The planner rewrites the question into search terms; no synonyms or alternative phrasings | Probably not: rewording questions cost only 2 points of first-page rate (85% to 83%), so wording is not the main cause of misses |
| Cost management | Partly | Everything local except the planner; a plan cache is proposed (15.6) | Yes, at scale: the planner is the only per-question cost |
| Data quality | Partly | Normalisation into one store; no quality checks or reports | Yes: data engineering is the largest share of a production plan (Chapter 19); bad source data becomes wrong answers |
| Context compression | No | Passages go to the answer model as found, about eight per question | Not now: answers fit the context; useful with longer documents or a smaller context window |
| Multi-modal RAG | No | Text only | Only if the client's knowledge lives in images, scans or recordings; transcripts already arrive as text |
| Graph RAG | No | Relationships are answered by table lookups over structured records | Not yet: no measured question type fails for lack of a graph |
| Fine-tuning on RAG data | No | Off-the-shelf models | Possibly for the embedding model, so it learns the company's terms; the answer model needs a larger GPU first. The embedding model itself was never compared with alternatives (Chapter 7) |

The next step is diagnostic rather than a technique: take the questions whose document was not found and classify each miss (embedding, planner filter or chunking). That decides between a better embedding model, better filters and better chunks.

## 18.4 Glossary

| Term | Meaning in this book |
| --- | --- |
| ACL | access-control list: here the four fields visibility, division, departments and participants |
| ANN | approximate nearest-neighbour search: trades a little recall for much less work |
| BM25 | the classic keyword ranking function: rewards rare matching terms, normalises for length |
| Bi-encoder | a model that embeds question and passage separately; fast, precomputable |
| Chunk | a passage of about 400 tokens, stored as character offsets into its document |
| Cross-encoder | a model that reads question and passage together and scores their relevance; slow, accurate |
| Exact search | comparing the question with every allowed vector; perfect recall, linear cost |
| FTS5 | SQLite's full-text search engine |
| hit@k | share of questions with a right document in the first k results |
| HNSW | a graph-based ANN index (Qdrant's default) |
| Hybrid search | vector and keyword search run together and fused |
| IVF-PQ | an ANN index: inverted-file clusters plus product-quantised vector codes |
| MRR | mean reciprocal rank: average of 1 / rank of the first right document |
| Outbox | a table of index jobs written in the same transaction as the data change |
| Planner | the model call that turns a question into table and document steps |
| Prefilter | applying the access filter inside the search, before the top-k is cut |
| Recall@10 | share of all expected documents found in the first 10 |
| Refine factor | how many times k candidates are re-scored with full vectors after an ANN search |
| Reconcile | comparing the source of truth with the index state to find missing or stale documents |
| RRF | reciprocal-rank fusion: merge ranked lists by summing 1 / (k + rank) |
| Source of truth | the one store whose content is authoritative; everything else is derived from it |
| Tombstone | a record kept after a delete so a late, older event cannot recreate the document |
