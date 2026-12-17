---
title: "2. The system at 10,000 feet"
nav_order: 3
---

# Chapter 2. The system at 10,000 feet

The system is two paths around one database: a write path that turns connector events into searchable chunks, and a read path that turns a question into a cited answer. Everything searchable is a projection of the source of truth and can be rebuilt from it.

![One source of truth feeds both indexes; every search runs as the asking user](assets/fig-02.svg)

Read the write path left to right, then down: events are logged as received, normalised into one document model, and committed together with an index job; the indexer turns jobs into vectors. Read the read path left to right: the planner decides which steps a question needs, the search reads both indexes as the asking user, and the answer model writes only from what was found.

## 2.1 The four planes

| Plane | What it does | Where it lives |
| --- | --- | --- |
| Ingest | Receives connector events, normalises them, applies edits, deletes and access changes exactly once | `company_ai/ingest/`, raw event log in `data/raw_events/` |
| Store | Holds every document, its body, its access fields, the chunk map and the structured tables; queues index work | SQLite `data/company.db` |
| Index | Chunks, embeds and writes vectors with copied access fields; keeps the keyword index in step | `company_ai/index/`, LanceDB `data/index/`, FTS5 inside SQLite |
| Query | Plans the question, looks up tables, searches documents as the user, answers with citations | `company_ai/query/`, `company_ai/retrieval/` |

## 2.2 One question's journey

Take "Which P0 tickets did the platform team close last month, and what caused the biggest one?" asked by a Redwood engineer:

1. **Plan.** The user query is bundled along with a context (with a catalogue of all the tables and their columns and what fixed set of values/attributes/parameters they may have) and passed over to a frontier model that inturn returns a plan as a sequence of steps: 
   1. a table search step (urgent tickets, team = platform, closed in last month)
   2. a documents search step (the cause of the largest one). 

        The code checks every table, column & value against allow-lists before anything runs.

2. **Table step.** The lookup is compiled to parameterised SQL with the user's access filter appended, and returns the matching tickets.
3. **Documents step.** The question is embedded (6 ms) and searched two ways: 
   1. vector similarity/semantic search over the chunks (with access check), and 
   2. BM25 keywords over the same set. 

          The two ranked lists are merged by reciprocal-rank fusion.

4. **Re-check.** Each hit's document is re-checked against the live access fields in SQLite, so a permission revoked a second ago is honoured even if the indexes have not caught up.
5. **Rerank (optional).** A cross-encoder re-scores the top ten passages for a better first result, at a cost of seconds.
6. **Answer.** The passages and table rows go to a local free model, which writes the answer and cites each claim's source.

## 2.3 Design principles

- **One source of truth, many projections.** SQLite owns documents, access and chunks. The vector store and keyword index are disposable projections that `reconcile()` can rebuild; they are never written first.
- **Access is enforced three times.** As a filter inside each search, as a filter appended to every table query, and as a live re-check before anything reaches the answer model.
- **Exactly-once effects on at-least-once delivery.** Every event is idempotent, every index write replaces a document's rows whole, and every step can be re-run.
- **Structure before statistics.** Chunks follow document structure; structured data is queried with SQL, not embedded.
- **Measure before you change.** A golden question set gates every model, chunker or index change.
