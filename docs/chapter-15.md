---
title: "15. Performance and resource utilisation"
nav_order: 16
---

# Chapter 15. Performance and resource utilisation

A search takes about 1.1 s at the median on a cool machine, and 93% of that is keyword search; a whole question (plan, search, answer) takes about 11–15 s, dominated by planning. On this hardware heat, not compute, is the binding resource: sustained work throttles the GPU to a tenth of its clock.

![One cooler for both processors makes heat the binding resource](assets/fig-17.svg)

The keyword leg is the largest share of a search, but the limit that shapes operations is heat: whatever runs on either processor warms both.

## 15.1 Where a search spends its time

Measured on 48 golden questions, live store with the IVF-PQ index, as the Group CEO, top 40, nothing else running:

| Stage | Median | p95 | Runs on |
| --- | --- | --- | --- |
| Question embedding | 8 ms | 18 ms | GPU |
| Vector leg (IVF-PQ) | 67 ms | 76 ms | CPU |
| Keyword leg (FTS5, BM25) | 994 ms | 1,458 ms | CPU |
| Fuse, access re-check, read text | 2 ms | 3 ms | CPU |
| **Whole search** | **1,071 ms** | **1,540 ms** |  |

The longer evaluation runs (570 questions back to back) gave a median of 1.6–1.7 s, because sustained load warms the machine. The next optimisation target is therefore the keyword leg, not the vector index.

## 15.2 Where a question spends its time

| Step | Typical time | Notes |
| --- | --- | --- |
| Plan (Claude Sonnet, two calls) | \~8 s median (9–11 s with a table step) | remote; a local 7B planner took 37–134 s when throttled |
| Table step | milliseconds to \~1 s | parameterised SQL with access filter |
| Search | 1.1–1.7 s | Section 15.1 |
| Rerank, optional | 5.5–7 s cool, 13–15 s under load | CPU, 16 threads |
| Answer (`llama3.2:3b`) | \~1.5 s cool, \~5 s throttled | GPU |

Planning is the largest share of user-perceived latency. Two mitigations follow from the design: show the plan as soon as it exists (the plan-review view already does), and start retrieval for the raw question while the plan is being written, keeping it if the plan's search query matches.

## 15.3 Resource use

| Resource | Idle | Indexing | Searching | Notes |
| --- | --- | --- | --- | --- |
| GPU (4 GB) | embedding model 274 MB resident | full load; throttles within a minute | 8 ms per question embedding | the answer model (2.0 GB) shares it |
| CPU (16 threads) | low | normalisation, chunking, SQLite | keyword and vector legs; reranker uses all threads | reranker under load averaged \~1 GHz |
| RAM (30 GB) | page cache | batches of 64 documents | vector store is memory-mapped; reranker \~0.6 GB | never the limit here |
| Disk | 3.9 GB SQLite, 8.9 GB vector store, 6.7 GB raw originals | grows with table versions | read-mostly | the live vectors are \~1.2 GB; the rest are old versions |

## 15.4 Thermals: the real limit

The laptop GPU idles at 76–81 °C and reaches 87 °C after about 20 seconds of full load; at 90 °C the driver pins its clock at 210 of 2,100 MHz. Embedding then falls from 60–70 to 11–17 chunks/s, and about 100 back-to-back answer calls went from 1.5 s to 5 s each. The CPU shares the cooler, so a parallel CPU job heat-soaks the GPU too.

Operating rules that came out of this:

- **One heavy job at a time.** Indexing, evaluation and reranking runs are never parallel.
- **Thermal guard for index-writing jobs.** Pause at 87 °C, resume at 75 °C. An overheating shutdown during a backfill once left the newest vector-store version as empty files (Chapter 16).
- **Watchdog for stalls.** Long jobs report progress, and a monitor flags a job that stops progressing.

In a data centre this chapter would look different: a server GPU at a sustained clock embeds the full corpus in a few hours and runs the reranker in tens of milliseconds.

## 15.5 Capacity at full corpus

| Quantity | First cohort (measured) | Full corpus (projected) |
| --- | --- | --- |
| Documents | 145,646 | 586,602 |
| Chunks and vectors | 365,623 | \~2.05M |
| Raw vectors (768 × float32) | 1.1 GB | \~6.3 GB |
| IVF-PQ index | 39 MB | \~200 MB |
| Exact vector search | \~590 ms | \~3.3 s |
| IVF-PQ vector search | 55–112 ms | well under 1 s (linear growth, 32× cheaper than exact) |
| Embedding time, this machine | 6 h 43 min | \~9 h at peak rate, \~38 h throttled |

The full-corpus projections are linear extrapolations from the measured cohort; keyword search will grow too and should be re-measured first.

## 15.6 Caching: where it would cut time and cost

Only one cache is in place: the models stay loaded between calls. Every other stage could be cached; what makes a cache safe is its key (what must match for a stored result to be reused) and its invalidation (what makes a stored result stale).

| Stage | What to cache | Saves | Stale when | In this build |
| --- | --- | --- | --- | --- |
| Model loading | Models kept in memory between calls | Seconds of load time on the first call | Never | Yes (Ollama `keep_alive`) |
| Planner prompt | The fixed part of the prompt (the \~12k-character catalog), via the provider's prompt caching | Part of the cost and time of every plan | The catalog changes | No |
| Planning | Question → plan | A frontier-model call per question (\~9–11 s, and the only per-query cost) | Tables or collections change | No |
| Question embedding | Question → vector | \~6 ms; worth it only when the embedder is busy indexing | The embedding model changes | No |
| Search results | Question + filters + user's access → passages | The \~1.7 s search | The index or permissions change | No |
| Reranking | (question, chunk) → score | 5–14 s when the reranker is on | The chunk changes | No |
| Final answer | Question + user's access + index version → answer | The whole pipeline | Any of the above | No |
| Similar-question cache | A reworded question → a stored answer | The whole pipeline for repeats in other words | As above, plus a wrong match returns a wrong answer | No |

**The plan cache comes first.** It removes the slowest step and the only per-query cost, and a plan holds no document text and no permissions, so one cached plan can serve every user who asks the same question.

**Access belongs in every key from search onward.** A cached answer or passage list keyed only on the question would hand one user's results to someone who may not see them, breaking the zero-leak requirement (R2). Keying on the user's access (division, departments, groups) still lets people with the same access share entries.
