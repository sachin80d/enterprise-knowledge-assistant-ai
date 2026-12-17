---
title: "16. Operations"
nav_order: 17
---

# Chapter 16. Operations

Seven incidents occurred during the build; five are fixed and two (heat-limited throughput and query latency during bulk indexing) are managed by operating rules. Every one was a systems problem (drivers, heat, ids, consistency windows), not a model problem, which is typical of enterprise RAG.

![One continuous job and four scheduled ones keep the indexes current](assets/fig-18.svg)

Only the outbox drain runs all the time; the rest are scheduled or triggered, and each has a signal in the watch list that shows when it has fallen behind.

## 16.1 Incident log

| ID | Date | Severity | Symptom | Root cause | Fix and prevention | Status |
| --- | --- | --- | --- | --- | --- | --- |
| INC-7 | 2026-11-07 | Sev-2 | Node powered off mid-backfill (79,168 of 119,176 documents); every vector-store open then failed | Thermal shutdown during a LanceDB commit left its newest version as three empty files | Empty files quarantined, rolled back one version (308,627 rows, equal to the SQLite chunk map), backfill resumed; thermal guard at 87 °C | Fixed |
| INC-6 | 2026-11-07 | Sev-3 | Search p50 2.4 s during bulk indexing | Query embeddings queued behind 32-chunk indexing batches in one model server | Planned: separate online model instance or priority lane; meanwhile bulk runs and interactive use are kept apart | Open |
| INC-5 | 2026-11-07 | Sev-3 | Embedding fell from \~60 to \~12 chunks/s within two minutes | GPU at 90 °C, clock 210 of 2,100 MHz; cooler shared with a busy CPU | One heavy job at a time, thermal guard, GPU temperature and clock watched | Open |
| INC-4 | 2026-11-07 | Sev-2 | About 31.6k document ids depended on row order in exported files | Ids derived from file position | Normaliser v4 uses record keys; 3,562 ids migrated through the normal event path; verified by a clean rebuild and diff | Fixed |
| INC-3 | 2026-11-04 | Sev-2 | Wrong snippet possible right after an edit | Body replaced at ingest; chunk offsets updated only at re-index | Version check at query time; stale chunks relocated by content hash or dropped; regression test | Fixed |
| INC-2 | 2026-11-04 | Sev-3 | Access-only changes triggered full re-embeds | Free-form metadata was part of the content hash | Metadata removed from the hash; new `meta_updated` outcome | Fixed |
| INC-1 | 2026-09-25 | Sev-1 | Embedding under 1 chunk/s; chat requests timed out | Model server needed a newer GPU driver and silently fell back to a software device | Driver upgraded, verified by benchmark | Fixed |

Two lessons generalise. **Write paths must survive power loss at any instant**: SQLite in WAL mode came through intact, the vector store did not, and the source-of-truth design meant the vector store could be rolled back and reconciled rather than rebuilt. **Silent fallbacks are the worst failures**: the model server ran at a hundredth of its speed without an error, so throughput is now measured, not assumed.

## 16.2 Keeping the indexes current

| Task | When | What it does |
| --- | --- | --- |
| Drain the outbox | continuously (`indexer.py --watch 5`) | applies access and delete jobs first, then content jobs |
| `optimize()` on the vector store | at most every 10 minutes, only after writes | merges small files, drops old versions, adds new rows to the IVF-PQ index |
| `reconcile()` | after bulk loads and periodically | finds documents not indexed, or indexed at an old version, model, chunker or access hash |
| IVF-PQ rebuild | after \~20–30% growth or a new firm | retrains clusters and codebooks; accepted only if recall checks pass |
| Old version clean-up | periodically | the vector store keeps every table version (8.9 GB on disk for \~1.2 GB of live vectors); old versions should be pruned |
| Dead-letter review | daily | events that failed validation or normalisation, kept with their raw payload for replay |

One gap found late: the always-on indexer never called `optimize()`, because it ran only after a loop that never ends in watch mode. Small files accumulated, and with an index, new rows would have stayed unindexed for good. It now optimises on a timer after writes, and on shutdown.

## 16.3 What to monitor

- **Freshness:** outbox depth and the age of the oldest pending job (R5); documents reported by `reconcile()`.
- **Correctness:** dead letters per hour; unindexed rows in the vector index; chunk map rows against vector rows.
- **Latency:** p50 and p95 per search stage (the playground already records them); plan and answer times separately.
- **Quality:** the golden and paraphrased sets re-run on every model, chunker, index or prompt change, with the scores stored.
- **Hardware:** GPU temperature and clock, CPU frequency; a throttled machine looks like a slow algorithm.

## 16.4 Runbook notes

- **Restart readers after index changes.** A running process keeps reading the vector-store version it opened at start-up, so building or rebuilding the index, or a large re-index, needs a playground restart.
- **Evaluate on a copy.** New index settings and models are built and measured on a copy of the store; the live store is written only after the copy passes.
- **Never test destructively against live data.** Tests use temporary stores; benchmarks read the live store but do not write to it.

## 16.5 Production layout and the monitoring stack

The prototype runs as processes on one machine. In production each box below becomes a container, scheduled by an orchestrator, with the monitoring stack running beside the pipeline rather than inside it.

![In production the pipeline runs as containers, watched by a monitoring stack](assets/fig-19.svg)

What each monitoring part is for:

| Part | Collects or shows | What it answers here |
| --- | --- | --- |
| Metrics (Prometheus) | Numbers sampled over time: request rate, latency per stage, outbox backlog, GPU temperature | Is search slower than yesterday? Is the indexer falling behind? |
| Dashboards (Grafana) | Charts over the metrics | One screen per audience: operations, the client, the team |
| Tracing (OpenTelemetry, Jaeger) | One question followed through every stage, with each stage's time | Why did this one question take 40 seconds? |
| Logs (Loki) | Every service's log lines, searchable in one place | What did the planner return for this question? |
| Alerts (Alertmanager) | Rules over the metrics that page someone | Outbox older than 10 minutes, GPU over its thermal limit, error rate rising |
| Stage timings (built) | The playground's per-stage timings for each question | Today's stand-in for tracing |
| Quality evals (built) | Retrieval and answer scores on fixed question sets (Chapters 13 and 14) | Did a change make answers worse? |

The tool names are common open-source choices, not requirements; a managed equivalent from the client's cloud does the same jobs. Only the last two rows exist in this build (see the Preface, What this book does not cover).
