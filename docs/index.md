---
title: "Preface"
nav_order: 1
---

# Building an Enterprise RAG System: A Field Guide from One Real Build


Nov 14, 2026 · @Sachin

## Preface

This book teaches enterprise retrieval-augmented generation (RAG) by walking through one complete build: a "Company AI" that answers employees' questions over the documents, chats, tickets and records of three firms, while respecting who may see what. Every design choice, number and trade-off in it was taken from that build, its code, its evaluation runs and its incidents.

**Who it is for.** Engineers and architects who know what an embedding and an LLM are, and now need to build question answering over a large, messy, access-controlled corporate corpus. No prior RAG system is assumed; each concept is introduced where it is first needed.

**How to read it.** The book descends in three passes:

1. **Overview** (Chapters 1–2): the problem, the acceptance criteria, and the system at 10,000 feet.
2. **High-level design** (Chapter 3): the components, stores and data flows, and why each technology was chosen.
3. **Low-level design** (Chapters 4–12): one stage per chapter, from ingestion to the written answer, each with its code, its trade-offs and its measured cost.

Chapters 13–15 then measure the system against its acceptance criteria: retrieval quality, planner quality, latency and resource use. Chapters 16–18 cover operations, scaling to 100M chunks, and the lessons that carry over to other builds.

**The constraints behind every decision -** The build had to be local and free to run: open-weights models and embedded databases, all of it on one laptop-class machine with a 16-thread CPU, 30 GB of RAM and a 4 GB GPU (so 7B parameters is the largest local model). The one exception is the query planner, which defaults to a frontier model (Claude Sonnet) because local models planned poorly; a fully local planner stays selectable (Chapter 11). These limits are tighter than most enterprises face, which makes the trade-offs visible: every millisecond and every gigabyte had to be earned.

**How the system works, in brief -** Multisource/Multimodal documents streaming through various connectors is normalised into one SQLite database, the single source of truth, side by side enqueuing index work to a background indexer. The indexer, chunks each document by its structure, embeds the chunks on the GPU and writes them to a LanceDB vector store (with an IVF-PQ index) and also write to a an FTS5 keyword index, both carrying copies of the access-control fields. Writing to vector store and keyword store provides hybrid search capability. 

At question time a planner turns the question into steps: table lookups over structured data and a document lookup using hybrid document search (symantic search + keyword search). The search fuses vector and keyword results with reciprocal-rank fusion, re-checks user-access-controls live against the source of truth, optionally reranks with a cross-encoder, and hands the passages to a local model that answers back in natural language along with citations.

**Realistic resources and timelines -** This build took one engineer three days on benchmark data. A production deployment must also account for unknown production scenarios, changing client requirements, communication delays, procurement lead times, data peculiarities, multiple stakeholders, user acceptance testing (UAT) and sign-off, resource availability and ongoing maintenance, so plan for at least two engineers plus a part-time tech lead or architect who owns the qualities that cut across the system (consistency, fault tolerance, SLAs, security, evaluation gates, observability) and about 3–4 months to launch from this prototype, even with AI coding agents. Most of the effort goes into data engineering (connectors, permission mapping, data quality), user acceptance testing, and re-tuning the system/indexes/data on real data (such as increasing embedding's dimensionality based on documents' nuances); requirement clarification and approvals cost mostly calendar time. Details: 19. Team and timeline.

**What this book does not cover.** The build is a prototype on one machine, so several things a production deployment needs are named here but not designed or built:

- **External security:** network exposure, TLS, secrets management, rate limiting, penetration testing, and defences against instructions hidden in documents (prompt injection). The book covers access control inside the system (Chapter 5), not the perimeter around it.
- **Observability:** metrics, tracing, dashboards and alerting. Chapter 16 lists what to watch; nothing collects or alerts on it yet beyond the playground's per-stage timings.
- **Availability and recovery:** high availability, backups and disaster recovery beyond rolling the vector store back to the source of truth.
- **Delivery:** deployment pipelines (CI/CD), environments and release management.
- **Audit and compliance:** a log of who asked what and saw which document, retention periods, and handling of personal data.
- **Load:** testing at real concurrency (Chapter 17 plans it; it has not been run).
- **Answer quality at scale:** answer faithfulness and correctness are scored on a 50-question sample (Chapter 14.3), not yet on the full question set or at production volume.
- **Data residency for planning:** the default planner is a frontier model, so question text (not documents) leaves the machine; a deployment must clear that with the client or switch to the local planner (Chapter 11).

Chapter 19's plan covers sign-on, deployment, monitoring and backups; the rest needs scoping with the client's security and operations teams before go-live.

**Conventions -** Code snippets are taken from the project and trimmed for reading; paths are relative to the project root. Measured numbers carry the experiment that produced them (E1, E2 …) and design decisions their record (D1, D2 …), as in the project's design log.
