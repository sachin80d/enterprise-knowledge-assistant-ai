---
title: "14. Results against the acceptance criteria"
nav_order: 15
---

# Chapter 14. Results against the acceptance criteria

Retrieval puts a right document first for 63% of golden questions and 61% of paraphrased ones, and on the first page for 85% and 83%, in about 1.7 s per search; the optional reranker lifts the first-result rate to 74% and 69% at 10–14 s. Eight of the eleven requirements are met; access control, data locality and per-query cost are met by mechanism but each carries an open item.

![Eight of eleven requirements are met; the open items are an audit and the planner](assets/fig-15.svg)

Every partly-met item has a named next step, listed in 14.5; none of them is a missing mechanism.

## 14.1 Retrieval quality

| Configuration | hit@1 | hit@5 | hit@10 | recall@10 | MRR | search p50 |
| --- | --- | --- | --- | --- | --- | --- |
| Original wording, hybrid | 0.632 | 0.812 | 0.851 | 0.827 | 0.709 | 1.66 s |
| Original wording, + reranker | 0.744 | 0.830 | 0.851 | 0.827 | 0.787 | 9.7 s |
| Paraphrased, hybrid | 0.609 | 0.779 | 0.832 | 0.800 | 0.685 | 1.64 s |
| Paraphrased, + reranker | 0.689 | 0.811 | 0.832 | 0.800 | 0.744 | 14.1 s |

Hybrid latencies are with the IVF-PQ index (Chapter 8), which left every quality metric unchanged; reranker latencies are from runs under sustained load.

![The reranker lifts semantic questions most, from 0.30 to 0.45 hit@1](assets/fig-16.svg)

The weak spots are clear. **Semantic** questions (the same need in other words) are the hardest for hybrid search and gain most from the reranker. **Metadata** questions ("the email Priya sent about the renewal in March") gain nothing from reranking: they need filters on author and date, which is planner work, not ranking work. **Completeness** questions lose a little at hit@1 with the reranker, and their recall@10 stays low (0.43 paraphrased) because they ask for every document on a topic. About 8% of questions have no expected document anywhere in the top 40, which no reordering can fix.

## 14.2 Planner quality

With Claude Sonnet as the planner, 35 of 40 held-out questions got the right plan in both of two runs (36 in one), with one question flipping between runs; the two real errors (a maximum returned as a number when a later step needed the record) were then fixed in code. Local models scored 0–3 of 5–6 on the smaller phrasing set. Planner quality is acceptable only with the frontier planner.

## 14.3 Answer quality

A judge model (Claude Sonnet) scores each answer two ways (E35). **Faithfulness** is the share of the answer's factual claims that the passages given to the answer model support; the judge never sees the golden answer, so a claim that is true but not in the passages counts against it. **Correctness** compares the answer with the golden answer. The run used a fixed 50-question sample spread over the question types, with llama3.2:3b answering, Sonnet planning and no reranker; it took 17 minutes.

| Measure | Result |
| --- | --- |
| Answer claims supported by the passages | 84% |
| Answers with no unsupported claim | 67% |
| Correct | 38% |
| Partly correct | 22% |
| Wrong | 30% |
| "Not stated in the documents" | 10% |
| Right document among the passages | 80% |

Retrieval sets the ceiling: none of the 10 questions whose document was not retrieved got a correct answer (5 said "not stated"). Of the 40 where it was retrieved, 19 were correct, 10 partly correct and 11 wrong; those 11 are the answer model's share of the errors. Basic factual questions do best (77% correct, 98% of claims supported). Semantic and metadata questions do worst, mostly because their document was not found (46% and 67% of the time it was).

The same command re-runs the sample after any change (model, prompt, index setting), so a regression shows up as a lower score against this baseline.

## 14.4 Verdicts

| ID | Criterion | Verdict | Evidence |
| --- | --- | --- | --- |
| R1 | One endpoint searches every division | Met | one document model and one index; division is a filter column |
| R2 | Zero leaks, including just after an access change | Partly met | three-layer enforcement; tests pass for revoke-before-reindex, delete and access-only change; a corpus-wide per-user audit has not been run |
| R3 | No document text or embedding leaves the node | Partly met | true for retrieval and answers; the default planner sends question text (not documents) off the node; the local planner keeps everything on it |
| R4 | No per-query vendor cost | Partly met | none for retrieval and answers; the frontier planner costs per question |
| R5 | Changes searchable within minutes | Met | outbox-driven indexer polling every few seconds; a batch embeds in seconds; change-to-searchable time has not been measured as a distribution |
| R6 | Deleted text unrecoverable | Met | delete purges body and chunks in one transaction; priority-0 job removes vectors and keywords; tested |
| R7 | Re-running any step is safe | Met | stop at event 5,000 and resume exact; full second replay changed nothing; a corrupted vector-store version after a power loss was recovered from the previous version |
| R8 | Every hit points to its original | Met | `source_ref` on every document; citation chips open it |
| R9 | Searching an id returns that record | Met | FTS5 phrase search finds ids such as `INT-1000001` |
| R10 | New embedding model built beside the old | Met | one vector table per (model, chunker version); switch after evaluation |
| R11 | An evaluation set gates releases | Met | golden, paraphrased and planner sets run through the shipped code |
| User | Relevance: right document first and on the first page | Partly met | hit@1 0.61–0.63 (0.69–0.74 with reranker), hit@10 0.83–0.85; a pass threshold has not been agreed with the client |
| User | Responsiveness: search in about two seconds | Met | search p50 1.66 s; the reranker, at 10–14 s, is optional |
| User | Honesty: answers only from what was found | Partly met | numbers and yes/no verdicts enforced in code; 84% of answer claims supported by the passages on a 50-question sample (14.3); a third of answers carry at least one unsupported claim |
| User | Plans the question correctly | Partly met | 35/40 held-out with the frontier planner; local planners 0–3 of 5–6 |

## 14.5 What would move the verdicts

- **R2:** search as every user over a sample of questions and check every hit against the source tool's permissions.
- **R3 and R4:** a local planner of frontier quality, which on this hardware means a larger GPU, or accept the frontier planner by policy.
- **Relevance:** agree a threshold with the client (for example hit@10 ≥ 0.85 on paraphrased questions), then re-run at full corpus scale, where scores will fall as the haystack grows.
- **Honesty:** a larger answer model (11 of the 40 answers whose document was found were still wrong), then the answer evaluation over all 570 questions.
