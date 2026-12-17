---
title: "13. Evaluation methodology"
nav_order: 14
---

# Chapter 13. Evaluation methodology

Three evaluation sets gate changes: 570 golden retrieval questions with known source documents, the same 570 rewritten the way employees would phrase them, and 40 held-out planning questions with human-written plans. Every model, chunker, index or fusion change is run against them before it ships (R11).

![Every change runs through the shipped code against fixed question sets](assets/fig-14.svg)

The sets are stored once and reused, and every run goes through the same code the product uses, so a score is a statement about what ships rather than about a lab copy.

## 13.1 The golden retrieval set

The benchmark datasets ship 678 questions; 570 of them name the documents that answer them (all in Redwood, the largest division). Each has a type, which matters because systems fail differently on each:

| Type | Count | What it tests |
| --- | --- | --- |
| basic | 175 | one fact from one document |
| semantic | 125 | the same need in different words from the document |
| metadata | 100 | finding a document by who, when, where it was written |
| intra-document reasoning | 40 | combining parts of one document |
| project-related | 40 | questions about a named project |
| constrained | 30 | a fact under explicit conditions |
| completeness | 20 | every document on a topic, not just one |
| conflicting information | 20 | documents that disagree |
| miscellaneous | 20 | the rest |

## 13.2 The paraphrased set

The golden questions were written from the documents and reuse their names, dates and phrases, which flatters keyword search. Real users paraphrase. So each question was rewritten by a strong model that saw only the question, never the document or the answer, with rules: say it in your own words, avoid every distinctive multi-word phrase of the original, keep identifiers a person would really type (ticket ids, names, dates), keep every condition, add nothing. The expected documents stay those of the original question.

The result keeps on average 21% of the original's three-word phrases. It is written once and stored (`tests/retrieval_paraphrased.json`), so every later run compares like with like.

## 13.3 Metrics

Scoring is at the document level: the top 40 chunks are reduced to their distinct documents in rank order, and each question's expected documents are looked up in that list. For a question with expected set E and first expected rank r:

```latex
\text{hit@}k = \mathbb{1}[\, r \le k \,] \qquad \text{recall@}10 = \frac{|E \cap \text{top}_{10}|}{|E|} \qquad \text{MRR} = \frac{1}{N}\sum_{q=1}^{N} \frac{1}{r_q}
```

- **hit@1:** the first result is right. This is what a user feels most.
- **hit@10:** a right document is on the first page; the ceiling for any reranker of the top 10.
- **recall@10:** the share of all expected documents on the first page; matters for completeness questions.
- **MRR (mean reciprocal rank):** 1 for a first-place hit, 1/2 for second, 0 if not found in the top 40; one number that rewards ranking the right document high.
- **Latency p50 / p95:** per search, measured in the same run.

The scorer is deliberately small:

```python
def score_one(rt, question, expected):
    t = time.perf_counter()
    hits = rt.search(question, USER, k=40)            # the live search path, as the Group CEO
    ms = (time.perf_counter() - t) * 1000
    docs = list(dict.fromkeys(h["doc_id"] for h in hits))
    ranks = [docs.index(e) + 1 for e in expected if e in docs]
    row = {"ms": ms, "first_rank": min(ranks) if ranks else None}
    for k in (1, 5, 10):
        row[f"hit@{k}"] = any(r <= k for r in ranks)
    row["recall@10"] = sum(r <= 10 for r in ranks) / len(expected)
    row["rr"] = 1 / min(ranks) if ranks else 0.0
    return row
```

Runs go through the same `Retriever.search` the product uses, so an evaluation result is a statement about the shipped code, not a lab copy. They run as the Group CEO so access rules do not mask retrieval quality; access is tested separately (Chapter 5).

## 13.4 Comparing orderings fairly

To choose between rerankers or embedding models without re-indexing, the hybrid top 40 for every question was saved as a fixed pool (22,800 rows) and each method only reordered it. Same candidates, different order: the only thing measured is ranking quality. The pool's own ceiling (the expected document anywhere in the 40) was 0.918.

## 13.5 Planner evaluation

Forty planning questions were written before any tuning and kept out of it, each with a human plan. A run plans each question, executes its table steps, and scores the plan step by step against the human plan: route, table, aggregate, grouping, required filters, and that the lookup returns rows. Each question is run twice, because a model split across CPU and GPU can flip between right and wrong on the same input.

## 13.6 Approximate-index evaluation

The ANN benchmark runs the vector step alone for four users with different access, and compares each setting's top 40 with exact search's top 40 for the same user (recall@10 and @40 against exact), plus whether expected documents found by exact search are still found. Per-user runs are what exposed the narrow-access failure in Chapter 8.

## 13.7 Honest limits of these sets

- **Only Redwood questions have expected documents,** so Inazuma and Apex retrieval is not scored.
- **The index is a 25% cohort.** The Redwood haystack was about 14% of the full corpus; scores will drop as the haystack grows, and the gate must be re-run at full scale.
- **The retrieval set doubled as a development set.** Rerankers were chosen on it; the paraphrased set is the partial check against overfitting.
- **The questions are synthetic,** generated from the documents. A sample of real user questions, labelled after launch, is the next set to add.
