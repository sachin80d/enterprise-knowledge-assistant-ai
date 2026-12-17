---
title: "9. Keyword search and hybrid fusion"
nav_order: 10
---

# Chapter 9. Keyword search and hybrid fusion

Keyword search is not a fallback here: on the golden set it was the stronger leg, and dropping it would cut hit@10 from 0.851 to 0.704. The system runs both legs as the asking user and merges them with reciprocal-rank fusion (RRF), which needs no score calibration between them.

![Two legs fail on different questions, so their ranks are fused](assets/fig-10.svg)

A chunk found by both legs collects two shares of the fused score and rises; the survivors are re-checked against live access and their text is read from the current body.

## 9.1 Why two legs

Embeddings capture meaning but blur exact tokens: a ticket number, a SKU or an error code is just another string to them. BM25 matches exact tokens and weighs rare ones highly, but misses paraphrase. The two fail on different questions, which is what makes fusion pay. Measured on the 570 golden questions as the Group CEO, top 40 per leg:

| Leg | hit@1 | hit@10 | recall@10 | MRR | expected doc not in top 40 |
| --- | --- | --- | --- | --- | --- |
| Vector only | 0.509 | 0.704 | 0.672 | 0.575 | 22.1% |
| Keyword only | **0.681** | 0.837 | 0.815 | **0.732** | 9.3% |
| Hybrid (RRF, k = 60) | 0.632 | **0.851** | **0.827** | 0.709 | **8.2%** |

In the top 10, both legs found the right document for 379 questions, keyword alone for 98, vector alone for 22, neither for 71. Two cautions: these golden questions were written from the documents and reuse their wording, which favours keywords (Chapter 13 adds a paraphrased set), and equal-weight fusion lowered rank-1 accuracy below keyword alone (0.632 against 0.681), a sign the fusion weights deserve tuning.

## 9.2 The keyword leg

SQLite FTS5 indexes the chunk text contentlessly: the index holds tokens and positions, the text stays in the body. Free text is turned into a safe query of quoted, OR-ed tokens, so a hyphenated id such as `INT-1000001` becomes a phrase and user input can never inject FTS syntax:

```python
TOKEN = re.compile(r"[\w][\w\-./]*", re.UNICODE)

def fts_query(text):
    """Free text -> safe FTS5 query: each token quoted (hyphenated IDs become phrases), OR-ed together."""
    toks = [t.strip(".-/") for t in TOKEN.findall(text)]
    toks = list(dict.fromkeys(t for t in toks if len(t) > 1))
    return " OR ".join('"' + t.replace('"', '') + '"' for t in toks)
```

The search joins the documents table so the same access filter, time window and source filter apply, and ranks by BM25:

```sql
SELECT c.chunk_id FROM chunks_fts
  JOIN chunks c ON c.chunk_rowid = chunks_fts.rowid
  JOIN documents d ON d.doc_id = c.doc_id
 WHERE chunks_fts MATCH ? AND <access filter> [AND date window] [AND sources]
 ORDER BY bm25(chunks_fts) LIMIT 40
```

## 9.3 Reciprocal-rank fusion

Vector distances and BM25 scores live on different scales, and calibrating them is fragile. RRF ignores the scores and uses only ranks: each leg contributes 1 / (k + rank) for every chunk it returns, with k = 60.

```python
RRF_K = 60

def _fuse(self, query, user, legs, k):
    scores, via = {}, {}
    for leg, hits in legs.items():
        for rank, cid in enumerate(hits):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            via.setdefault(cid, []).append(leg)
    ranked = sorted(scores, key=scores.get, reverse=True)
    ...   # then: live access re-check, version check, read text by offsets (Chapter 5)
```

A chunk found by both legs outranks one found by either alone at a similar rank; `via` records which legs found it, which the playground shows and which helps error analysis.

## 9.4 Hydration and stale offsets

After fusion each surviving chunk's text is cut from the current body by its offsets. If the document was edited after indexing, the stored offsets belong to the old version, so the fusion step compares versions and, on a mismatch, re-chunks the current body and finds the chunk by its content hash; a chunk whose content no longer exists is dropped. Without this check an edited document could return a shifted, wrong snippet for the minutes before re-indexing.

## 9.5 Cost

| Stage | Typical time at 366k chunks |
| --- | --- |
| Query embedding (GPU) | 6 ms |
| Vector leg, IVF-PQ | 55–112 ms (exact: 290–590 ms) |
| Keyword leg, FTS5 | 0.6–1.0 s (median 994 ms in a 48-question run) |
| Fuse, access re-check, read text | about 2 ms |

The keyword leg is now the slowest part of retrieval. Its cost comes from OR-ing every question token over 366k chunks; restricting it to collections chosen by the planner, dropping very common tokens, or an `optimize` merge of the FTS5 segments are the next levers.
