---
title: "10. Reranking"
nav_order: 11
---

# Chapter 10. Reranking

A cross-encoder reranker re-scores the top 10 fused passages by reading the question and each passage together. On paraphrased questions it raised hit@1 from 0.609 to 0.689 and semantic hit@1 from 0.296 to 0.448, but it adds 8–12 seconds per search on this CPU, so it ships as an option, off by default.

## 10.1 Bi-encoder versus cross-encoder

The embedding model is a **bi-encoder**: question and passage are encoded separately into vectors and compared by cosine. That is what makes it fast, since passages are embedded once at index time, but it means the model never sees the question and the passage at the same time. A **cross-encoder** takes the pair as one input, so every question word attends to every passage word, and it outputs a single relevance score. It judges meaning far better, but nothing can be precomputed: every candidate costs a full model pass at query time. (Late-interaction models such as ColBERT sit between the two.)

The usual pattern follows: retrieve broadly with cheap legs, then rerank a short list with the expensive model.

![A cross-encoder reads question and passage together, so it runs only on a short list](assets/fig-11.svg)

The bi-encoder's passage vectors are made once, so a search costs one encoding; the cross-encoder must read every candidate with the question, which is why it only reorders the top 10.

## 10.2 Choosing the model and depth

The candidates were compared on the same pools: the hybrid top 40 for each of the 570 questions, reordered by each method, so only the ordering differed.

| Ordering | hit@1 | hit@10 | MRR | semantic hit@1 | added time (16 CPU threads) |
| --- | --- | --- | --- | --- | --- |
| Hybrid (no reranker) | 0.632 | 0.851 | 0.709 | 0.248 | none |
| MiniLM-L12, top 40 | 0.693 | 0.874 | 0.754 | 0.296 | \~4.7 s |
| bge-reranker-base, top 40 | 0.688 | 0.884 | 0.761 | 0.384 | \~12.7 s |
| bge-reranker-v2-m3 (int8), top 40 | **0.744** | **0.904** | **0.803** | **0.496** | \~22 s |
| bge-reranker-v2-m3 (int8), top 10 | 0.735 | 0.851 | 0.783 | 0.400 | \~5.5 s |
| bge-reranker-v2-m3 (int8), top 20 | 0.742 | 0.870 | 0.794 | 0.456 | \~11 s |

Most of the hit@1 gain comes from reordering the top 10; reranking deeper mainly lifts hit@10 and paraphrased questions, at linear cost. The choice was `bge-reranker-v2-m3` (int8 ONNX, CPU) at depth 10. Two alternatives were rejected: a better embedding model (`bge-m3`) beat the current one dense-to-dense by 8 points of hit@1 but still trailed today's hybrid and would have meant re-embedding everything on a heat-limited GPU.

## 10.3 Implementation

The reranker scores exactly what was embedded (header plus chunk text), so live scores match the offline measurements. Only the top `depth` hits are reordered; the rest keep hybrid order.

```python
class CrossEncoderReranker:
    def __init__(self, model="BAAI/bge-reranker-v2-m3-int8", cache_dir=MODELS_DIR, threads=None):
        self.name, self.cache_dir, self.threads = model, cache_dir, threads or os.cpu_count()
        self._ce = None

    def _model(self):
        if self._ce is None:   # loaded on first use: ~0.6 GB in RAM
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._ce = TextCrossEncoder(self.name, cache_dir=self.cache_dir, threads=self.threads, cuda=False)
        return self._ce

    def score(self, query, passages):
        return [float(s) for s in self._model().rerank(query, passages, batch_size=16)]

# in Retriever
def rerank(self, query, hits):
    top, rest = hits[:self.rerank_depth], hits[self.rerank_depth:]
    scores = self.reranker.score(query, [f"{header(h)}\n\n{h['text']}" for h in top])
    for h, s in zip(top, scores):
        h["rerank_score"] = s
    return sorted(top, key=lambda h: h["rerank_score"], reverse=True) + rest
```

It is switched on with `--reranker BAAI/bge-reranker-v2-m3-int8` (or an environment variable) and off by default. The model files (561 MB) live with the project's data, never under `/tmp`.

## 10.4 Measured in the live search path

| Question set | Reranker | hit@1 | MRR | semantic hit@1 | hit@10 | search p50 |
| --- | --- | --- | --- | --- | --- | --- |
| Original wording | off | 0.632 | 0.709 | 0.248 | 0.851 | 1.8 s |
| Original wording | on, top 10 | **0.744** | **0.787** | **0.408** | 0.851 | 9.7 s |
| Paraphrased | off | 0.609 | 0.685 | 0.296 | 0.832 | 2.1 s |
| Paraphrased | on, top 10 | **0.689** | **0.744** | **0.448** | 0.832 | 14.1 s |

- **It helps exactly where users hurt.** On paraphrased questions, 85 questions gained a correct first result and 39 lost one. Per type, basic questions went from 0.697 to 0.863 hit@1 on original wording; metadata questions gained nothing.
- **It cannot fix recall.** hit@10 is unchanged by construction at depth 10: if the right document is not in the top 10, reordering cannot bring it in.
- **Latency is the price, and heat makes it worse.** About 7 s per search on a cool machine became 13–15 s under sustained load, when the CPU averaged about 1 GHz.

## 10.5 Decision and the options to bring it back by default

Relevance matters more than speed to this client, but a 10–14 s search makes users give up, so the reranker is optional and the results are published both ways. Ways to make it the default:

- **Run it on a GPU.** Cross-encoders batch well; on a data-centre GPU, ten passages take tens of milliseconds.
- **Shorter passages.** Cost grows with passage length; scoring a window around the matched terms instead of the whole chunk cuts it.
- **Speculative retrieval.** With a remote planner, retrieval and reranking for the raw question can start while the plan is being written, and are kept when the plan's search query matches.
- **Depth by question type.** Rerank only when the fused scores are close, or only for questions the planner marks as descriptive.
