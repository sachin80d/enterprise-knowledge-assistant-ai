"""Retrieval eval through the live search path (Retriever.search): golden questions or their paraphrases (E33),
hybrid order or with the cross-encoder reranker (D49). Doc-level scores over the top 40 chunks, as in E18/E22.

    python -I scripts/eval/eval_retrieval.py data --set original|paraphrased [--reranker off|<model>] [--depth 10]
                                             [--out results.parquet] [--limit N]
                                             [--index data/index_ann --effort 1.0 --refine 50]   # ANN (E34)

Metrics: hit@k (any expected doc in the top k), recall@10 (share of expected docs in the top 10), MRR, per question
type. Runs as the Group CEO so access rules don't mask retrieval. Checkpoints to <out>.part and resumes from it.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import pandas as pd  # noqa: E402

from company_ai.index.chunking import CHUNKER_VERSION  # noqa: E402
from company_ai.index.embedding import OllamaEmbedder  # noqa: E402
from company_ai.index.vector_index import VectorIndex  # noqa: E402
from company_ai.retrieval.rerank import DEFAULT_DEPTH, make_reranker  # noqa: E402
from company_ai.retrieval.retrieve import Retriever  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402

USER = "ceo@inazuma.com"


def score_one(rt, question, expected):
    t = time.perf_counter()
    hits = rt.search(question, USER, k=40)
    ms = (time.perf_counter() - t) * 1000
    docs = list(dict.fromkeys(h["doc_id"] for h in hits))
    ranks = [docs.index(e) + 1 for e in expected if e in docs]
    row = {"ms": ms, "first_rank": min(ranks) if ranks else None}
    for k in (1, 5, 10):
        row[f"hit@{k}"] = any(r <= k for r in ranks)
    row["recall@10"] = sum(r <= 10 for r in ranks) / len(expected)
    row["rr"] = 1 / min(ranks) if ranks else 0.0  # reciprocal rank within the top 40
    return row


def summary(df):
    cols = ["hit@1", "hit@5", "hit@10", "recall@10", "rr"]
    out = df[cols].mean().rename({"rr": "MRR"}).round(3).to_dict()
    out["n"], out["p50_ms"] = len(df), round(df.ms.median())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--set", choices=["original", "paraphrased"], default="original")
    ap.add_argument("--reranker", default="off")
    ap.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--index", default=None, help="vector store directory (default <data>/index)")
    ap.add_argument("--nprobes", type=int, default=None, help="ANN only: clusters to probe")
    ap.add_argument("--refine", type=int, default=50, help="ANN only: re-score refine x k with full vectors")
    ap.add_argument("--effort", type=float, default=1.0, help="ANN only: search effort 0..1 (1 = every cluster)")
    a = ap.parse_args()
    ann = f"_ann-e{a.effort}r{a.refine}" if a.index else ""
    out = a.out or f"{a.data}/eval/retrieval_{a.set}_{a.reranker.split('/')[-1]}@{a.depth}{ann}.parquet"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    part = out + ".part"

    q = pd.read_parquet(f"{a.data}/unified/questions.parquet")
    q = q[q.expected_doc_ids.map(len) > 0].set_index("question_id")
    if a.set == "paraphrased":
        items = [(p["question_id"], p["question"]) for p in json.load(open("tests/retrieval_paraphrased.json"))]
    else:
        items = list(zip(q.index, q.question))
    items = items[:a.limit]

    store = DocStore(f"{a.data}/company.db")
    emb = OllamaEmbedder()
    rt = Retriever(store, VectorIndex(a.index or f"{a.data}/index", emb.name, emb.dims, CHUNKER_VERSION,
                                              nprobes=a.nprobes, refine_factor=a.refine, search_effort=a.effort), emb,
                   reranker=make_reranker(a.reranker), rerank_depth=a.depth)
    rows = json.load(open(part)) if os.path.exists(part) else []
    seen = {r["qid"] for r in rows}
    print(f"{a.set} / reranker {a.reranker} @{a.depth}: {len(seen)} done, {len(items) - len(seen)} to go", flush=True)
    t0 = time.time()
    for i, (qid, question) in enumerate(items, 1):
        if qid in seen:
            continue
        r = q.loc[qid]
        rows.append(dict(qid=qid, qtype=r.question_type, n_exp=len(r.expected_doc_ids),
                         **score_one(rt, question, list(r.expected_doc_ids))))
        if len(rows) % 20 == 0 or i == len(items):
            json.dump(rows, open(part + ".tmp", "w"))
            os.replace(part + ".tmp", part)
            print(f"  {len(rows)}/{len(items)}  {(time.time() - t0) / 60:.1f} min  "
                  f"last-20 p50 {pd.DataFrame(rows[-20:]).ms.median():.0f} ms", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out)
    os.remove(part) if os.path.exists(part) else None
    print("overall", summary(df))
    for t, g in df.groupby("qtype"):
        print(f"  {t:26s}", summary(g))
    print("saved", out)


if __name__ == "__main__":
    main()
