"""E34: vector search alone, exact scan vs IVF-PQ at several settings, on the same store (D50).

    python -I scripts/eval/bench_ann.py data --index data/index_ann [--limit N] [--configs 20:0,20:10,...]

For every golden question (original + paraphrased wording) and every test user, runs the vector leg exactly
as Retriever.vector_hits does (k=40, the user's ACL filter as a prefilter) and compares the ANN top 40 with the
exact top 40 of the same store: recall@10 / recall@40 (share of the exact chunks found), how many results came
back, latency p50 / p95, and `kept`: of the questions where the exact top 40 holds an expected document, the share
where the ANN top 40 still does (for a filtered user, most questions are about documents they cannot see, so
chunk recall there compares near-random neighbours; `kept` counts only what matters to them). Users: the Group CEO (no filter) plus one ordinary employee per firm (filtered).

Question vectors are embedded once and cached in data/eval/qvec_<set>.npy.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from company_ai.core.access import lance_filter, user_from_email  # noqa: E402
from company_ai.index.chunking import CHUNKER_VERSION  # noqa: E402
from company_ai.index.embedding import OllamaEmbedder  # noqa: E402
from company_ai.index.vector_index import VectorIndex  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402

K = 40


def questions(data):
    q = pd.read_parquet(f"{data}/unified/questions.parquet")
    q = q[q.expected_doc_ids.map(len) > 0]
    exp = dict(zip(q.question_id, q.expected_doc_ids.map(set)))
    para = json.load(open("tests/retrieval_paraphrased.json"))
    return ({"original": list(q.question), "paraphrased": [p["question"] for p in para]},
            {"original": [exp[i] for i in q.question_id], "paraphrased": [exp[p["question_id"]] for p in para]})


def vectors(data, emb, sets):
    out = {}
    for name, qs in sets.items():
        path = f"{data}/eval/qvec_{name}.npy"
        if os.path.exists(path) and len(np.load(path)) == len(qs):
            out[name] = np.load(path)
        else:
            out[name] = np.array([emb.embed_query(t) for t in qs], dtype=np.float32)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, out[name])
    return out


def test_users(store):
    """Group CEO + per firm, an active employee of that firm's smallest department (fewest visible docs)."""
    users = ["ceo@inazuma.com"]
    for div in ("redwood", "apex", "inazuma"):
        row = store.db.execute(
            "SELECT e.email FROM employees e JOIN (SELECT department, count(*) n FROM employees WHERE division=? "
            "AND is_active=1 AND department NOT IN ('Management') GROUP BY department) d USING (department) "
            "WHERE e.division=? AND e.is_active=1 ORDER BY d.n, e.email LIMIT 1", (div, div)).fetchone()
        if row:
            users.append(row[0])
    return [user_from_email(store, u) for u in users]


def run(vx, vecs, where):
    ids, docs, ms = [], [], []
    for v in vecs:
        t = time.perf_counter()
        hits = vx.search(v, K, where)
        ms.append((time.perf_counter() - t) * 1000)
        ids.append([h["chunk_id"] for h in hits])
        docs.append({h["doc_id"] for h in hits})
    return ids, docs, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--index", required=True)
    ap.add_argument("--configs", default="10:0,20:0,20:10,50:0,50:10,100:10",
                    help="nprobes:refine_factor pairs (refine 0 = none), or eE:refine for search effort E (e.g. e1:50)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"{a.data}/eval/ann_bench.parquet"

    emb = OllamaEmbedder()
    sets, expected = questions(a.data)
    sets = {k: v[:a.limit] for k, v in sets.items()}
    vecs = vectors(a.data, emb, sets) if not a.limit else {k: np.array([emb.embed_query(t) for t in v], dtype=np.float32)
                                                           for k, v in sets.items()}
    store = DocStore(f"{a.data}/company.db")
    users = test_users(store)
    exact = VectorIndex(a.index, emb.name, emb.dims, CHUNKER_VERSION, exact=True)
    print(f"store {a.index}: {exact.count():,} vectors, ANN index: {exact.ann_index()}", flush=True)
    for u in users:
        f = lance_filter(u)
        n = exact.table.count_rows(f) if f else exact.count()
        print(f"  user {u.email} ({u.division}/{u.department}): {n:,} visible vectors", flush=True)

    rows = []
    for u in users:
        where = lance_filter(u)
        for s, V in vecs.items():
            exact.search(V[0], K, where)  # warm
            truth, tdocs, ms = run(exact, V, where)
            found = [bool(d & e) for d, e in zip(tdocs, expected[s])]
            rows += [dict(user=u.email, set=s, config="exact", qi=i, ms=m, n=len(t), r10=1.0, r40=1.0,
                          found=f, kept=f) for i, (t, m, f) in enumerate(zip(truth, ms, found))]
            print(f"  {u.email:32s} {s:11s} exact          p50 {np.median(ms):6.0f} ms", flush=True)
            for c in a.configs.split(","):
                p, rf = c.split(":")
                rf = int(rf)
                eff = float(p[1:]) if p.startswith("e") else None
                npb = None if eff is not None else int(p)
                vx = VectorIndex(a.index, emb.name, emb.dims, CHUNKER_VERSION, nprobes=npb, refine_factor=rf or None,
                                 search_effort=eff)
                vx.search(V[0], K, where)
                got, gdocs, ms = run(vx, V, where)
                for i, (g, t, m) in enumerate(zip(got, truth, ms)):
                    f = found[i]
                    rows.append(dict(user=u.email, set=s, config=f"effort {eff}, refine {rf or '-'}" if eff is not None else f"nprobes {npb}, refine {rf or '-'}", qi=i, ms=m,
                                     n=len(g), r10=len(set(g[:10]) & set(t[:10])) / max(len(t[:10]), 1),
                                     r40=len(set(g) & set(t)) / max(len(t), 1),
                                     found=f, kept=f and bool(gdocs[i] & expected[s][i])))
                d = pd.DataFrame(rows[-len(V):])
                print(f"  {u.email:32s} {s:11s} {c:14s} p50 {d.ms.median():6.1f} ms  recall@10 {d.r10.mean():.3f}"
                      f"  recall@40 {d.r40.mean():.3f}  kept {d.kept.sum()}/{d.found.sum()}  short {int((d.n < K).sum())}",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out)
    g = df.groupby(["config", "user"], sort=False).agg(p50=("ms", "median"), p95=("ms", lambda x: x.quantile(.95)),
                                                     r10=("r10", "mean"), r40=("r40", "mean"),
                                                     short=("n", lambda x: int((x < K).sum())),
                                                     found=("found", "sum"), kept=("kept", "sum"))
    g["kept_share"] = g.kept / g.found.clip(lower=1)
    print(g.round(3).to_string())
    print("saved", out)


if __name__ == "__main__":
    main()
