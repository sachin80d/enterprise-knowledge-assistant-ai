"""Hybrid search as a given user (smoke test for the index and the access rules).

Usage: python -I scripts/index/search.py data "how do we rotate GPU node certs" --as aisha.patel@redwoodinference.com [-k 5]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from company_ai.index.chunking import CHUNKER_VERSION  # noqa: E402
from company_ai.index.embedding import OllamaEmbedder  # noqa: E402
from company_ai.retrieval.rerank import DEFAULT_MODEL, make_reranker  # noqa: E402
from company_ai.retrieval.retrieve import Retriever  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402
from company_ai.index.vector_index import VectorIndex  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("query")
ap.add_argument("--as", dest="user", required=True)
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--reranker", default="off", help=f"cross-encoder for the top 10 hits, e.g. {DEFAULT_MODEL} (default off, D49)")
args = ap.parse_args()
DATA = os.path.abspath(args.data)
store = DocStore(f"{DATA}/company.db")
emb = OllamaEmbedder()
rt = Retriever(store, VectorIndex(f"{DATA}/index", emb.name, emb.dims, CHUNKER_VERSION), emb,
               reranker=make_reranker(args.reranker))
for i, h in enumerate(rt.search(args.query, args.user, k=args.k), 1):
    print(f"{i}. [{h.get('rerank_score', h['score'])}] {h['division']}/{h['source_type']} {h['date'] or ''}  {h['title']}   via {'+'.join(h['via'])}")
    print(f"   {h['doc_id']}  ←  {h['source_ref']}")
    print("   " + h["text"][:240].replace("\n", " ") + ("…" if len(h["text"]) > 240 else ""))
