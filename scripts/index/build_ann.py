"""Build the IVF-PQ (ANN) index on the vector store (D50, E34).

    python -I scripts/index/build_ann.py data --index data/index_ann --copy-from data/index   # build on a copy
    python -I scripts/index/build_ann.py data --index data/index [--partitions N] [--sub-vectors M]

--copy-from writes the CURRENT version of the source table (no old versions) into a new store first, so the
live store is never touched while the index is evaluated. Building reads only the stored vectors: no
re-embedding. Defaults: ~sqrt(N) partitions, dims/8 sub-vectors (96 bytes per vector at 768-d).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from company_ai.index.chunking import CHUNKER_VERSION  # noqa: E402
from company_ai.index.embedding import OllamaEmbedder  # noqa: E402
from company_ai.index.vector_index import VectorIndex  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--index", required=True, help="vector store directory to build the index in")
ap.add_argument("--copy-from", default=None, help="copy the current table from this store first (must not exist yet)")
ap.add_argument("--partitions", type=int, default=None)
ap.add_argument("--sub-vectors", type=int, default=None)
a = ap.parse_args()

emb = OllamaEmbedder()  # only for the model name / dims; nothing is embedded


def store(path):
    return VectorIndex(path, emb.name, emb.dims, CHUNKER_VERSION)


if a.copy_from:
    if os.path.exists(a.index):
        sys.exit(f"{a.index} already exists; refusing to overwrite it")
    t = time.time()
    src = store(a.copy_from)
    rows = src.table.to_arrow()
    dst = store(a.index)
    for i in range(0, rows.num_rows, 50_000):
        dst.table.add(rows.slice(i, 50_000))
    dst.optimize()
    print(f"copied {dst.count():,} rows from {a.copy_from} in {time.time() - t:.0f} s", flush=True)

vx = store(a.index)
n = vx.count()
t = time.time()
vx.build_ann_index(a.partitions, a.sub_vectors)
idx = vx.ann_index()
print(f"built {idx.index_type} '{idx.name}' on {n:,} vectors in {time.time() - t:.0f} s", flush=True)
print(vx.table.index_stats(idx.name))
