"""Cross-encoder reranker (D49): re-scores the top hybrid hits by reading the question and each passage together.

Hybrid search (vector + keyword, RRF) finds good candidates but orders paraphrased questions badly (E18: semantic
hit@1 0.248). A cross-encoder reads question and passage jointly, so it judges meaning rather than shared words or
vector closeness. E22 measured bge-reranker-v2-m3 (int8 ONNX, CPU) on the top 10: hit@1 0.632 -> 0.735, semantic
hit@1 0.248 -> 0.400, about 5.5 s per question on 16 threads.

The passage scored is the chunk exactly as it was embedded: the context header (title · source · category · date)
plus the chunk text, so live scores match the E22 measurements.

Runs on the CPU (onnxruntime via fastembed); model files live in data/models/ (not in git), never under /tmp.
"""
import os

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3-int8"
DEFAULT_DEPTH = 10
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "models",
                          "fastembed")


class CrossEncoderReranker:
    def __init__(self, model=DEFAULT_MODEL, cache_dir=MODELS_DIR, threads=None):
        self.name, self.cache_dir = model, cache_dir
        self.threads = threads or os.cpu_count()
        self._ce = None

    def _model(self):
        if self._ce is None:  # loaded on first use: ~0.6 GB in RAM
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._ce = TextCrossEncoder(self.name, cache_dir=self.cache_dir, threads=self.threads, cuda=False)
        return self._ce

    def score(self, query, passages):
        if not passages:
            return []
        return [float(s) for s in self._model().rerank(query, passages, batch_size=16)]


class FakeReranker:
    """For tests: scores a passage by how many query words it contains (no model)."""
    name = "fake-reranker"

    def score(self, query, passages):
        words = set(query.lower().split())
        return [float(sum(w in p.lower() for w in words)) for p in passages]


def make_reranker(spec):
    """'off' / '' / None -> no reranking; anything else is a fastembed cross-encoder model name."""
    if not spec or spec.lower() in ("off", "none", "0"):
        return None
    return CrossEncoderReranker(spec)
