"""Embedders. Every embedder has: name (recorded per chunk / index table), dims, embed_documents(), embed_query().

nomic-embed-text is trained with task prefixes: documents must be embedded as 'search_document: ...' and
queries as 'search_query: ...'. Forgetting the prefixes silently degrades retrieval.
"""
import hashlib
import json
import os
import urllib.request

import numpy as np


def _normalize(m):
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


class OllamaEmbedder:
    name = "nomic-embed-text-v1.5"
    dims = 768
    doc_prefix, query_prefix = "search_document: ", "search_query: "

    def __init__(self, url=None, model="nomic-embed-text", batch=32, timeout=900):
        self.url = (url or os.environ.get("COMPANY_AI_OLLAMA", "http://127.0.0.1:11434")).rstrip("/")
        self.model, self.batch, self.timeout = model, batch, timeout

    def _embed(self, texts):
        out = []
        for i in range(0, len(texts), self.batch):
            body = json.dumps({"model": self.model, "input": texts[i:i + self.batch], "truncate": True}).encode()
            req = urllib.request.Request(f"{self.url}/api/embed", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out.extend(json.load(r)["embeddings"])
        return _normalize(out) if out else np.zeros((0, self.dims), np.float32)

    def embed_documents(self, texts):
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text):
        return self._embed([self.query_prefix + text])[0]


class FakeEmbedder:
    """Deterministic hash-based vectors for tests (no model, no network). Counts what it embedded."""
    name, dims = "fake-embedder", 16

    def __init__(self):
        self.calls = 0
        self.texts = []

    def _vec(self, t):
        h = hashlib.sha256(t.encode()).digest()
        return np.frombuffer(h[:self.dims], dtype=np.uint8).astype(np.float32) + 1

    def embed_documents(self, texts):
        self.calls += 1
        self.texts.extend(texts)
        return _normalize([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dims), np.float32)

    def embed_query(self, text):
        return _normalize([self._vec(text)])[0]
