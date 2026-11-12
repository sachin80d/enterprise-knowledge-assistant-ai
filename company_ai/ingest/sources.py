"""Readers that walk the raw downloads and yield one raw record at a time.

Each item is (division, source, payload): exactly what a connector would hand to the
ingestion pipeline. Used by the batch seed build and by the feed generator.
"""
import glob
import os

import pyarrow.parquet as pq

from company_ai.ingest.normalize import inazuma
from company_ai.ingest.normalize.common import load_json


def inazuma_records(ctx):
    root = ctx.eb_root
    for source, pattern in inazuma.PDF_SOURCES.items():
        if source == "policy":  # keep the original merge order: policies first
            for p in sorted(glob.glob(f"{root}/{pattern}")):
                yield "inazuma", source, {"path": os.path.relpath(p, root)}
    for source, rel in inazuma.JSON_SOURCES.items():
        for i, r in enumerate(load_json(f"{root}/{rel}")):
            yield "inazuma", source, {"record": r, "index": i}
    for source in ("invoice", "resume"):
        for p in sorted(glob.glob(f"{root}/{inazuma.PDF_SOURCES[source]}")):
            yield "inazuma", source, {"path": os.path.relpath(p, root)}


def redwood_records(ctx, limit=0):
    import json
    root = ctx.rw_sources
    for src in sorted(os.listdir(root)):
        n = 0
        for dp, _, fs in os.walk(f"{root}/{src}"):
            for f in sorted(fs):
                if not f.endswith(".json") or (limit and n >= limit):
                    continue
                n += 1
                path = os.path.join(dp, f)
                with open(path) as fh:
                    yield "redwood", src, {"path": os.path.relpath(path, root), "record": json.load(fh)}


def apex_rows(ctx):
    """Corpus rows as plain JSON-able dicts."""
    t = pq.read_table(f"{ctx.orgforge}/corpus/corpus-00000.parquet").to_pandas()
    for r in t.to_dict("records"):
        yield {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}


def apex_records(ctx):
    for r in apex_rows(ctx):
        yield "apex", r.get("doc_type"), {"record": r}


def all_records(ctx, redwood_limit=0):
    yield from inazuma_records(ctx)
    yield from redwood_records(ctx, redwood_limit)
    yield from apex_records(ctx)
