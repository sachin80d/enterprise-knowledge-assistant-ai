"""normalize(division, source, payload) -> Document | None

The single place where raw source records become clean Documents, and (doc_id_of) the single place where
document ids are made. The batch seed
(scripts/ingest/merge_datasets.py) and the live feed (company_ai.ingest.pipeline) both call this,
so they can never drift apart.

Bump NORMALIZER_VERSION whenever the output of any normalizer changes; every stored
document records the version that produced it.
"""
import os

import yaml

from . import apex, inazuma, redwood
from .common import load_json

# 1: original merge_datasets.py rules
# 2: K3 Apex 1:1/mentoring -> participants; K4 Apex dates normalized (unicode dashes)
# 3: source_ref (pointer to the original record under data/raw/)
# 4: Inazuma ids from record keys, not file positions; source_ref by key (E14)
NORMALIZER_VERSION = "4"

DIVISIONS = ("inazuma", "redwood", "apex")
_MODULES = {"inazuma": inazuma, "redwood": redwood, "apex": apex}


class Context:
    """Lookup tables the normalizers need (employee directories). Load once, reuse for every record."""

    def __init__(self, raw_dir):
        self.raw_dir = os.path.abspath(raw_dir)
        self.eb_root = f"{self.raw_dir}/enterprisebench/repo"
        self.rw_root = f"{self.raw_dir}/enterpriserag-bench-repo/repo/generated_data"
        self.rw_sources = f"{self.rw_root}/sources"
        self.orgforge = f"{self.raw_dir}/orgforge"
        self.inazuma = inazuma.InazumaContext(self.eb_root, load_json(f"{self.eb_root}/{inazuma.EMPLOYEES_FILE}"))
        with open(f"{self.rw_root}/employee_directory.yaml") as f:
            self.rw_directory = yaml.safe_load(f)["departments"]
        self.redwood = redwood.RedwoodContext(self.rw_directory)
        self.apex = None  # Apex normalization needs no lookups


def doc_id_of(division, source, payload):
    """The document id for a raw record, without normalizing it. Same rule normalize() uses: one implementation."""
    mod = _MODULES.get(division)
    if mod is None:
        raise ValueError(f"unknown division {division!r}")
    return mod.doc_id(source, payload)


def normalize(ctx, division, source, payload):
    """Return a Document dict, or None when the record is not a document (e.g. metrics rows)."""
    mod = _MODULES.get(division)
    if mod is None:
        raise ValueError(f"unknown division {division!r}")
    doc = mod.normalize(getattr(ctx, division), source, payload)
    if doc is not None:
        doc["source_ref"] = mod.source_ref(source, payload)
    return doc
