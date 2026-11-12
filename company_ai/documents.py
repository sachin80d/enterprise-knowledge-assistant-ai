"""The unified Document shape shared by the seed, the live feed, the store and the indexer.

A document is a plain dict with exactly DOC_COLS keys. Access-control fields:
  visibility    group | division | department | participants
  departments   departments allowed when visibility == department
  participants  emails that always get access, whatever the visibility
"""
import hashlib
import json

LIST_COLS = ("departments", "participants")
DOC_COLS = ["doc_id", "division", "dataset", "source_type", "category", "doc_subtype", "title", "text", "date",
            "author", "visibility", "departments", "participants", "metadata", "source_ref"]
# source_ref: where the original lives, relative to data/raw/ ("path" or "path#record-key"). Not embedded, not hashed.
ACL_COLS = ("division", "visibility", "departments", "participants")
# What the search index is built from. A change here means the doc must be re-chunked / re-embedded.
# `metadata` (raw source fields) is deliberately excluded: it is stored but never embedded, so a metadata-only
# change (e.g. `confidentiality` flipping alongside an ACL change) must not trigger re-embedding.
CONTENT_COLS = ("dataset", "source_type", "category", "doc_subtype", "title", "text", "date", "author")
VISIBILITIES = {"group", "division", "department", "participants"}


def make_doc(**kw):
    """Build a canonical document dict (sorted departments, de-duplicated participants, JSON metadata)."""
    d = {c: None for c in DOC_COLS}
    unknown = set(kw) - set(DOC_COLS)
    if unknown:
        raise TypeError(f"unknown document fields: {sorted(unknown)}")
    d.update(kw)
    for k in ("title", "author", "date", "category", "doc_subtype"):
        d[k] = None if d[k] in (None, "") else str(d[k])
    d["text"] = d["text"] or ""
    d["departments"] = sorted(set(d["departments"] or []))
    d["participants"] = list(dict.fromkeys(str(p) for p in (d["participants"] or []) if p))
    if isinstance(d["metadata"], dict):
        d["metadata"] = json.dumps(d["metadata"], ensure_ascii=False, default=str) if d["metadata"] else None
    if d["visibility"] not in VISIBILITIES:
        raise ValueError(f"bad visibility {d['visibility']!r} for {d['doc_id']}")
    return d


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()[:32]


def content_hash(d):
    return _digest([d.get(c) for c in CONTENT_COLS])


def acl_hash(d):
    return _digest([d.get("division"), d.get("visibility"), sorted(d.get("departments") or []),
                    sorted(d.get("participants") or [])])
