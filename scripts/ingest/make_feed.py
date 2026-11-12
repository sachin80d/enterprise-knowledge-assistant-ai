"""Build the simulated live feed: data/feed/events.jsonl + data/feed/manifest.json

Events carry RAW source payloads (what a connector would deliver), not clean documents, so replaying
them exercises the same normalizers as the seed. Contents, in delivery order:

  insert     every held-back document (newest ~5% per division), in date order
  edit       text changed later                         -> updated
  stale      an older edit delivered after a newer one  -> stale (must not win)
  acl        Redwood permission changes                 -> acl_updated
               confluence page marked restricted, gmail participant removed, drive doc moved to a personal drive
  delete     source deletion                            -> deleted
  restore    a deleted doc re-created later             -> restored
  duplicate  an event delivered twice                   -> duplicate_event
  poison     malformed events                           -> dead letters

manifest.json holds the expected final state of every touched doc (deleted? content/acl hash), computed
independently with the rule "the event with the newest source_ts wins". replay_feed.py --verify checks it.

Usage: python -I scripts/ingest/make_feed.py <data_dir>     (after scripts/ingest/seed.py; run from the project root)
"""
import copy
import hashlib
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from company_ai.core.documents import acl_hash, content_hash  # noqa: E402
from company_ai.ingest.normalize import Context, doc_id_of, normalize  # noqa: E402
from company_ai.ingest.normalize.inazuma import JSON_SOURCES  # noqa: E402
from company_ai.ingest.normalize.redwood import content_fields  # noqa: E402
from company_ai.ingest.seedplan import is_held_back, seed_source_ts  # noqa: E402
from company_ai.ingest.sources import apex_rows  # noqa: E402
from company_ai.ingest.normalize.common import load_json  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402

DATA = os.path.abspath(sys.argv[1])
OUT = f"{DATA}/feed"
N_EDIT_HELD, N_EDIT_SEED, N_STALE = 150, 50, 30
N_ACL = {"confluence": 40, "gmail": 40, "google_drive": 20}
N_DELETE_HELD, N_DELETE_SEED, N_RESTORE, N_DUP = 60, 40, 10, 100
rng = random.Random(42)
os.makedirs(OUT, exist_ok=True)

store = DocStore(f"{DATA}/company.db")
manifest = store.get_meta("seed_manifest")
if not manifest:
    sys.exit("run scripts/ingest/seed.py first (needs the stored cut-offs)")
cutoffs = manifest["cutoffs"]
ctx = Context(f"{DATA}/raw")

# ------------------------------------------------------------------ pick documents
idx = pq.read_table(f"{DATA}/unified/documents.parquet",
                    columns=["doc_id", "division", "source_type", "date", "visibility", "metadata"]).to_pylist()
held = [r for r in idx if is_held_back(r["division"], r["date"], cutoffs)]
held.sort(key=lambda r: (r["date"], r["doc_id"]))
seeded = [r for r in idx if not is_held_back(r["division"], r["date"], cutoffs)]
del idx

EDITABLE = {("redwood", s) for s in ("confluence", "google_drive", "jira", "linear", "slack", "github")} | \
           {("apex", s) for s in ("confluence", "slack", "email")} | {("inazuma", "email")}


def editable(r):
    return (r["division"], r["source_type"]) in EDITABLE


used = set()


def pick(pool, n, cond=lambda r: True):
    cands = [r for r in pool if r["doc_id"] not in used and cond(r)]
    out = rng.sample(cands, min(n, len(cands)))
    used.update(r["doc_id"] for r in out)
    return out


def drive_area(r):
    return json.loads(r["metadata"] or "{}").get("drive_area")


edits = pick(held, N_EDIT_HELD, editable) + pick(seeded, N_EDIT_SEED, editable)
acl_targets = (pick(held + seeded, N_ACL["confluence"],
                    lambda r: r["source_type"] == "confluence" and r["visibility"] == "division") +
               pick(held + seeded, N_ACL["gmail"], lambda r: r["source_type"] == "gmail") +
               pick(held + seeded, N_ACL["google_drive"],
                    lambda r: r["source_type"] == "google_drive" and drive_area(r) != "users"))
deletes = pick(held, N_DELETE_HELD) + pick(seeded, N_DELETE_SEED)
need = {r["doc_id"] for r in held} | used

# ------------------------------------------------------------------ fetch raw payloads for those docs
raw = {}  # doc_id -> (division, source, payload)
uuid_index = json.load(open(f"{ctx.rw_root}/uuid_index.json"))
for doc_id in need:
    if doc_id.startswith("dsid_"):
        rel = uuid_index[doc_id]
        raw[doc_id] = ("redwood", rel.split("/")[0], {"path": rel, "record": json.load(open(f"{ctx.rw_sources}/{rel}"))})
for r in apex_rows(ctx):
    doc_id = doc_id_of("apex", r["doc_type"], {"record": r})
    if doc_id in need and doc_id not in raw:
        raw[doc_id] = ("apex", r["doc_type"], {"record": r})
for source, rel in JSON_SOURCES.items():  # first occurrence wins, like the seed
    for i, rec in enumerate(load_json(f"{ctx.eb_root}/{rel}")):
        d = normalize(ctx, "inazuma", source, {"record": rec, "index": i})
        if d and d["doc_id"] in need and d["doc_id"] not in raw:
            raw[d["doc_id"]] = ("inazuma", source, {"record": rec, "index": i})
missing = need - raw.keys()
if missing:
    sys.exit(f"no raw record for {len(missing)} docs, e.g. {sorted(missing)[:3]}")

# ------------------------------------------------------------------ build events
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def parse(ts):
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def fmt(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def jitter(doc_id):
    h = int(hashlib.sha1(doc_id.encode()).hexdigest(), 16)
    return timedelta(seconds=h % 86400)


events = []  # (emit_at, seq, event, kind)


def add(kind, op, doc_id, ts, payload=None, emit_at=None, event_id=None):
    div, src, _ = raw[doc_id]
    eid = event_id or f"feed-{kind}-{hashlib.sha1(f'{doc_id}|{ts}|{kind}'.encode()).hexdigest()[:20]}"
    ev = {"event_id": eid, "op": op, "division": div, "source": src, "doc_id": doc_id, "source_ts": fmt(ts)}
    if payload is not None:
        ev["payload"] = payload
    events.append((emit_at or ts, len(events), ev, kind))
    return ev


base_ts = {}
for r in held:
    base_ts[r["doc_id"]] = parse(seed_source_ts(r)) + jitter(r["doc_id"])
    add("insert", "upsert", r["doc_id"], base_ts[r["doc_id"]], raw[r["doc_id"]][2])
for r in seeded:
    if r["doc_id"] in used:
        t = parse(seed_source_ts(r))
        floor = parse(f"{cutoffs[r['division']]}T00:00:00Z")  # mutate seed docs during the feed period
        base_ts[r["doc_id"]] = max(t, floor) + jitter(r["doc_id"])


def edited_payload(doc_id, marker):
    div, src, payload = raw[doc_id]
    p = copy.deepcopy(payload)
    rec = p["record"]
    if div == "redwood":
        f = content_fields(rec)[0]
        v = rec.get(f)
        if isinstance(v, str):
            rec[f] = f"{v}\n\n{marker}"
        elif isinstance(v, list):
            rec[f] = v + [marker]
        else:
            rec[f] = marker
    else:  # apex corpus row / inazuma email both keep the text in 'body'
        rec["body"] = f"{rec['body']}\n\n{marker}"
    return p


stale_ids = {r["doc_id"] for r in rng.sample(edits, N_STALE)}
for n, r in enumerate(edits):
    doc_id = r["doc_id"]
    t_edit = base_ts[doc_id] + timedelta(days=rng.randint(2, 20), hours=rng.randint(0, 23))
    add("edit", "upsert", doc_id, t_edit, edited_payload(doc_id, f"[UPDATE EDIT-{n:04d}] Revised after review."))
    if doc_id in stale_ids:  # an older edit that arrives late
        t_old = base_ts[doc_id] + (t_edit - base_ts[doc_id]) / 2
        add("stale", "upsert", doc_id, t_old.replace(microsecond=0),
            edited_payload(doc_id, f"[UPDATE STALE-{n:04d}] This older revision must lose."),
            emit_at=t_edit + timedelta(hours=1))

for r in acl_targets:
    doc_id = r["doc_id"]
    div, src, payload = raw[doc_id]
    p = copy.deepcopy(payload)
    rec = p["record"]
    if src == "confluence":
        rec["confidentiality"] = "restricted"
    elif src == "gmail":
        ppl = rec.get("participants_internal") or []
        if isinstance(ppl, list) and len(ppl) > 1:
            rec["participants_internal"] = ppl[:-1]
    elif src == "google_drive":
        rec["drive_area"] = "users"
    before, after = normalize(ctx, div, src, payload), normalize(ctx, div, src, p)
    if acl_hash(before) == acl_hash(after):
        continue  # e.g. the removed participant was also the mailbox owner: no real ACL change
    add("acl", "upsert", doc_id, base_ts[doc_id] + timedelta(days=rng.randint(2, 20)), p)

restore_ids = {r["doc_id"] for r in rng.sample(deletes, N_RESTORE)}
for r in deletes:
    doc_id = r["doc_id"]
    t_del = base_ts[doc_id] + timedelta(days=rng.randint(21, 60))
    add("delete", "delete", doc_id, t_del)
    if doc_id in restore_ids:
        add("restore", "upsert", doc_id, t_del + timedelta(days=5), raw[doc_id][2])

originals = [e for e in events if e[3] in ("insert", "edit", "acl")]
for emit_at, _, ev, _ in rng.sample(originals, N_DUP):  # redelivered later with the SAME event_id
    events.append((emit_at + timedelta(days=2), len(events), copy.deepcopy(ev), "duplicate"))

some = held[len(held) // 2]["doc_id"]
mid = base_ts[some]
poison = [
    {"event_id": "feed-poison-1", "op": "upsert", "division": "redwood", "source": "confluence",
     "source_ts": fmt(mid), "payload": {"record": {"dataset_doc_uuid": "dsid_poison"}}},       # no path
    {"event_id": "feed-poison-2", "op": "upsert", "division": "redwood", "source": "slack",
     "source_ts": "yesterday", "payload": {"path": "slack/x.json", "record": {}}},              # bad timestamp
    {"event_id": "feed poison 3", "op": "upsert", "division": "apex", "source": "slack",
     "source_ts": fmt(mid), "payload": {"record": {}}},                                         # bad event_id
    {"event_id": "feed-poison-4", "op": "rename", "division": "apex", "source": "slack",
     "source_ts": fmt(mid), "doc_id": some},                                                    # unknown op
    {"event_id": "feed-poison-5", "op": "upsert", "division": "inazuma", "source": "policy",
     "source_ts": fmt(mid), "payload": {"path": "../../../../etc/passwd"}},                     # path traversal
]
for i, ev in enumerate(poison):
    events.append((mid + timedelta(seconds=i), len(events), ev, "poison"))

events.sort(key=lambda e: (e[0], e[1]))

# ------------------------------------------------------------------ expected final state: newest source_ts wins
latest = {}
for _, seq, ev, kind in events:
    if kind in ("poison", "duplicate"):
        continue
    cur = latest.get(ev["doc_id"])
    if cur is None or ev["source_ts"] >= cur["source_ts"]:
        latest[ev["doc_id"]] = ev
expected = {}
for doc_id, ev in latest.items():
    if ev["op"] == "delete":
        expected[doc_id] = {"deleted": True}
    else:
        d = normalize(ctx, ev["division"], ev["source"], ev["payload"])
        expected[doc_id] = {"deleted": False, "content_hash": content_hash(d), "acl_hash": acl_hash(d)}

with open(f"{OUT}/events.jsonl.tmp", "w") as f:
    for _, _, ev, _ in events:
        f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
os.replace(f"{OUT}/events.jsonl.tmp", f"{OUT}/events.jsonl")
kinds = Counter(k for *_, k in events)
json.dump({"kinds": kinds, "expected_dead_letters": len(poison), "expected_duplicates": N_DUP,
           "expected_stale": N_STALE, "expected": expected}, open(f"{OUT}/manifest.json", "w"))
print(f"events: {len(events):,}  {dict(kinds)}")
print(f"docs with expected final state: {len(expected):,}")
print(f"wrote {OUT}/events.jsonl ({os.path.getsize(f'{OUT}/events.jsonl') / 1e6:.0f} MB)")
