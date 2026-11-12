"""Replay the simulated live feed through the incremental pipeline, resumably.

The cursor (last processed line) is stored in company.db in the same transaction as each event,
so stopping (Ctrl-C, crash) and re-running continues exactly where it left off.

Usage (from the project root):
  python -I scripts/ingest/replay_feed.py data                 # process everything after the cursor
  python -I scripts/ingest/replay_feed.py data --limit 1000    # process at most 1000 more events
  python -I scripts/ingest/replay_feed.py data --from-start    # rewind the cursor; already-seen events become no-ops
  python -I scripts/ingest/replay_feed.py data --from-start --reprocess   # re-apply every event (after a normalizer fix)
  python -I scripts/ingest/replay_feed.py data --verify        # compare the store with feed/manifest.json
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from company_ai.ingest.normalize import Context  # noqa: E402
from company_ai.ingest.pipeline import Ingestor  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--from-start", action="store_true")
ap.add_argument("--reprocess", action="store_true")
ap.add_argument("--verify", action="store_true")
args = ap.parse_args()

DATA = os.path.abspath(args.data)
FEED = f"{DATA}/feed/events.jsonl"
CURSOR = "feed:events.jsonl"
store = DocStore(f"{DATA}/company.db")


def verify():
    man = json.load(open(f"{DATA}/feed/manifest.json"))
    bad = Counter()
    examples = []
    for doc_id, exp in man["expected"].items():
        d = store.get(doc_id)
        if d is None:
            problem = "missing"
        elif bool(d["deleted"]) != exp["deleted"]:
            problem = "deleted_flag"
        elif not exp["deleted"] and d["content_hash"] != exp["content_hash"]:
            problem = "content"
        elif not exp["deleted"] and d["acl_hash"] != exp["acl_hash"]:
            problem = "acl"
        else:
            continue
        bad[problem] += 1
        examples.append((doc_id, problem))
    outcomes = Counter(r[0] for r in store.db.execute(
        "SELECT outcome FROM processed_events WHERE event_id LIKE 'feed-%'"))
    dead = store.db.execute("SELECT count(*) FROM dead_letters").fetchone()[0]
    print(f"docs checked: {len(man['expected']):,}  mismatches: {dict(bad) or 0}")
    for e in examples[:5]:
        print("   !", e)
    print(f"stale events ignored: {outcomes['stale']} (expected {man['expected_stale']})")
    print(f"dead letters: {dead} (expected {man['expected_dead_letters']})")
    ok = not bad and outcomes["stale"] == man["expected_stale"] and dead == man["expected_dead_letters"]
    print("VERIFY:", "PASS" if ok else "FAIL")
    return ok


if args.verify:
    sys.exit(0 if verify() else 1)

if args.from_start:
    store.reset_cursor(CURSOR)
start = int(store.cursor(CURSOR) or 0)
ing = Ingestor(store, Context(f"{DATA}/raw"), f"{DATA}/raw_events")
outcomes, n, t0 = Counter(), 0, time.time()
with open(FEED) as f:
    for line_no, line in enumerate(f, start=1):
        if line_no <= start:
            continue
        if args.limit and n >= args.limit:
            break
        try:
            event = json.loads(line)
        except json.JSONDecodeError as e:
            store.dead_letter({"event_id": f"line-{line_no}"}, f"unparseable: {e}", cursor=(CURSOR, line_no))
            outcomes["failed"] += 1
            continue
        outcomes[ing.handle(event, reprocess=args.reprocess, cursor=(CURSOR, line_no))] += 1
        n += 1
        if n % 2000 == 0:
            print(f"   {n:,} events  ({n / (time.time() - t0):.0f}/s)  {dict(outcomes)}", flush=True)
print(f"processed {n:,} events from line {start + 1} in {time.time() - t0:.0f}s")
print(f"outcomes: {dict(sorted(outcomes.items()))}")
print(f"cursor now: {store.cursor(CURSOR)}   store: {store.counts()}")
