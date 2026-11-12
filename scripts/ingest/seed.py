"""One-time bulk seed: data/unified/*.parquet -> data/company.db (SQLite).

* documents: everything except the newest ~5% per division (held back for the live feed, see seedplan.py)
* employees, hr_records: structured people data (never embedded)
* meta.seed_manifest: cut-offs, counts, normalizer version

Idempotent: re-running skips doc_ids already present, and reuses the stored cut-offs.

Usage: python -I scripts/ingest/seed.py <data_dir>          (run from the project root)
"""
import os
import sys
import time

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from company_ai.ingest.normalize import NORMALIZER_VERSION  # noqa: E402
from company_ai.ingest.seedplan import HOLDBACK_FRACTION, compute_cutoffs, is_held_back, seed_source_ts  # noqa: E402
from company_ai.storage.store import DocStore, now  # noqa: E402

DATA = os.path.abspath(sys.argv[1])
UNI = f"{DATA}/unified"
store = DocStore(f"{DATA}/company.db")
t0 = time.time()

manifest = store.get_meta("seed_manifest")
if manifest:
    cutoffs = manifest["cutoffs"]
    print(f"re-run: reusing cut-offs {cutoffs}")
else:
    idx = pq.read_table(f"{UNI}/documents.parquet", columns=["division", "date"])
    cutoffs = compute_cutoffs(idx.column("division").to_pylist(), idx.column("date").to_pylist())
    print(f"cut-offs (newest {HOLDBACK_FRACTION:.0%} per division held back): {cutoffs}")

counts = {"seeded": {}, "held_back": {}}


def seed_docs():
    for batch in pq.ParquetFile(f"{UNI}/documents.parquet").iter_batches(batch_size=5000):
        for d in batch.to_pylist():
            key = "held_back" if is_held_back(d["division"], d["date"], cutoffs) else "seeded"
            counts[key][d["division"]] = counts[key].get(d["division"], 0) + 1
            if key == "seeded":
                yield d


n = store.bulk_seed(seed_docs(), normalizer_version=NORMALIZER_VERSION, source_ts_of=seed_source_ts)

# Structured people data. Numbers arrive as strings in the source; store them as numbers.
emp = pd.read_parquet(f"{UNI}/employees.parquet")
hr = pd.read_parquet(f"{UNI}/hr_records.parquet")
for c in hr.columns:
    if c not in ("emp_id", "gender", "marital_status", "date_of_joining", "date_of_leaving"):
        hr[c] = pd.to_numeric(hr[c], errors="coerce").astype("Int64")
emp.to_sql("employees", store.db, if_exists="replace", index=False)
hr.to_sql("hr_records", store.db, if_exists="replace", index=False)
store.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS employees_id ON employees(emp_id)")
store.db.execute("CREATE INDEX IF NOT EXISTS employees_email ON employees(email)")
store.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS hr_id ON hr_records(emp_id)")

if not manifest:
    store.set_meta("seed_manifest", {"cutoffs": cutoffs, "holdback_fraction": HOLDBACK_FRACTION,
                                     "normalizer_version": NORMALIZER_VERSION, "seeded_at": now(),
                                     "source": "data/unified/documents.parquet", "counts": counts})
print(f"seeded (new this run, incl. skipped existing): {counts['seeded']}")
print(f"held back for the feed: {counts['held_back']}")
print(f"employees: {len(emp):,}  hr_records: {len(hr):,}")
print(f"store: {store.counts()}  ({time.time() - t0:.0f}s)")
